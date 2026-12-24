# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise early selection and dense trajectory capture with no GPU or dataset."""

import ctypes as C
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import run_benchmark as rb  # noqa: E402


class BenchmarkPolicies(unittest.TestCase):
    """Check the native call boundary and avoid mixing incompatible benchmark runs."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.options = [
            "--benchmark", "--bop_path", str(self.root), "--output_dir", str(self.root),
            "--refine-model-path", "refiner.onnx", "--score-model-path", "score.onnx",
            "--mode", "tracking", "--track-all-frames", "--save-trajectories",
        ]
        self.args = rb.build_arg_parser().parse_args(self.options)
        self.lib = MagicMock()
        self.lib.fp_create.return_value = 1
        self.lib.fp_prepare.return_value = self.lib.fp_synchronize_device.return_value = 0
        self.lib.fp_set_early_selection.return_value = 0

    def estimator(self):
        return rb.Estimator(self.lib, self.args, self.root / "mesh.ply", rb.Config(), 1, 252)

    def test_off_by_default_and_opt_in(self):
        with self.estimator():
            self.lib.fp_set_early_selection.assert_not_called()
        for values, expected in (([], 3), (["2"], 2)):
            self.args = rb.build_arg_parser().parse_args([*self.options, "--early-selection", *values])
            with self.estimator() as est:
                self.assertEqual(self.lib.fp_set_early_selection.call_args.args[:2], (1, expected))
                self.assertEqual(est.setup_timings[0]["selection_round"], expected)

    def test_invalid_rounds(self):
        parser = rb.build_arg_parser()
        for value in ("0", "-1", "2.5", str(2**31)):
            with self.subTest(value=value), patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([*self.options, "--early-selection", value])

    def test_stock_library_prints_build_info(self):
        del self.lib.fp_set_early_selection, self.lib.fp_register_frame_with_fallback
        self.lib.fp_build_info.return_value = b"stock build"
        with patch.object(rb.C, "CDLL", return_value=self.lib), patch("builtins.print") as output:
            rb.load_library(Path(__file__))
            with self.estimator():
                output.assert_any_call(f"Loaded {Path(__file__).resolve()}")
                output.assert_any_call("stock build")

    def test_setup_error_releases_handle(self):
        self.args.early_selection = 3
        for fn in (self.lib.fp_set_early_selection, self.lib.fp_prepare):
            with patch.object(fn, "return_value", 1), self.assertRaises(RuntimeError):
                self.estimator()
            self.lib.fp_destroy.assert_called_once_with(1)
            self.lib.fp_destroy.reset_mock()

    def test_dense_capture_and_resume(self):
        self.args.re_register_every = 2
        targets = [dict(scene_id=48, obj_id=1, im_id=i) for i in [1, 4]]
        rb.write_selected_targets(self.root, None, targets)
        layout = SimpleNamespace(models_dir=self.root)
        estimate = np.eye(4)
        with patch.object(rb, "enumerate_scene_frames", return_value=[1, 2, 3, 4]), \
                patch.object(rb, "load_frame", return_value=(None, None, 1, None)) as load, \
                patch.object(rb.Estimator, "register", return_value=((estimate, 2), 0.1)), \
                patch.object(rb.Estimator, "track", return_value=(estimate, 0.01)):
            rb.run_dense_tracking_mode(self.args, self.lib, layout, targets, rb.Config(), self.root)
        requested = [call.kwargs["need_mask"] for call in load.call_args_list]
        self.assertEqual(requested, [True, False, True, False])
        with np.load(self.root / "trajectories/000048_000001.npz") as trace:
            self.assertNotIn("fallback_used", trace.files)
            np.testing.assert_array_equal(trace["registered"], requested)
            np.testing.assert_array_equal(trace["im_id"], [1, 2, 3, 4])
            self.assertEqual(trace["pose"].shape, (4, 4, 4))
        csv, timing = rb.MODE_OUTPUTS["tracking"]
        state = rb.load_resume_state(self.root, csv, timing, self.args)
        self.assertEqual(len(state[0]), 2)  # Only keyframes enter the BOP evaluation.
        with patch.object(self.args, "early_selection", 3), self.assertRaisesRegex(ValueError, "settings"):
            rb.load_resume_state(self.root, csv, timing, self.args)
        self.args.resume = True
        with patch.object(rb, "Estimator") as create:
            rb.run_dense_tracking_mode(self.args, self.lib, layout, targets, rb.Config(), self.root)
            create.assert_not_called()
        rb.trajectory_path(self.root, 48, 1).unlink()
        rows, times, _, image_times, completed = rb.load_resume_state(self.root, csv, timing, self.args)
        self.assertEqual((rows, times, image_times, completed), ([], [], {}, set()))
        with patch.object(self.args, "refine_model_path", "different.onnx"), self.assertRaisesRegex(
            ValueError, "settings"
        ):
            rb.load_resume_state(self.root, csv, timing, self.args)
        self.args.re_register_every = 0
        with self.assertRaisesRegex(ValueError, "settings"):
            rb.load_resume_state(self.root, csv, timing, self.args)
        (self.root / timing).unlink()
        with self.assertRaisesRegex(ValueError, "matching"):
            rb.load_resume_state(self.root, csv, timing, self.args)

    def test_fallback_requires_valid_angle_and_periodic_early_selection(self):
        parser = rb.build_arg_parser()
        for value in ("0", "-1", "180", "nan", "inf", "179.9999999", "1e-50"):
            with self.subTest(value=value), patch("sys.stderr", new=io.StringIO()), self.assertRaises(SystemExit):
                parser.parse_args([*self.options, "--fallback-rotation-deg", value])
        args = parser.parse_args([*self.options, "--early-selection", "--fallback-rotation-deg", "90",
                                  "--re-register-every", "2"])
        for field, value in (("early_selection", 0), ("early_selection", 5), ("n_hypotheses", 1),
                             ("mode", "both"), ("mode", "register"), ("track_all_frames", False),
                             ("re_register_every", 0), ("re_register_every", -1)):
            with self.subTest(field=field, value=value), patch.object(args, field, value), \
                    self.assertRaisesRegex(ValueError, "--fallback-rotation-deg"):
                rb.run_benchmark(args)

    def test_fallback_only_on_refresh_and_captured_in_trace(self):
        self.args = rb.build_arg_parser().parse_args([
            *self.options, "--early-selection", "--fallback-rotation-deg", "90",
            "--re-register-every", "2", "--no-use-symmetry-hypothesis-counts",
        ])
        targets = [dict(scene_id=48, obj_id=1, im_id=i) for i in (1, 3, 4, 5)]
        manifest = self.root / "targets.json"
        manifest.write_text(json.dumps(targets))
        layout = SimpleNamespace(models_dir=self.root, targets_path=manifest, errors=[], warnings=[])
        frame = (np.zeros((3, 4, 3), np.uint8), np.ones((3, 4), np.float32),
                 np.ones((3, 4), np.uint8), np.eye(3))
        self.lib.fp_register_frame.return_value = self.lib.fp_track_frame.return_value = 0
        flags = iter([1, 0])

        def refresh(handle, view, rounds, hypotheses, angle, result, used, err, size):
            self.assertEqual((handle, rounds, hypotheses, angle), (1, 5, 252, 90.0))
            C.cast(used, C.POINTER(C.c_int))[0] = next(flags)
            C.cast(result, C.POINTER(rb.PoseResult))[0].score = 3.0
            return 0

        self.lib.fp_register_frame_with_fallback.side_effect = refresh
        self.args.library = str(Path(__file__))
        with patch.object(rb.C, "CDLL", return_value=self.lib), \
                patch.object(rb, "validate_dataset", return_value=layout), \
                patch.object(rb, "enumerate_scene_frames", return_value=list(range(1, 6))), \
                patch.object(rb, "load_frame", return_value=frame), \
                patch("sys.stdout", new=io.StringIO()) as output:
            rb.run_benchmark(self.args)
            self.assertIn("fallback used on 1/2 refreshes", output.getvalue())
            fn = self.lib.fp_register_frame_with_fallback
            self.assertEqual(fn.argtypes[4:7], [C.c_float, C.POINTER(rb.PoseResult), C.POINTER(C.c_int)])
            self.assertEqual(fn.call_count, 2)
            self.lib.fp_register_frame.assert_called_once()
            self.assertEqual(self.lib.fp_track_frame.call_count, 2)
            del self.lib.fp_register_frame_with_fallback
            with self.assertRaisesRegex(RuntimeError, "--fallback-rotation-deg"):
                rb.run_benchmark(self.args)
        with np.load(rb.trajectory_path(self.root, 48, 1)) as trace:
            self.assertEqual(trace["fallback_used"].dtype, np.dtype(bool))
            np.testing.assert_array_equal(trace["fallback_used"], [False, False, True, False, False])
        csv, timing = rb.MODE_OUTPUTS["tracking"]
        rows, times, setup, _, _ = rb.load_resume_state(self.root, csv, timing, self.args)
        self.assertEqual(setup[0]["fallback_rotation_deg"], 90.0)
        self.assertEqual(float(rows[1]["score"]), 3.0)
        self.assertEqual([t["fallback_used"] for t in times], [False, True, False, False])
        for threshold in (None, 60):
            with patch.object(self.args, "fallback_rotation_deg", threshold), self.assertRaisesRegex(
                ValueError, "settings"
            ):
                rb.load_resume_state(self.root, csv, timing, self.args)

    def test_resume_survives_interrupted_csv_export(self):
        csv, timing = rb.MODE_OUTPUTS["register"]
        targets = [dict(scene_id=48, im_id=i, obj_id=1) for i in (1, 2)]
        rb.write_selected_targets(self.root, None, targets)
        rows, times = zip(*(rb.make_row(48, i, 1, 0.8, np.eye(4), 0.2, "register") for i in (1, 2)))
        setup = [{"type": "create_estimator", "time_s": 0.1, **rb.benchmark_settings(self.args)}]
        rb.write_outputs(self.root, csv, timing, rows[:1], times[:1], setup, 2, 0.2, "register")
        with patch.object(rb.csv.DictWriter, "writerows", side_effect=OSError("interrupted")):
            with self.assertRaises(OSError):
                rb.write_outputs(self.root, csv, timing, rows, times, setup, 2, 0.4, "register")
        self.assertEqual(len((self.root / csv).read_text().splitlines()), 2)  # Previous export.
        recovered = rb.load_resume_state(self.root, csv, timing, self.args)
        self.assertEqual(recovered[:2], (list(rows), list(times)))
        data = rb.read_json(self.root / timing)
        data["per_setup"][0].pop("selection_round")
        data["per_setup"][0]["early_selection"] = False
        rb.write_json_atomic(self.root / timing, data)
        with self.assertRaisesRegex(ValueError, "settings"):
            rb.load_resume_state(self.root, csv, timing, self.args)

    def test_interrupted_track_replays_keyframes_with_the_trace(self):
        self.args.checkpoint_interval = 1
        targets = [dict(scene_id=48, obj_id=1, im_id=i) for i in [1, 2]]
        rb.write_selected_targets(self.root, None, targets)
        layout = SimpleNamespace(models_dir=self.root)
        calls = self.args, self.lib, layout, targets, rb.Config(), self.root
        first = np.eye(4)
        replay = first.copy()
        replay[2, 3] = 0.5
        with patch.object(rb, "enumerate_scene_frames", return_value=[1, 2]), \
                patch.object(rb, "load_frame", return_value=(None, None, 1, None)), \
                patch.object(rb.Estimator, "register", side_effect=[((first, 1), 0.2), ((replay, 2), 0.1)]), \
                patch.object(rb.Estimator, "track", side_effect=[RuntimeError("interrupted"), (replay, 0.01)]):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                rb.run_dense_tracking_mode(*calls)
            self.args.resume = True
            rb.run_dense_tracking_mode(*calls)
        rows, _, _, image_times, _ = rb.load_resume_state(
            self.root, *rb.MODE_OUTPUTS["tracking"], self.args
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(float(rows[0]["score"]), 2)
        self.assertEqual(image_times[(48, 1)], 0.1)
        with np.load(rb.trajectory_path(self.root, 48, 1)) as trace:
            self.assertEqual(rows[0]["t"], rb.format_translation(trace["pose"][0]))
            self.assertEqual(trace["time_s"][0], 0.1)

    def test_sparse_input_rejected_only_for_trajectory_options(self):
        targets = [dict(scene_id=48, obj_id=1, im_id=4)]
        layout = SimpleNamespace(models_dir=self.root)
        calls = self.args, self.lib, layout, targets, rb.Config(), self.root
        with patch.object(rb, "enumerate_scene_frames", return_value=[1, 4]):
            for save, every in ((True, 0), (False, 2)):
                self.args.save_trajectories, self.args.re_register_every = save, every
                with self.assertRaisesRegex(ValueError, "consecutive"):
                    rb.run_dense_tracking_mode(*calls)
            self.lib.fp_create.assert_not_called()
            self.args.save_trajectories, self.args.re_register_every = False, 0
            with patch.object(rb, "load_frame", return_value=(None, None, 1, None)), \
                    patch.object(rb.Estimator, "register", return_value=((np.eye(4), 2), 0.1)), \
                    patch.object(rb.Estimator, "track", return_value=(np.eye(4), 0.01)) as track, \
                    patch("sys.stdout", new=io.StringIO()) as output:
                rb.run_dense_tracking_mode(*calls)
            self.assertIn("WARNING", output.getvalue())
            track.assert_called_once()

    def test_mismatched_image_shapes(self):
        folder = self.root / "test/000048"
        folder.mkdir(parents=True)
        (folder / "scene_camera.json").write_text(json.dumps({"1": {"cam_K": list(range(9))}}))
        (folder / "scene_gt.json").write_text('{"1": [{"obj_id": 1}]}')
        rgb = np.ones((3, 4, 3), np.uint8)
        for images in ([rgb, rgb[:, :2, 0]], [rgb, rgb[:, :, 0], rgb[:, :2, 0]]):
            with patch.object(rb.cv2, "imread", side_effect=images), self.assertRaises(ValueError):
                rb.load_frame(SimpleNamespace(dataset_root=self.root), 48, 1, 1)


if __name__ == "__main__":
    unittest.main()
