# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise benchmark policy configuration and capture with no GPU or dataset."""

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
        self.args = rb.build_arg_parser().parse_args([
            "--benchmark", "--bop_path", str(self.root), "--output_dir", str(self.root),
            "--refine-model-path", "refiner.onnx", "--score-model-path", "score.onnx",
            "--mode", "tracking", "--track-all-frames", "--save-trajectories",
        ])
        self.lib = MagicMock()
        self.lib.fp_create.return_value = 1
        self.lib.fp_prepare.return_value = self.lib.fp_synchronize_device.return_value = 0
        self.lib.fp_set_registration_policy.return_value = 0

    def estimator(self):
        return rb.Estimator(self.lib, self.args, self.root / "mesh.ply", rb.Config(), 1, 252)

    def test_off_by_default_and_opt_in(self):
        with self.estimator():
            self.lib.fp_set_registration_policy.assert_not_called()
            self.lib.fp_set_symmetry_policy.assert_not_called()
        self.args.early_selection = self.args.depth_guard = True
        with self.estimator():
            self.assertEqual(self.lib.fp_set_registration_policy.call_args.args[:3], (1, True, True))

    def test_setup_error_releases_handle(self):
        self.lib.fp_prepare.return_value = 1
        with self.assertRaises(RuntimeError):
            self.estimator()
        self.lib.fp_destroy.assert_called_once_with(1)

    def test_discrete_translation_and_axis_offset_are_meters(self):
        def check(handle, transforms, count, axis, point, *_):
            self.assertEqual((handle, count), (1, 1))
            self.assertAlmostEqual(transforms[3], 0.02)
            self.assertEqual(axis[2], 1)
            self.assertAlmostEqual(point[0], 0.01)
            return 0

        self.lib.fp_set_symmetry_policy.side_effect = check
        rotation = np.diag([-1, -1, 1, 1])
        rotation[0, 3] = 20
        with self.estimator() as est:
            est.set_symmetry({})
            self.lib.fp_set_symmetry_policy.assert_not_called()
            est.set_symmetry({
                "symmetries_discrete": [rotation.ravel().tolist()],
                "symmetries_continuous": [{"axis": [0, 0, 1], "offset": [10, 0, 0]}],
            })
            with self.assertRaises(ValueError):
                est.set_symmetry({"symmetries_continuous": [{}, {}]})
        self.lib.fp_set_symmetry_policy.assert_called_once()

    def test_dense_capture_and_resume(self):
        self.args.re_register_every = 2
        self.args.stabilize_symmetry = True
        targets = [dict(scene_id=48, obj_id=1, im_id=i) for i in [1, 4]]
        (self.root / "models_info.json").write_text('{"1": {}}')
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
            np.testing.assert_array_equal(trace["registered"], requested)
            np.testing.assert_array_equal(trace["im_id"], [1, 2, 3, 4])
            self.assertEqual(trace["pose"].shape, (4, 4, 4))
        csv, timing = rb.MODE_OUTPUTS["tracking"]
        state = rb.load_resume_state(self.root, csv, timing, self.args)
        self.assertEqual(len(state[0]), 2)  # Only keyframes enter the BOP evaluation.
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

    def test_sparse_input_rejected_before_inference(self):
        targets = [dict(scene_id=48, obj_id=1, im_id=4)]
        with patch.object(rb, "enumerate_scene_frames", return_value=[1, 4]), \
                self.assertRaisesRegex(ValueError, "consecutive"):
            rb.run_dense_tracking_mode(self.args, self.lib, None, targets, rb.Config(), self.root)
        self.lib.fp_create.assert_not_called()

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
