# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Binding checks and optional TensorRT coverage for early selection."""

import ctypes as C
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from foundation_pose_nvidia import (
    Estimator,
    EstimatorOptions,
    FoundationPoseError,
    FPLibrary,
    MultiObjectEstimator,
    ObjectSpec,
    RegisterOptions,
    RgbdFrame,
    RuntimeConfig,
)
from foundation_pose_nvidia.bindings import ImageView, PoseResult


class TestRegistrationPolicy(unittest.TestCase):
    def setUp(self):
        self.lib = MagicMock()
        self.lib.fp_create.return_value = 0x1_0000_0001
        self.lib.fp_set_early_selection.return_value = 0
        self.lib.fp_register_frame.return_value = 0
        self.lib.fp_synchronize_device.return_value = 0
        self.frame = (np.zeros((2, 2, 3), np.uint8), np.ones((2, 2)), np.ones((2, 2)), np.eye(3))
        self.path = Path(__file__)

    def estimator(self):
        with patch("ctypes.CDLL", return_value=self.lib):
            library = FPLibrary(self.path, print_build_info=False)
        options = EstimatorOptions(self.path, self.path, self.path, self.path.parent)
        return Estimator(options, RuntimeConfig(), library=library)

    def test_opt_in_and_reset(self):
        with self.estimator() as est:
            setter = self.lib.fp_set_early_selection
            setter.assert_not_called()
            self.assertEqual(setter.argtypes, [C.c_void_p, C.c_int, C.c_char_p, C.c_size_t])
            self.assertIs(setter.restype, C.c_int)
            est.set_early_selection(selection_round=3)
            setter.assert_called_once_with(est.handle, 3, ANY, ANY)
            est.set_early_selection(0)
            setter.assert_called_with(est.handle, 0, ANY, ANY)
        with self.assertRaises(FoundationPoseError):
            est.set_early_selection(2)

    def test_round_must_fit_nonnegative_c_int(self):
        maximum = np.iinfo(np.intc).max
        with self.estimator() as est:
            for value in (True, False, 3.0, "3", None):
                with self.subTest(value=value), self.assertRaises(TypeError):
                    est.set_early_selection(value)
            for value in (-1, maximum + 1, 1 << 64):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    est.set_early_selection(value)
            self.lib.fp_set_early_selection.assert_not_called()
            est.set_early_selection(maximum)
            self.lib.fp_set_early_selection.assert_called_once_with(est.handle, maximum, ANY, ANY)

    def test_legacy_library(self):
        del self.lib.fp_set_early_selection
        del self.lib.fp_register_frame_with_fallback
        with self.estimator() as est:
            est.set_early_selection(0)
            with self.assertRaisesRegex(FoundationPoseError, "fp_set_early_selection"):
                est.set_early_selection(3)
            self.assertFalse(est.register(self.frame).fallback_used)
            with self.assertRaisesRegex(FoundationPoseError, "fp_register_frame_with_fallback"):
                est.register(self.frame, fallback_rotation_deg=90)
            self.lib.fp_register_frame.assert_called_once()

    def test_fallback_is_per_call_and_returns_native_result(self):
        fallback = self.lib.fp_register_frame_with_fallback

        def register(handle, view, rounds, count, degrees, result, used, err, size):
            self.assertEqual((handle, rounds, count, degrees), (est.handle, 5, 252, 90.5))
            pose = C.cast(result, C.POINTER(PoseResult)).contents
            pose.score = 0.75
            pose.pose_row_major[3] = 0.25
            C.cast(used, C.POINTER(C.c_int))[0] = 1
            return 0

        fallback.side_effect = register
        with self.estimator() as est:
            self.assertEqual(fallback.argtypes, [
                C.c_void_p, C.POINTER(ImageView), C.c_int, C.c_int, C.c_float,
                C.POINTER(PoseResult), C.POINTER(C.c_int), C.c_char_p, C.c_size_t,
            ])
            self.assertIs(fallback.restype, C.c_int)
            rgb, depth, mask, k = self.frame
            est.set_early_selection(3)
            result = est.register(
                RgbdFrame(rgb, depth, k, mask), n_refine=5, n_hypotheses=252,
                fallback_rotation_deg=90.5,
            )
            self.assertIs(result.fallback_used, True)
            self.assertEqual((result.score, result.pose[0, 3]), (0.75, 0.25))
            self.assertIs(est.register(self.frame).fallback_used, False)
            fallback.assert_called_once()
            self.lib.fp_register_frame.assert_called_once()
            (pose, score), _ = est.register_arrays(*self.frame, 5, 252, fallback_rotation_deg=90.5)
            self.assertEqual((score, pose[0, 3]), (0.75, 0.25))

    def test_fallback_validates_before_inference(self):
        with self.estimator() as est:
            for value in (True, "90", 1j):
                with self.subTest(value=value), self.assertRaises(TypeError):
                    est.register(self.frame, fallback_rotation_deg=value)
            for value in (-1, 0, 180, 200, np.inf, np.nan, 1e-50, 180 - 1e-9):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    est.register(self.frame, fallback_rotation_deg=value)
            self.lib.fp_register_frame_with_fallback.assert_not_called()
            self.lib.fp_register_frame.assert_not_called()

    def test_fallback_can_be_unused_or_fail(self):
        def fail(*args):
            args[-2].value = b"registration retry failed"
            return -1

        fallback = self.lib.fp_register_frame_with_fallback
        fallback.return_value = 0
        with self.estimator() as est:
            self.assertFalse(est.register(self.frame, fallback_rotation_deg=90).fallback_used)
            fallback.side_effect = fail
            with self.assertRaisesRegex(FoundationPoseError, "registration retry failed"):
                est.register(self.frame, fallback_rotation_deg=90)
            self.lib.fp_register_frame.assert_not_called()

    def test_native_error(self):
        def reject(handle, selection_round, err, size):
            err.value = b"cannot use early selection with CUDA graph capture"
            return -1

        self.lib.fp_set_early_selection.side_effect = reject
        with self.estimator() as est, self.assertRaisesRegex(FoundationPoseError, "CUDA graph"):
            est.set_early_selection(3)

    def group_estimator(self):
        self.lib.fp_group_create.return_value = 8
        self.lib.fp_group_size.return_value = 2
        self.lib.fp_group_handle.return_value = 9
        self.lib.fp_group_register_frame.return_value = 0
        options = RegisterOptions(self.path, self.path, self.path, self.path.parent, prepare=False)
        objects = [ObjectSpec("left", self.path), ObjectSpec("right", self.path)]
        frame = SimpleNamespace(rgb=np.zeros((2, 2, 3)), k=np.eye(3))
        masks = {obj.name: np.ones((2, 2), dtype=np.uint8) for obj in objects}
        return MultiObjectEstimator(options), (frame, objects, masks, np.ones((2, 2)))

    def test_per_object_round(self):
        est, inputs = self.group_estimator()
        with patch("ctypes.CDLL", return_value=self.lib), est:
            est.set_early_selection("right", 3)
            est.register(*inputs)
            self.lib.fp_group_handle.assert_called_once_with(8, 1)
            self.lib.fp_set_early_selection.assert_called_once_with(9, 3, ANY, ANY)
            est.set_early_selection("left", 2)
            self.lib.fp_group_handle.assert_called_with(8, 0)
            self.lib.fp_set_early_selection.assert_called_with(9, 2, ANY, ANY)
            est.set_early_selection("right", 0)
            self.lib.fp_set_early_selection.assert_called_with(9, 0, ANY, ANY)
            with self.assertRaises(ValueError):
                est.set_early_selection("missing", 3)
        self.lib.fp_destroy.assert_not_called()
        self.lib.fp_group_destroy.assert_called_once_with(8)

    def test_pending_round_validation_and_cancellation(self):
        est, inputs = self.group_estimator()
        with patch("ctypes.CDLL", return_value=self.lib), est:
            with self.assertRaises(TypeError):
                est.set_early_selection("left", True)
            with self.assertRaises(ValueError):
                est.set_early_selection("right", -1)
            est.set_early_selection("right", 2)
            est.set_early_selection("right", 0)
            est.register(*inputs)
            self.lib.fp_group_handle.assert_not_called()
            self.lib.fp_set_early_selection.assert_not_called()

    def test_ambiguous_name_destroys_group(self):
        est, inputs = self.group_estimator()
        inputs[1][1].name = "left"
        with patch("ctypes.CDLL", return_value=self.lib), est:
            est.set_early_selection("left", 3)
            with self.assertRaisesRegex(ValueError, "exactly one"):
                est.register(*inputs)
            self.lib.fp_group_register_frame.assert_not_called()
            self.lib.fp_set_early_selection.assert_not_called()
        self.lib.fp_group_destroy.assert_called_once_with(8)

    def test_failed_group_policy_is_retried(self):
        est, inputs = self.group_estimator()
        self.lib.fp_set_early_selection.side_effect = [-1, 0]
        with patch("ctypes.CDLL", return_value=self.lib), est:
            est.set_early_selection("left", 3)
            with self.assertRaises(FoundationPoseError):
                est.register(*inputs)
            self.lib.fp_group_register_frame.assert_not_called()
            self.lib.fp_group_destroy.assert_called_once_with(8)
            est.register(*inputs)
            self.assertEqual(self.lib.fp_set_early_selection.call_count, 2)
            self.assertEqual(self.lib.fp_group_register_frame.call_count, 1)

    def test_group_setup_failure_reapplies_round_on_retry(self):
        est, inputs = self.group_estimator()
        est.options.prepare = True
        self.lib.fp_group_create.side_effect = [8, 9, 10]
        self.lib.fp_group_size.side_effect = [1, 2, 2]
        self.lib.fp_group_prepare.side_effect = [1, 0]
        with patch("ctypes.CDLL", return_value=self.lib), est:
            est.set_early_selection("left", 3)
            for handle, failure in [(8, "fp_group_size"), (9, "fp_group_prepare")]:
                with self.assertRaisesRegex(RuntimeError, failure):
                    est.register(*inputs)
                self.lib.fp_group_destroy.assert_called_with(handle)
                self.lib.fp_group_register_frame.assert_not_called()
                self.assertIsNone(est.group)
            est.register(*inputs)
            self.assertEqual(self.lib.fp_set_early_selection.call_count, 2)
            self.lib.fp_group_prepare.assert_called_with(10, est.options.n_hypotheses, ANY, ANY)
            self.lib.fp_group_register_frame.assert_called_once()


@unittest.skipUnless(os.getenv("FP_TEST_GPU") == "1", "requires GPU and FP models")
class TestEarlySelectionGPU(unittest.TestCase):
    def test_score_and_pose_match_explicit_two_stage_refinement(self):
        opts = EstimatorOptions.from_env(os.environ["FP_CAD_PATH"], mesh_unit_scale=0.001)
        rgb = np.full((160, 160, 3), 128, np.uint8)
        depth = np.full((160, 160), 0.7, np.float32)
        mask = np.zeros(depth.shape, np.uint8)
        mask[50:110, 60:100] = 1
        k = np.array([[250, 0, 80], [0, 250, 80], [0, 0, 1]], np.float32)
        frame = (rgb, depth, mask, k)
        library = FPLibrary(os.environ["FP_LIBRARY"])
        with Estimator(opts, RuntimeConfig(), library=library) as est:
            stock = est.register(frame, n_refine=5)
            ranked = est.register(frame, n_refine=3)
            # Two refinements of the winner on the same frame are the reference.
            refined = est.track((rgb, depth, k), n_refine=2)
            est.set_early_selection(3)
            result = est.register(frame, n_refine=5)
            self.assertEqual(result.score, ranked.score)
            np.testing.assert_array_equal(result.pose, refined.pose)
            np.testing.assert_array_equal(est.track((rgb, depth, k), n_refine=0).pose, result.pose)
            # The same deterministic input should not trigger a retry.
            refresh = est.register(frame, n_refine=5, fallback_rotation_deg=90)
            self.assertFalse(refresh.fallback_used)
            self.assertEqual(refresh.score, ranked.score)
            np.testing.assert_array_equal(refresh.pose, refined.pose)

        options = RegisterOptions(library.path, opts.refine_model_path, opts.score_model_path,
                                  opts.engine_cache_dir, n_hypotheses=252, n_refine=5)
        objects = [ObjectSpec(name, opts.cad_path, 0.001) for name in ("left", "right")]
        with MultiObjectEstimator(options) as group:
            group.set_early_selection("right", 3)
            left, right = group.register(SimpleNamespace(rgb=rgb, k=k), objects,
                                         {"left": mask, "right": mask}, depth)
            np.testing.assert_array_equal(left.pose, stock.pose)
            np.testing.assert_array_equal(right.pose, refined.pose)
            self.assertEqual(right.score, ranked.score)


if __name__ == "__main__":
    unittest.main()
