# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Symmetry policy and raw pose API tests. Set FP_TEST_GPU=1 for real inference."""

import ctypes as C
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python" / "src"))

from foundation_pose_nvidia import (
    Estimator,
    EstimatorOptions,
    FPLibrary,
    FoundationPoseError,
    MultiObjectEstimator,
    ObjectSpec,
    RegisterOptions,
    RuntimeConfig,
)
from foundation_pose_nvidia.bindings import PoseResult


def inputs():
    """One synthetic RGB-D observation, with an instance at 0.7 m."""
    frame = SimpleNamespace(
        rgb=np.full((160, 160, 3), 128, np.uint8),
        k=np.array([[250, 0, 80], [0, 250, 80], [0, 0, 1]], np.float32),
    )
    mask = np.zeros((160, 160), np.uint8)
    mask[50:110, 60:100] = 1
    return frame, mask, np.full(mask.shape, 0.7, np.float32)


class TestSymmetryBindings(unittest.TestCase):
    def setUp(self):
        self.path = Path(__file__)
        self.lib = MagicMock()
        self.lib.fp_create.return_value = 0x1_0000_0001
        self.lib.fp_group_create.return_value = 11
        self.lib.fp_group_size.return_value = 2
        self.lib.fp_group_handle.side_effect = lambda group, i: 100 + i
        for key in ("synchronize_device", "register_frame", "track_frame", "group_register_frame",
                    "group_track_frame", "set_symmetry_policy", "clear_tracking"):
            getattr(self.lib, "fp_" + key).return_value = 0

        def get_raw(handle, output, err, size):
            output[:] = np.eye(4).ravel()
            output[3] = 0.25
            return 0

        self.lib.fp_get_raw_pose.side_effect = get_raw
        self.frame, self.mask, self.depth = inputs()
        self.objects = [ObjectSpec(name, self.path) for name in ("left", "right")]
        self.single = self.frame.rgb, self.depth, self.mask, self.frame.k
        self.multi = self.frame, self.objects, {o.name: self.mask for o in self.objects}, self.depth
        mock = patch("ctypes.CDLL", return_value=self.lib)
        mock.start()
        self.addCleanup(mock.stop)

    def estimator(self):
        opts = EstimatorOptions(self.path, self.path, self.path, self.path.parent)
        return Estimator(opts, RuntimeConfig(), library=FPLibrary(self.path, print_build_info=False))

    def group(self):
        opts = RegisterOptions(self.path, self.path, self.path, self.path.parent, prepare=False)
        return MultiObjectEstimator(opts)

    def test_cyclic_axis_and_point(self):
        with self.estimator() as est:
            est.set_symmetry_policy(enabled=True, symmetry_axes=["z_90"], axis_point_m=[.01, 0, 0])
            handle, ptr, count, axis, point, *_ = self.lib.fp_set_symmetry_policy.call_args.args
            self.assertEqual((handle, count, axis, point), (est.handle, 3, None, None))
            ts = np.ctypeslib.as_array(ptr, (3, 4, 4))
            np.testing.assert_allclose(ts[0, :3, 3], [.01, -.01, 0], atol=1e-8)
            np.testing.assert_allclose(ts[:, :3, :3] @ [.01, 0, 0] + ts[:, :3, 3],
                                       [[.01, 0, 0]] * 3, atol=1e-8)
            est.set_symmetry_policy(enabled=True, symmetry_axes=["y_full"])
            _, ptr, count, axis, point, *_ = self.lib.fp_set_symmetry_policy.call_args.args
            self.assertEqual((ptr, count, point), (None, 0, None))
            self.assertEqual(axis[:3], [0, 1, 0])

    def test_pose_and_original_are_distinct_when_enabled(self):
        with self.estimator() as est:
            before = est.register(self.single)
            np.testing.assert_array_equal(before.raw_pose, before.pose)
            self.lib.fp_get_raw_pose.assert_not_called()
            est.set_symmetry_policy(enabled=True, symmetry_axes=["z_180"])
            tracked = est.track((self.frame.rgb, self.depth, self.frame.k))
            self.assertEqual(tracked.raw_pose[0, 3], 0.25)
            self.assertEqual(tracked.pose[0, 3], 0)
            est.reset_tracking()
            self.assertEqual(self.lib.fp_clear_tracking.call_args.args[0], est.handle)
            self.assertEqual(est.register(self.single).raw_pose[0, 3], 0.25)
            est.set_symmetry_policy()
            disabled = est.register(self.single)
            np.testing.assert_array_equal(disabled.raw_pose, disabled.pose)
            self.assertEqual(self.lib.fp_get_raw_pose.call_count, 2)
        with self.assertRaises(FoundationPoseError):
            est.reset_tracking()

    def test_invalid_policy_is_rejected_before_native_call(self):
        invalid = [
            {}, dict(symmetry_axes="z_180"), dict(symmetry_axes=["z_0"]),
            dict(symmetry_axes=["z_360"]), dict(symmetry_axes=["z_123"]),
            dict(symmetry_axes=["x_full", "z_90"]), dict(symmetry_axes=["x_90junk"]),
            dict(symmetry_axes=["z_90"], continuous_axis=[1, 0, 0]),
            dict(symmetry_transforms=np.eye(4)), dict(symmetry_transforms=[np.full((4, 4), np.nan)]),
            dict(symmetry_transforms=[np.diag([1, 1, -1, 1])]), dict(symmetry_transforms=[np.eye(4)] * 257),
            dict(continuous_axis=[0, 0, 0]), dict(continuous_axis=[0, np.inf, 1]),
            dict(continuous_axis=[1, 0]), dict(continuous_axis=["1", "0", "0"]),
            dict(axis_point_m=[0, 0, 1]), dict(symmetry_axes=["y_full"], axis_point_m=[1, 0]),
        ]
        with self.estimator() as est:
            for kwargs in invalid:
                with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, TypeError)):
                    est.set_symmetry_policy(enabled=True, **kwargs)
            with self.assertRaises(TypeError):
                est.set_symmetry_policy(enabled="false")
            with self.assertRaises(ValueError):
                est.set_symmetry_policy(symmetry_axes=["z_180"])
            self.lib.fp_set_symmetry_policy.assert_not_called()

    def test_legacy_and_failed_activation(self):
        with self.estimator() as est:
            self.lib.fp_set_symmetry_policy.return_value = 1
            with self.assertRaises(FoundationPoseError):
                est.set_symmetry_policy(enabled=True, symmetry_axes=["x_full"])
            est.register(self.single)
            self.lib.fp_get_raw_pose.assert_not_called()
        del self.lib.fp_set_symmetry_policy, self.lib.fp_clear_tracking, self.lib.fp_get_raw_pose
        with self.estimator() as est:
            est.set_symmetry_policy()
            est.register(self.single)
            with self.assertRaisesRegex(FoundationPoseError, "fp_set_symmetry_policy"):
                est.set_symmetry_policy(enabled=True, symmetry_axes=["x_full"])
            with self.assertRaisesRegex(FoundationPoseError, "fp_clear_tracking"):
                est.reset_tracking()

    def test_legacy_four_argument_reset_is_never_called(self):
        del self.lib.fp_clear_tracking
        legacy = self.lib.fp_reset_tracking
        legacy.argtypes = [C.c_void_p, C.POINTER(C.c_float), C.c_char_p, C.c_size_t]
        with self.estimator() as est:
            with self.assertRaisesRegex(FoundationPoseError, "fp_clear_tracking"):
                est.reset_tracking()
        legacy.assert_not_called()

    def test_group_queues_copies_handles_errors_and_skips_inactive_objects(self):
        transforms = np.array([np.diag([1, -1, -1, 1])], dtype=np.float64)
        setter = self.lib.fp_set_symmetry_policy
        setter.side_effect = [1, 0, 1, 0]
        with self.group() as group:
            group.set_symmetry_policy("left", enabled=True, symmetry_axes=["z_180"])
            group.set_symmetry_policy("left")
            group.set_symmetry_policy("right", enabled=True, symmetry_transforms=transforms,
                                      continuous_axis=[2, 0, 0], axis_point_m=[0, .02, 0])
            transforms[:] = 0
            with self.assertRaises(FoundationPoseError):
                group.register(*self.multi)
            self.lib.fp_group_destroy.assert_called_once_with(11)
            results = group.register(*self.multi)
            handle, ptr, count, axis, point, *_ = setter.call_args.args
            self.assertEqual((handle, count), (101, 1))
            self.assertEqual(ptr[5], -1)
            self.assertEqual(axis[:3], [2, 0, 0])
            self.assertAlmostEqual(point[1], .02)
            self.assertEqual(results[1].raw_pose[0, 3], 0.25)
            with self.assertRaises(FoundationPoseError):
                group.set_symmetry_policy("right")
            results = group.track(self.frame, self.depth)
            self.assertEqual(results[1].raw_pose[0, 3], 0.25)
            for status in (1, 2):
                skipped = group._pose_estimates_from_ctypes((PoseResult * 2)(), [0, status])
                self.assertIsNone(skipped[1].raw_pose)
            self.assertEqual(self.lib.fp_get_raw_pose.call_count, 2)
            group.reset_tracking("right")
            self.assertEqual(self.lib.fp_clear_tracking.call_args.args[0], 101)
            with self.assertRaises(ValueError):
                group.reset_tracking("unknown")
            group.set_symmetry_policy("right")
            group.track(self.frame, self.depth)
            self.assertEqual(self.lib.fp_get_raw_pose.call_count, 2)


@unittest.skipUnless(os.environ.get("FP_TEST_GPU") == "1", "requires GPU and FP models")
class TestSymmetryGPU(unittest.TestCase):
    def test_combined_policies_reset_and_raw_tracking(self):
        frame, mask, depth = inputs()
        options = EstimatorOptions.from_env(os.environ["FP_CAD_PATH"], mesh_unit_scale=.001)
        library = FPLibrary(os.environ["FP_LIBRARY"])
        cfg = RuntimeConfig(n_hypotheses=252, batch_size=252, capture_cuda_graph=False)
        with Estimator(options, cfg, library=library) as est:
            est.set_registration_policy(early_selection=True, depth_guard=True)
            first = est.register((frame.rgb, depth, mask, frame.k), n_refine=5)
            tracked = est.track((frame.rgb, depth, frame.k), n_refine=2)
            est.set_symmetry_policy(enabled=True, symmetry_axes=["z_180"])
            est.reset_tracking()
            with self.assertRaises(FoundationPoseError):
                library.get_raw_pose(est.handle)
            with self.assertRaises(FoundationPoseError):
                est.track((frame.rgb, depth, frame.k))
            result = est.register((frame.rgb, depth, mask, frame.k), n_refine=5)
            np.testing.assert_array_equal(result.pose, first.pose)
            np.testing.assert_array_equal(result.raw_pose, first.pose)
            np.testing.assert_array_equal(
                est.track((frame.rgb, depth, frame.k), n_refine=2).raw_pose, tracked.pose
            )

    def test_group_resets_are_independent(self):
        frame, mask, depth = inputs()
        opts = EstimatorOptions.from_env(os.environ["FP_CAD_PATH"], mesh_unit_scale=.001)
        options = RegisterOptions(Path(os.environ["FP_LIBRARY"]), opts.refine_model_path,
                                  opts.score_model_path, opts.engine_cache_dir, n_hypotheses=252)
        objects = [ObjectSpec(name, opts.cad_path, .001) for name in ("left", "right")]
        with MultiObjectEstimator(options) as group:
            group.set_symmetry_policy("right", enabled=True, symmetry_axes=["z_full"])
            results = group.register(frame, objects, {"left": mask, "right": mask}, depth)
            np.testing.assert_array_equal(results[1].raw_pose, results[0].pose)
            group.reset_tracking("right")
            left, right = group.track(frame, depth, active=[True, False])
            self.assertEqual(left.status_name, "OK")
            self.assertEqual(right.status_name, "SKIPPED")
            self.assertIsNone(right.raw_pose)
            with self.assertRaises(RuntimeError):
                group.track(frame, depth, active=[False, True])


if __name__ == "__main__":
    unittest.main()
