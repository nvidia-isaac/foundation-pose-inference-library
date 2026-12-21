# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of registration policy bindings, including legacy libraries."""

import ctypes as C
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
    RuntimeConfig,
)


class TestRegistrationPolicy(unittest.TestCase):
    def setUp(self):
        self.lib = MagicMock()
        self.lib.fp_create.return_value = 0x1_0000_0001
        self.lib.fp_set_registration_policy.return_value = 0
        self.path = Path(__file__)

    def estimator(self):
        with patch("ctypes.CDLL", return_value=self.lib):
            library = FPLibrary(self.path, print_build_info=False)
        options = EstimatorOptions(self.path, self.path, self.path, self.path.parent)
        return Estimator(options, RuntimeConfig(), library=library)

    def test_opt_in_and_reset(self):
        with self.estimator() as est:
            setter = self.lib.fp_set_registration_policy
            setter.assert_not_called()
            self.assertEqual(
                setter.argtypes, [C.c_void_p, C.c_int, C.c_int, C.c_char_p, C.c_size_t]
            )
            self.assertIs(setter.restype, C.c_int)
            est.set_registration_policy(early_selection=True, depth_guard=True)
            setter.assert_called_once_with(est.handle, 1, 1, ANY, ANY)
            est.set_registration_policy()
            setter.assert_called_with(est.handle, 0, 0, ANY, ANY)
        with self.assertRaises(FoundationPoseError):
            est.set_registration_policy(depth_guard=True)

    def test_requires_keyword_booleans(self):
        with self.estimator() as est:
            with self.assertRaises(TypeError):
                est.set_registration_policy(True)
            with self.assertRaises(TypeError):
                est.set_registration_policy(early_selection=1)
            with self.assertRaises(TypeError):
                est.set_registration_policy(depth_guard="false")
            self.lib.fp_set_registration_policy.assert_not_called()

    def test_legacy_library(self):
        del self.lib.fp_set_registration_policy
        with self.estimator() as est:
            est.set_registration_policy()
            with self.assertRaisesRegex(FoundationPoseError, "fp_set_registration_policy"):
                est.set_registration_policy(depth_guard=True)

    def test_native_error(self):
        def reject(handle, early, guard, err, size):
            err.value = b"cannot use early selection with CUDA graph capture"
            return -1

        self.lib.fp_set_registration_policy.side_effect = reject
        with self.estimator() as est, self.assertRaisesRegex(FoundationPoseError, "CUDA graph"):
            est.set_registration_policy(early_selection=True)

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

    def test_per_object_policy(self):
        est, inputs = self.group_estimator()
        with patch("ctypes.CDLL", return_value=self.lib), est:
            est.set_registration_policy("right", depth_guard=True)
            est.register(*inputs)
            self.lib.fp_group_handle.assert_called_once_with(8, 1)
            self.lib.fp_set_registration_policy.assert_called_once_with(9, 0, 1, ANY, ANY)
            est.set_registration_policy("left", early_selection=True)
            self.lib.fp_group_handle.assert_called_with(8, 0)
            self.lib.fp_set_registration_policy.assert_called_with(9, 1, 0, ANY, ANY)
            with self.assertRaises(ValueError):
                est.set_registration_policy("missing", depth_guard=True)
        self.lib.fp_destroy.assert_not_called()
        self.lib.fp_group_destroy.assert_called_once_with(8)

    def test_failed_group_policy_is_retried(self):
        est, inputs = self.group_estimator()
        self.lib.fp_set_registration_policy.side_effect = [-1, 0]
        with patch("ctypes.CDLL", return_value=self.lib), est:
            est.set_registration_policy("left", early_selection=True)
            with self.assertRaises(FoundationPoseError):
                est.register(*inputs)
            self.lib.fp_group_register_frame.assert_not_called()
            self.lib.fp_group_destroy.assert_called_once_with(8)
            est.register(*inputs)
            self.assertEqual(self.lib.fp_set_registration_policy.call_count, 2)
            self.assertEqual(self.lib.fp_group_register_frame.call_count, 1)

    def test_group_setup_failure_reapplies_policies_on_retry(self):
        est, inputs = self.group_estimator()
        est.options.prepare = True
        self.lib.fp_group_create.side_effect = [8, 9, 10]
        self.lib.fp_group_size.side_effect = [1, 2, 2]
        self.lib.fp_group_prepare.side_effect = [1, 0]
        self.lib.fp_set_symmetry_policy.return_value = 0
        self.lib.fp_get_raw_pose.return_value = 0
        with patch("ctypes.CDLL", return_value=self.lib), est:
            est.set_registration_policy("left", early_selection=True)
            est.set_symmetry_policy("right", enabled=True, symmetry_axes=["z_180"])
            for handle, failure in [(8, "fp_group_size"), (9, "fp_group_prepare")]:
                with self.assertRaisesRegex(RuntimeError, failure):
                    est.register(*inputs)
                self.lib.fp_group_destroy.assert_called_with(handle)
                self.lib.fp_group_register_frame.assert_not_called()
                self.assertIsNone(est.group)
            est.register(*inputs)
            self.assertEqual(self.lib.fp_set_registration_policy.call_count, 2)
            self.assertEqual(self.lib.fp_set_symmetry_policy.call_count, 2)
            self.lib.fp_group_prepare.assert_called_with(10, est.options.n_hypotheses, ANY, ANY)
            self.lib.fp_group_register_frame.assert_called_once()


if __name__ == "__main__":
    unittest.main()
