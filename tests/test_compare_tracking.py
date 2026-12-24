# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small CPU-only fixtures for the dense tracking comparison."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from compare_tracking import compare


def pose(degrees):
    """Return a rigid pose one metre from the camera."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 1], [0, 0, 0, 1]], np.float32)


class TestTrackingComparison(unittest.TestCase):
    """Use two objects and a mix of real turns, occlusions and false flips."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.stock, self.new = self.root / "stock", self.root / "new"
        models = self.root / "ycbv/models"
        models.mkdir(parents=True)
        (models / "models_info.json").write_text(json.dumps({
            "1": {"symmetries_discrete": [np.diag([-1, -1, 1, 1]).ravel().tolist()]}, "2": {}
        }))
        scene = self.root / "ycbv/test/000048"
        scene.mkdir(parents=True)
        self.gt_path = scene / "scene_gt.json"
        self.gt, info = {}, {}
        for i, deg in enumerate([0, 0, 180, 180, 180, 180], 1):
            self.gt[str(i)] = [{"obj_id": o, "cam_R_m2c": pose(deg)[:3, :3].ravel().tolist()}
                               for o in (2, 1)]
            info[str(i)] = [{"visib_fract": 1}, {"visib_fract": 0.09 if i == 4 else 0.1}]
        self.gt_path.write_text(json.dumps(self.gt))
        (scene / "scene_gt_info.json").write_text(json.dumps(info))
        targets = [{"scene_id": 48, "im_id": 6, "obj_id": o} for o in (1, 2)]
        self.data = dict(im_id=np.arange(1, 7), registered=np.array([1, 1, 0, 0, 0, 0], bool),
                         pose=np.stack([pose(0)] * 6), time_s=np.array([1, 1, .001, .002, .003, .004]))
        self.file = Path("trajectories/000048_000001.npz")
        for run in (self.stock, self.new):
            (run / "trajectories").mkdir(parents=True)
            (run / "selected_targets_ycbv.json").write_text(json.dumps(targets))
            np.savez(run / self.file, **self.data)
            np.savez(run / self.file.with_name("000048_000002.npz"), **self.data)
        raw = np.stack([pose(d) for d in [0, 180, 0, 180, 0, 180]])
        np.savez(self.stock / self.file, **dict(self.data, pose=raw, time_s=self.data["time_s"] * 2))

    def test_eligibility_swaps_and_paired_time(self):
        result = compare(self.root, self.stock, self.new)
        symmetric = result["groups"]["symmetric"]
        self.assertEqual(symmetric["eligible_steps"], 2)
        self.assertEqual(symmetric["eligible_refreshes"], 1)
        self.assertEqual(symmetric["stock_over90"], 2)
        self.assertEqual(symmetric["stock_refresh_over90"], 1)
        self.assertEqual(symmetric["candidate_over90"], 0)
        self.assertEqual(result["groups"]["asymmetric"]["eligible_steps"], 4)
        self.assertEqual(result["groups"]["all"]["frames"], 12)
        self.assertEqual(result["tracking_ms"]["samples"], 8)
        self.assertAlmostEqual(result["tracking_ms"]["candidate"]["p95"], 4)
        self.assertAlmostEqual(result["tracking_ms"]["paired_delta"]["p50"], -0.5)

    def test_fallback_cost_includes_all_registrations(self):
        flags = np.array([False, True, False, False, False, False])
        np.savez(self.new / self.file, **self.data, fallback_used=flags)
        result = compare(self.root, self.stock, self.new)
        self.assertEqual(result["groups"]["all"]["candidate_fallbacks"], 1)
        self.assertEqual(result["groups"]["all"]["refreshes"], 2)
        self.assertEqual(result["registration_ms"]["samples"], 4)
        self.assertEqual(result["registration_ms"]["candidate"]["mean"], 1000)
        self.assertEqual(result["registration_ms"]["stock"]["p95"], 2000)
        for i in (0, 2):  # Neither the initial seed nor a tracking call can retry.
            np.savez(self.new / self.file, **self.data, fallback_used=np.arange(6) == i)
            with self.assertRaisesRegex(ValueError, "fallback"):
                compare(self.root, self.stock, self.new)

    def test_jump_compares_motion_to_ground_truth(self):
        self.gt["2"][1]["cam_R_m2c"] = pose(8)[:3, :3].ravel().tolist()
        self.gt_path.write_text(json.dumps(self.gt))
        self.data["pose"][1] = pose(95)  # Error is 87 degrees relative to the true 8-degree turn.
        np.savez(self.new / self.file, **self.data)
        result = compare(self.root, self.stock, self.new)
        self.assertEqual(result["groups"]["symmetric"]["candidate_over90"], 0)

    def test_different_targets_or_missing_manifest(self):
        path = self.new / "selected_targets_ycbv.json"
        rows = json.loads(path.read_text())
        rows[0]["im_id"] -= 1
        path.write_text(json.dumps(rows))
        with self.assertRaisesRegex(ValueError, "different targets"):
            compare(self.root, self.stock, self.new)
        path.unlink()
        with self.assertRaisesRegex(ValueError, "selected-targets-path"):
            compare(self.root, self.stock, self.new)

    def test_invalid_or_unpaired_predictions(self):
        for key, value in (("registered", np.array([1, 0, 0, 0, 0, 0], bool)),
                           ("im_id", [1, 2, 4, 5, 6, 7]), ("time_s", [0] * 6),
                           ("pose", np.full((6, 4, 4), np.nan)), ("pose", np.eye(4))):
            np.savez(self.new / self.file, **dict(self.data, **{key: value}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(self.root, self.stock, self.new)
        (self.new / self.file).unlink()
        with self.assertRaisesRegex(ValueError, "trajectories"):
            compare(self.root, self.stock, self.new)

    def test_ambiguous_gt(self):
        self.gt["2"].append(self.gt["2"][1])
        self.gt_path.write_text(json.dumps(self.gt))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            compare(self.root, self.stock, self.new)


if __name__ == "__main__":
    unittest.main()
