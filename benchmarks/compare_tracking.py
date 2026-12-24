# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare rotation jumps, registration latency and tracking latency in two dense YCB-V benchmark runs."""

import argparse
import json
from pathlib import Path

import numpy as np


def targets(root: Path) -> dict:
    """Require one unambiguous target per keyframe and exactly the expected files."""
    manifest = root / "selected_targets_ycbv.json"
    if not manifest.is_file():
        raise ValueError(f"Missing {manifest}. Use the default --selected-targets-path in both runs.")
    selected = {}
    for row in json.loads(manifest.read_bytes()):
        key = row["scene_id"], row["obj_id"]
        frames = selected.setdefault(key, set())
        if row.get("inst_count", 1) != 1 or row["im_id"] in frames:
            raise ValueError(f"Ambiguous target in {manifest}: {row}")
        frames.add(row["im_id"])
    expected = {f"{scene:06d}_{obj:06d}.npz" for scene, obj in selected}
    found = {p.name for p in (root / "trajectories").glob("*.npz")}
    if not expected or found != expected:
        raise ValueError(f"Missing or extra trajectories in {root}: {sorted(expected ^ found)}")
    return selected


def motion(rotations: np.ndarray) -> np.ndarray:
    """Remove numerical drift from proper rotations and compute camera-frame steps."""
    if not np.isfinite(rotations).all():
        raise ValueError("Nonfinite rotation")
    u, scales, vt = np.linalg.svd(rotations.astype(float))
    r = u @ vt
    if np.any(np.linalg.det(r) < 0) or np.any(np.abs(scales - 1) >= 0.01):
        raise ValueError("Invalid rotation")
    return r[1:] @ r[:-1].transpose(0, 2, 1)


def angle(steps: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Return the geodesic error in degrees for each relative rotation."""
    trace = np.sum(steps * reference, axis=(1, 2))
    return np.degrees(np.arccos(np.clip((trace - 1) / 2, -1, 1)))


def trajectory(path: Path, ids: np.ndarray) -> tuple:
    """Check complete, ordered predictions, positive durations and a registered seed."""
    with np.load(path, allow_pickle=False) as data:
        if not {"pose", "registered", "time_s", "im_id"} <= set(data.files):
            raise ValueError(f"Missing trajectory fields in {path}")
        pose, reg, times = data["pose"], data["registered"], data["time_s"]
        fallback = data.get("fallback_used", np.zeros(len(ids), dtype=bool))
        actual_ids = data["im_id"]
        if actual_ids.dtype.kind not in "iu" or not np.array_equal(actual_ids, ids):
            raise ValueError(f"Incomplete or unordered frame IDs in {path}")
    if reg.shape != ids.shape or reg.dtype != bool or not reg[0]:
        raise ValueError(f"Invalid registration schedule in {path}")
    if (times.dtype.kind != "f" or times.shape != ids.shape or not np.isfinite(times).all()
            or np.any(times <= 0)):
        raise ValueError(f"Invalid frame times in {path}")
    if (pose.dtype.kind != "f" or pose.shape != (len(ids), 4, 4) or not np.isfinite(pose).all()
            or np.any(pose[:, 2, 3] <= 0) or not np.allclose(pose[:, 3], [0, 0, 0, 1])):
        raise ValueError(f"Invalid object-to-camera poses in {path}")
    if (fallback.shape != ids.shape or fallback.dtype != bool or fallback[0]
            or np.any(fallback & ~reg)):
        raise ValueError(f"Invalid fallback flags in {path}")
    return motion(pose[:, :3, :3]), reg, times, int(fallback.sum())


def latency(pairs: list[np.ndarray]) -> dict:
    before, after = np.concatenate(pairs).T * 1000
    timing = {"samples": len(before)}
    for label, times in (("stock", before), ("candidate", after), ("paired_delta", after - before)):
        timing[label] = {
            "mean": float(times.mean()) if len(times) else None,
            **{f"p{q}": float(np.percentile(times, q)) if len(times) else None for q in (50, 95, 99)},
        }
    return timing


def reference(gt: dict, info: dict, ids: np.ndarray, obj: int) -> tuple:
    """Select one GT instance and restrict jumps to visible, slow-motion steps."""
    rotations, visibility = [], []
    for key in map(str, ids):
        rows = gt.get(key, [])
        matches = [i for i, row in enumerate(rows) if row["obj_id"] == obj]
        if len(matches) != 1 or len(info.get(key, [])) != len(rows):
            raise ValueError(f"Missing or ambiguous GT for object {obj} in frame {key}")
        i = matches[0]
        rotations.append(rows[i]["cam_R_m2c"])
        visibility.append(info[key][i]["visib_fract"])
    if not all(0 <= v <= 1 for v in visibility):
        raise ValueError("Invalid GT visibility")
    visible = np.array(visibility) >= 0.1
    truth = motion(np.asarray(rotations).reshape(len(ids), 3, 3))
    return truth, visible[:-1] & visible[1:] & (angle(truth, np.eye(3)) <= 10)


def compare(bop_path: Path, stock: Path, candidate: Path) -> dict:
    """Pair tracks by instance and frame. Separate re-registrations from normal calls."""
    selected = targets(stock)
    if selected != targets(candidate):
        raise ValueError("Stock and candidate selected different targets")
    ycbv = bop_path / "ycbv"
    models = json.loads((ycbv / "models/models_info.json").read_bytes())
    tracks, tracking, registrations, groups = [], [], [], {}
    previous_scene = None
    for (scene, obj), frames in sorted(selected.items()):
        if scene != previous_scene:
            folder = ycbv / "test" / f"{scene:06d}"
            gt = json.loads((folder / "scene_gt.json").read_bytes())
            info = json.loads((folder / "scene_gt_info.json").read_bytes())
            previous_scene = scene
        if min(frames) < 1 or not frames.issubset(map(int, gt)):
            raise ValueError(f"Missing selected GT frames in {folder}")
        ids = np.arange(1, max(frames) + 1)
        truth, eligible = reference(gt, info, ids, obj)
        path = Path("trajectories") / f"{scene:06d}_{obj:06d}.npz"
        base, reg, t0, retries0 = trajectory(stock / path, ids)
        new, other_reg, t1, retries1 = trajectory(candidate / path, ids)
        if not np.array_equal(reg, other_reg):
            raise ValueError(f"Registration schedules differ for {path}")
        paired = np.column_stack((t0, t1))
        tracking.append(paired[~reg])
        registrations.append(paired[reg])
        model = models[str(obj)]
        symmetric = bool(model.get("symmetries_discrete") or model.get("symmetries_continuous"))
        refresh = reg[1:] & eligible
        counts = dict(frames=len(ids), eligible_steps=int(eligible.sum()),
                      eligible_refreshes=int(refresh.sum()), refreshes=int(reg[1:].sum()),
                      stock_fallbacks=retries0, candidate_fallbacks=retries1)
        for label, steps in (("stock", base), ("candidate", new)):
            jumps = (angle(steps, truth) > 90) & eligible
            counts[f"{label}_over90"] = int(jumps.sum())
            counts[f"{label}_refresh_over90"] = int((jumps & refresh).sum())
        tracks.append(dict(scene_id=scene, obj_id=obj, symmetric=symmetric, **counts))
    count_keys = [k for k in tracks[0] if k not in ("scene_id", "obj_id", "symmetric")]
    for label, flag in (("all", None), ("symmetric", True), ("asymmetric", False)):
        rows = [row for row in tracks if flag is None or row["symmetric"] == flag]
        groups[label] = {"tracks": len(rows), **{k: sum(r[k] for r in rows) for k in count_keys}}
    return dict(groups=groups, tracks=tracks, tracking_ms=latency(tracking),
                registration_ms=latency(registrations))


def main() -> None:
    """Write a JSON comparison for two runs made with --save-trajectories."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bop_path", "stock", "candidate", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = compare(args.bop_path, args.stock, args.candidate)
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
