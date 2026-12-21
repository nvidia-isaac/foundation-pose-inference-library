# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""High-level multi-object group registration API."""

from __future__ import annotations

import ctypes as C
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from foundation_pose_nvidia.bindings import CreateOptions, FPLibrary, PoseResult, load_library
from foundation_pose_nvidia.bindings._symmetry import SymmetryPolicy, symmetry_policy
from foundation_pose_nvidia.core.frame import RgbdFrame

STATUS_NAMES = {
    0: "OK",
    1: "FAILED",
    2: "SKIPPED",
}


@dataclass
class ObjectSpec:
    name: str
    cad_path: Path
    mesh_unit_scale: float = 1.0


@dataclass(frozen=True)
class MultiObjectPoseEstimate:
    """Object pose returned by multi-object register/track."""

    object_spec: ObjectSpec
    pose: np.ndarray
    score: float
    status: int
    status_name: str
    raw_pose: np.ndarray | None = None  # None for skipped or failed objects.


@dataclass
class RegisterOptions:
    library_path: Path
    refine_model_path: Path
    score_model_path: Path
    engine_cache_dir: Path
    device_id: int = 0
    n_hypotheses: int = 64
    n_refine: int = 3
    capture_cuda_graph: bool = False
    prepare: bool = True
    refine_translation_output_name: str = "trans"
    refine_rotation_output_name: str = "rot"
    score_output_name: str = "score"


def _c_bytes(path: Path | str | None) -> bytes | None:
    if path is None:
        return None
    return str(path).encode("utf-8")


class MultiObjectEstimator:
    """Application-level wrapper around the FoundationPose fp_group_* API."""

    def __init__(self, options: RegisterOptions):
        self.options = options
        self.options.engine_cache_dir.mkdir(parents=True, exist_ok=True)
        self.library = None
        self.lib = None
        self.group = None
        self.objects: list[ObjectSpec] = []
        self.config = None
        self._strings: list[bytes] = []
        self._pending_policies: dict[str, tuple[bool, bool]] = {}
        self._symmetries: dict[str, SymmetryPolicy] = {}

    def close(self) -> None:
        group = getattr(self, "group", None)
        lib = getattr(self, "lib", None)
        if group and lib:
            lib.fp_group_destroy(group)
        self.group = None
        self.lib = None
        self.library = None
        self.objects = []
        self.config = None
        self._strings = []
        self._pending_policies.clear()
        self._symmetries.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> MultiObjectEstimator:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def set_registration_policy(
        self, object_name: str, *, early_selection: bool = False, depth_guard: bool = False
    ) -> None:
        """Set Estimator registration options for one object by its unique name.

        Calls before the first register are applied when the group is created.
        Pass just the object name to restore the default policy.
        """
        if not self.group:
            FPLibrary.validate_registration_policy(early_selection, depth_guard)
            if early_selection or depth_guard:
                self._pending_policies[object_name] = (early_selection, depth_guard)
            else:
                self._pending_policies.pop(object_name, None)
            return
        self.library.set_registration_policy(
            self._object_handle(object_name), early_selection, depth_guard
        )

    def _object_handle(self, object_name: str) -> int:
        indices = [i for i, obj in enumerate(self.objects) if obj.name == object_name]
        if len(indices) != 1:
            raise ValueError(f"Expected exactly one object named {object_name!r}")
        return self.lib.fp_group_handle(self.group, indices[0])

    def set_symmetry_policy(
        self,
        object_name: str,
        *,
        enabled: bool = False,
        symmetry_axes: Sequence[str] = (),
        symmetry_transforms: ArrayLike = (),
        continuous_axis: ArrayLike | None = None,
        axis_point_m: ArrayLike | None = None,
    ) -> None:
        """Set output alignment for a uniquely named object before or after registration."""
        policy = symmetry_policy(
            enabled, symmetry_axes, symmetry_transforms, continuous_axis, axis_point_m
        )
        if self.group:
            self.library.set_symmetry_policy(self._object_handle(object_name), policy)
        if policy is None:
            self._symmetries.pop(object_name, None)
        else:
            self._symmetries[object_name] = policy

    def reset_tracking(self, object_name: str) -> None:
        """Forget a single track without changing policies or other object histories."""
        if not self.group:
            raise RuntimeError("reset_tracking requires an existing group")
        self.library.reset_tracking(self._object_handle(object_name))

    def _create_group(self, frame: Any, objects: list[ObjectSpec]) -> None:
        if self.group:
            if [obj.name for obj in objects] != [obj.name for obj in self.objects]:
                raise ValueError("Cannot reuse a multi-object group with different objects")
            return

        self.library = load_library(self.options.library_path, print_build_info=False)
        self.library.bind_group_api(len(objects))
        self.lib = self.library.cdll
        self.config = self.library.default_config()
        self.config.max_image_width = int(frame.rgb.shape[1])
        self.config.max_image_height = int(frame.rgb.shape[0])
        if self.options.n_hypotheses > 0:
            self.config.n_hypotheses = self.options.n_hypotheses
        if self.options.n_refine >= 0:
            self.config.n_refine_iters = self.options.n_refine
        self.config.capture_cuda_graph = 1 if self.options.capture_cuda_graph else 0

        self.objects = list(objects)
        create_options = (CreateOptions * len(objects))()
        self._strings = []
        for idx, obj in enumerate(objects):
            cad = _c_bytes(obj.cad_path)
            refine = _c_bytes(self.options.refine_model_path)
            score = _c_bytes(self.options.score_model_path)
            cache = _c_bytes(self.options.engine_cache_dir)
            refine_trans_output = self.options.refine_translation_output_name.encode("utf-8")
            refine_rot_output = self.options.refine_rotation_output_name.encode("utf-8")
            score_output = self.options.score_output_name.encode("utf-8")
            self._strings.extend(  # type: ignore[arg-type]
                [cad, refine, score, cache, refine_trans_output, refine_rot_output, score_output]
            )
            create_options[idx].cad_path = cad
            create_options[idx].device_id = self.options.device_id
            create_options[idx].mesh_unit_scale = obj.mesh_unit_scale
            create_options[idx].refine_model_path = refine
            create_options[idx].score_model_path = score
            create_options[idx].engine_cache_dir = cache
            create_options[idx].rendered_input_name = b"inputA"
            create_options[idx].observed_input_name = b"inputB"
            create_options[idx].refine_translation_output_name = refine_trans_output
            create_options[idx].refine_rotation_output_name = refine_rot_output
            create_options[idx].score_output_name = score_output

        err = C.create_string_buffer(4096)
        self.group = self.lib.fp_group_create(
            create_options, len(objects), C.byref(self.config), err, len(err)
        )
        if not self.group:
            raise RuntimeError(
                f"fp_group_create failed: {err.value.decode(errors='replace')}"
            )
        try:
            size = self.lib.fp_group_size(self.group)
            if size != len(objects):
                raise RuntimeError(f"fp_group_size returned {size}, expected {len(objects)}")
            for name, (early, guard) in self._pending_policies.items():
                self.set_registration_policy(name, early_selection=early, depth_guard=guard)
            for name, policy in self._symmetries.items():
                self.library.set_symmetry_policy(self._object_handle(name), policy)
            if self.options.prepare:
                rc = self.lib.fp_group_prepare(self.group, self.config.n_hypotheses, err, len(err))
                if rc != 0:
                    raise RuntimeError(
                        f"fp_group_prepare failed for {rc} object(s): "
                        f"{err.value.decode(errors='replace')}"
                    )
        except BaseException:
            # A retry must recreate the group and apply all requested policies again.
            self.lib.fp_group_destroy(self.group)
            self.group = None
            raise
        self._pending_policies.clear()

    def _pose_estimates_from_ctypes(
        self,
        results: Any,
        statuses: Any,
    ) -> list[MultiObjectPoseEstimate]:
        estimates: list[MultiObjectPoseEstimate] = []
        for idx, obj in enumerate(self.objects):
            status = int(statuses[idx])
            pose = np.asarray(results[idx].pose_row_major, dtype=np.float32).reshape(4, 4).copy()
            raw = pose if status == 0 else None
            if status == 0 and obj.name in self._symmetries:
                raw = self.library.get_raw_pose(self.lib.fp_group_handle(self.group, idx))
            estimates.append(
                MultiObjectPoseEstimate(
                    object_spec=obj,
                    pose=pose,
                    raw_pose=raw,
                    score=float(results[idx].score),
                    status=status,
                    status_name=STATUS_NAMES.get(status, "UNKNOWN"),
                )
            )
        return estimates

    def register(
        self,
        frame: Any,
        objects: list[ObjectSpec],
        masks: dict[str, np.ndarray],
        depth: np.ndarray,
    ) -> list[MultiObjectPoseEstimate]:
        self._create_group(frame, objects)
        if not self.group or not self.lib:
            raise RuntimeError("Multi-object group was not created")

        view = RgbdFrame(frame.rgb, depth, frame.k).to_image_view(with_mask=False)
        mask_arrays = [
            np.ascontiguousarray(masks[obj.name], dtype=np.uint8) for obj in self.objects
        ]
        mask_array_type = C.POINTER(C.c_uint8) * len(self.objects)
        mask_ptrs = mask_array_type(
            *[
                mask.ctypes.data_as(C.POINTER(C.c_uint8))
                for mask in mask_arrays
            ]
        )
        results = (PoseResult * len(self.objects))()
        statuses = (C.c_int * len(self.objects))()
        err = C.create_string_buffer(4096)
        rc = self.lib.fp_group_register_frame(
            self.group,
            C.byref(view),
            mask_ptrs,
            self.options.n_refine,
            self.options.n_hypotheses,
            results,
            statuses,
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(
                f"fp_group_register_frame failed for {rc} object(s): "
                f"{err.value.decode(errors='replace')}"
            )

        return self._pose_estimates_from_ctypes(results, statuses)

    def track(
        self,
        frame: Any,
        depth: np.ndarray,
        *,
        active: dict[str, bool] | list[bool] | None = None,
        n_refine: int = -1,
    ) -> list[MultiObjectPoseEstimate]:
        if not self.group or not self.lib:
            raise RuntimeError("track requires a prior successful register call")

        view = RgbdFrame(frame.rgb, depth, frame.k).to_image_view(with_mask=False)
        active_ptr = None
        active_array = None
        if active is not None:
            if isinstance(active, dict):
                flags = [1 if active.get(obj.name, True) else 0 for obj in self.objects]
            else:
                flags = [1 if value else 0 for value in active]
                if len(flags) != len(self.objects):
                    raise ValueError(
                        f"active has {len(flags)} entries, expected {len(self.objects)}"
                    )
            active_array = (C.c_int * len(self.objects))(*flags)
            active_ptr = active_array

        results = (PoseResult * len(self.objects))()
        statuses = (C.c_int * len(self.objects))()
        err = C.create_string_buffer(4096)
        rc = self.lib.fp_group_track_frame(
            self.group,
            C.byref(view),
            active_ptr,
            n_refine,
            results,
            statuses,
            err,
            len(err),
        )
        if rc != 0:
            raise RuntimeError(
                f"fp_group_track_frame failed for {rc} object(s): "
                f"{err.value.decode(errors='replace')}"
            )

        return self._pose_estimates_from_ctypes(results, statuses)
