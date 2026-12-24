# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""High-level single-object estimator API."""

from __future__ import annotations

import ctypes as C
import time
from numbers import Real
from typing import Any

import numpy as np

from foundation_pose_nvidia.bindings import Config, CreateOptions, FPLibrary, PoseResult, load_library
from foundation_pose_nvidia.core.config import RuntimeConfig
from foundation_pose_nvidia.exceptions import FoundationPoseError
from foundation_pose_nvidia.core.frame import RgbdFrame
from foundation_pose_nvidia.core.options import EstimatorOptions
from foundation_pose_nvidia.core.types import PoseEstimate


class Estimator:
    """Context-managed wrapper around fp_create / fp_register_frame / fp_track_frame."""

    def __init__(
        self,
        options: EstimatorOptions,
        config: RuntimeConfig | Config,
        *,
        library: FPLibrary | None = None,
        obj_id: int = 0,
        prepare_batch: int | None = None,
        prepare_track_batch: bool = False,
    ):
        self.handle = None
        self._owns_library = library is None
        self.library = library or load_library(print_build_info=True)
        self.lib = self.library.cdll
        self.obj_id = int(obj_id)
        self.setup_timings: list[dict[str, Any]] = []
        self._strings = options.encoded_strings()

        if isinstance(config, RuntimeConfig):
            self._config = config.to_ctypes(self.library)
        else:
            self._config = config

        create_options = CreateOptions(
            C.c_char_p(self._strings[0]),
            int(options.device_id),
            C.c_float(options.mesh_unit_scale),
            C.c_char_p(self._strings[1]),
            C.c_char_p(self._strings[2]),
            C.c_char_p(self._strings[3]),
            C.c_char_p(self._strings[4]),
            C.c_char_p(self._strings[5]),
            C.c_char_p(self._strings[6]),
            C.c_char_p(self._strings[7]),
            C.c_char_p(self._strings[8]),
            C.c_char_p(self._strings[9]),
            C.c_char_p(self._strings[10]),
        )
        err = C.create_string_buffer(4096)
        start = time.perf_counter()
        self.handle = self.lib.fp_create(
            C.byref(create_options), C.byref(self._config), err, len(err)
        )
        create_elapsed = time.perf_counter() - start
        self.setup_timings.append(
            {
                "obj_id": self.obj_id,
                "type": "create_estimator",
                "time_s": create_elapsed,
                "cad_path": str(options.cad_path),
            }
        )
        if not self.handle:
            raise FoundationPoseError(err.value.decode("utf-8"))

        try:
            if options.prepare and prepare_batch is not None:
                self._prepare(int(prepare_batch))
            elif prepare_track_batch:
                self._prepare(1)
        except BaseException:
            self.close()
            raise

    @property
    def config(self) -> Config:
        return self._config

    def set_early_selection(self, selection_round: int) -> None:
        """Rank registration hypotheses after this many rounds. Zero disables early selection.

        Early selection applies when there are multiple hypotheses and
        0 < selection_round < n_refine. For example, with set_early_selection(3)
        and n_refine=5, the estimator ranks all poses after three rounds and
        refines only the winner for two more rounds. It reports the score from
        round three and seeds tracking with the final pose. Enabling early
        selection requires CUDA graph capture to be off.
        """
        self.library.set_early_selection(self.handle, selection_round)

    def _prepare(self, batch_size: int) -> None:
        err = C.create_string_buffer(4096)
        start = time.perf_counter()
        status = self.lib.fp_prepare(self.handle, batch_size, err, len(err))
        self.library.synchronize()
        prepare_elapsed = time.perf_counter() - start
        self.setup_timings.append(
            {
                "obj_id": self.obj_id,
                "type": "prepare_estimator",
                "time_s": prepare_elapsed,
                "batch_size": batch_size,
            }
        )
        if status != 0:
            raise FoundationPoseError(err.value.decode("utf-8"))

    def close(self) -> None:
        if self.handle:
            self.lib.fp_destroy(self.handle)
            self.handle = None

    __del__ = close

    def __enter__(self) -> Estimator:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def register(
        self,
        frame: RgbdFrame | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        *,
        n_refine: int = -1,
        n_hypotheses: int = -1,
        fallback_rotation_deg: float | None = None,
    ) -> PoseEstimate:
        """Return the final pose and the ScoreNet output at selection time.

        For re-registration of the same instance, set fallback_rotation_deg
        strictly between 0 and 180. If the refined early winner differs from
        the last successful pose by more than this angle, registration retries
        with the full schedule for this call. Without a previous pose or active
        early selection, registration proceeds normally.

        A retry sets fallback_used and returns the full-round score. Otherwise
        early selection reports the score from before the final refinements.
        Revalidate thresholds used to accept or reject registrations.
        """
        if isinstance(frame, RgbdFrame):
            if frame.mask is None:
                raise ValueError("register requires a mask")
            rgb, depth_m, mask, intrinsics = frame.rgb, frame.depth_m, frame.mask, frame.intrinsics
        else:
            rgb, depth_m, mask, intrinsics = frame
        return self._register_arrays(
            rgb, depth_m, mask, intrinsics, n_refine, n_hypotheses,
            fallback_rotation_deg=fallback_rotation_deg,
        )

    def track(
        self,
        frame: RgbdFrame | tuple[np.ndarray, np.ndarray, np.ndarray],
        *,
        n_refine: int = -1,
    ) -> PoseEstimate:
        if isinstance(frame, RgbdFrame):
            view = frame.to_image_view(with_mask=False)
        else:
            rgb, depth_m, k = frame
            view = RgbdFrame(rgb, depth_m, k).to_image_view(with_mask=False)
        return self._track_view(view, n_refine)

    def register_arrays(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        mask: np.ndarray,
        intrinsics: np.ndarray,
        n_refine: int,
        n_hypotheses: int,
        *,
        fallback_rotation_deg: float | None = None,
    ) -> tuple[tuple[np.ndarray, float], float]:
        """Return ((pose, score), elapsed). Use register to inspect fallback_used."""
        result = self._register_arrays(
            rgb, depth_m, mask, intrinsics, n_refine, n_hypotheses,
            fallback_rotation_deg=fallback_rotation_deg,
        )
        return (result.pose, result.score), result.elapsed_s

    def track_arrays(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        intrinsics: np.ndarray,
        n_refine: int,
    ) -> tuple[np.ndarray, float]:
        """Benchmark-compatible track API (returns (pose, elapsed))."""
        result = self.track((rgb, depth_m, intrinsics), n_refine=n_refine)
        return result.pose, result.elapsed_s

    def _register_arrays(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        mask: np.ndarray,
        intrinsics: np.ndarray,
        n_refine: int,
        n_hypotheses: int,
        *,
        fallback_rotation_deg: float | None = None,
    ) -> PoseEstimate:
        fallback = None
        if fallback_rotation_deg is not None:
            deg = fallback_rotation_deg
            if isinstance(deg, bool) or not isinstance(deg, Real):
                raise TypeError("fallback_rotation_deg must be a real number")
            # A value near a boundary can round to 0 or 180 in the C API.
            if not 0 < deg < 180 or not 0 < C.c_float(deg).value < 180:
                raise ValueError("fallback_rotation_deg must be strictly between 0 and 180")
            fallback = getattr(self.lib, "fp_register_frame_with_fallback", None)
            if fallback is None:
                raise FoundationPoseError(
                    "Update the native library to use fp_register_frame_with_fallback"
                )

        view = RgbdFrame(rgb, depth_m, intrinsics, mask).to_image_view(with_mask=True)
        result = PoseResult()
        fallback_used = C.c_int()
        err = C.create_string_buffer(4096)
        self.library.synchronize()
        start = time.perf_counter()
        if fallback is None:
            status = self.lib.fp_register_frame(
                self.handle, C.byref(view), n_refine, n_hypotheses, C.byref(result), err, len(err)
            )
        else:
            status = fallback(
                self.handle, C.byref(view), n_refine, n_hypotheses, fallback_rotation_deg,
                C.byref(result), C.byref(fallback_used), err, len(err),
            )
        self.library.synchronize()
        elapsed = time.perf_counter() - start
        if status != 0:
            raise FoundationPoseError(err.value.decode("utf-8"))
        return PoseEstimate.from_ctypes(
            result.pose_row_major, result.score, elapsed, fallback_used=bool(fallback_used.value)
        )

    def _track_view(self, view: Any, n_refine: int) -> PoseEstimate:
        result = PoseResult()
        err = C.create_string_buffer(4096)
        self.library.synchronize()
        start = time.perf_counter()
        status = self.lib.fp_track_frame(
            self.handle,
            C.byref(view),
            n_refine,
            C.byref(result),
            err,
            len(err),
        )
        self.library.synchronize()
        elapsed = time.perf_counter() - start
        if status != 0:
            raise FoundationPoseError(err.value.decode("utf-8"))
        return PoseEstimate.from_ctypes(result.pose_row_major, result.score, elapsed)
