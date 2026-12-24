# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PoseEstimate:
    """Object pose returned by register/track."""

    pose: np.ndarray  # 4x4 row-major object-to-camera SE(3), meters
    score: float
    elapsed_s: float
    fallback_used: bool = False  # True when registration retried with the full schedule.

    @classmethod
    def from_ctypes(
        cls, pose_row_major, score: float, elapsed_s: float, *, fallback_used: bool = False
    ) -> PoseEstimate:
        pose = np.asarray(pose_row_major, dtype=np.float32).reshape(4, 4).copy()
        return cls(pose, float(score), float(elapsed_s), fallback_used=fallback_used)
