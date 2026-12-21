# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate symmetry metadata once, including policies queued before group creation."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike


@dataclass(frozen=True)
class SymmetryPolicy:
    """Owned, contiguous copies of the object-frame transforms and optional spin axis."""

    transforms: np.ndarray
    axis: np.ndarray | None
    point: np.ndarray | None


def _array(value: ArrayLike, name: str) -> np.ndarray:
    """Copy real inputs so caller mutations cannot alter a pending policy."""
    values = np.asarray(value)
    if values.dtype.kind not in "iuf":
        raise TypeError(f"{name} must contain real numbers")
    with np.errstate(over="ignore"):
        values = values.astype(np.float32, order="C", copy=True)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain finite float32 values")
    return values


def _cyclic(axis: int, step: int, point: np.ndarray | None) -> np.ndarray:
    """Expand one rotation generator into its non-identity powers about point."""
    if not 2 <= step <= 180 or 360 % step:
        raise ValueError("Symmetry step must divide 360 and be between 2 and 180 degrees")
    angles = np.deg2rad(np.arange(step, 360, step))
    transforms = np.tile(np.eye(4, dtype=np.float32), (len(angles), 1, 1))
    i, j = (axis + 1) % 3, (axis + 2) % 3
    transforms[:, i, i] = transforms[:, j, j] = np.cos(angles)
    transforms[:, j, i] = np.sin(angles)
    transforms[:, i, j] = -transforms[:, j, i]
    if point is not None:
        transforms[:, :3, 3] = point - transforms[:, :3, :3] @ point
    return transforms


def symmetry_policy(
    enabled: bool,
    symmetry_axes: Sequence[str],
    symmetry_transforms: ArrayLike,
    continuous_axis: ArrayLike | None,
    axis_point_m: ArrayLike | None,
) -> SymmetryPolicy | None:
    """Convert one axis shorthand or explicit rigid symmetries to native inputs."""
    if not isinstance(enabled, bool):
        raise TypeError("enabled must be bool")
    if isinstance(symmetry_axes, (str, bytes)) or not isinstance(symmetry_axes, Sequence):
        raise TypeError("symmetry_axes must be a sequence of strings")
    transforms = _array(symmetry_transforms, "symmetry_transforms")
    if transforms.shape == (0,):
        transforms = transforms.reshape(0, 4, 4)
    if transforms.ndim != 3 or transforms.shape[1:] != (4, 4) or len(transforms) > 256:
        raise ValueError("symmetry_transforms must have shape (N, 4, 4) with N <= 256")
    point = None if axis_point_m is None else _array(axis_point_m, "axis_point_m")
    if point is not None and point.shape != (3,):
        raise ValueError("axis_point_m must be a 3-vector in meters")
    if symmetry_axes:
        if len(symmetry_axes) != 1 or len(transforms) or continuous_axis is not None:
            raise ValueError("Use one symmetry_axes shorthand or explicit symmetry metadata")
        spec = symmetry_axes[0]
        match = isinstance(spec, str) and re.fullmatch(r"([xyz])_(full|[1-9][0-9]{0,2})", spec)
        if not match:
            raise ValueError("Expected an axis such as 'z_180', 'y_90' or 'x_full'")
        axis = "xyz".index(match[1])
        if match[2] == "full":
            continuous_axis = np.eye(3)[axis]
        else:
            transforms = _cyclic(axis, int(match[2]), point)
            point = None
    if point is not None and continuous_axis is None:
        raise ValueError("axis_point_m requires an axis")
    if not enabled:
        if len(transforms) or continuous_axis is not None:
            raise ValueError("Set enabled=True when supplying symmetries")
        return None
    if not len(transforms) and continuous_axis is None:
        raise ValueError("Enabling symmetry stabilization requires symmetry metadata")
    axis = None if continuous_axis is None else _array(continuous_axis, "continuous_axis")
    if axis is not None and (axis.shape != (3,) or not axis.any()):
        raise ValueError("continuous_axis must be a nonzero 3-vector")
    if len(transforms):
        rotations = transforms[:, :3, :3].astype(float)
        if not (
            np.isfinite(transforms).all()
            and np.allclose(transforms[:, 3], [0, 0, 0, 1], atol=1e-6, rtol=0)
            and np.allclose(rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-4, rtol=0)
            and np.allclose(np.linalg.det(rotations), 1, atol=1e-4, rtol=0)
        ):
            raise ValueError("Expected proper rigid symmetry transforms in meters")
    return SymmetryPolicy(transforms, axis, point)
