/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "symmetry.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include "foundation_pose_nvidia/exception.hpp"
#include "math_utils.hpp"

namespace foundation_pose_nvidia::detail {
namespace {

bool rigid(const Mat4f& t, float tolerance) {
  for (float v : t.values) {
    if (!std::isfinite(v)) return false;
  }
  for (int i = 0; i < 4; ++i) {
    if (std::abs(t(3, i) - (i == 3 ? 1.0f : 0.0f)) > 1e-6f) return false;
  }
  const Vec3f x{t(0, 0), t(1, 0), t(2, 0)};
  const Vec3f y{t(0, 1), t(1, 1), t(2, 1)};
  const Vec3f z{t(0, 2), t(1, 2), t(2, 2)};
  return std::abs(dot(x, x) - 1) <= tolerance && std::abs(dot(y, y) - 1) <= tolerance &&
         std::abs(dot(z, z) - 1) <= tolerance && std::abs(dot(x, y)) <= tolerance &&
         std::abs(dot(x, z)) <= tolerance && std::abs(dot(y, z)) <= tolerance &&
         std::abs(dot(cross(x, y), z) - 1) <= tolerance;
}

// The inner product with a rotation about a is constant + x cos(t) + y sin(t).
// Its maximum gives the nearest spin without enumerating angular samples.
Mat4f nearestSpin(const Mat3f& target, Vec3f a, Vec3f point) {
  const float x = target(0, 0) + target(1, 1) + target(2, 2) - dot(a, multiply(target, a));
  const float y = a.x * (target(2, 1) - target(1, 2)) +
                  a.y * (target(0, 2) - target(2, 0)) +
                  a.z * (target(1, 0) - target(0, 1));
  if (x * x + y * y <= 1e-12f) return Mat4f::identity();
  const Mat3f r = so3Exp(a * std::atan2(y, x));
  return makeTransform(r, point - multiply(r, point));
}

}  // namespace

SymmetryStabilizer::SymmetryStabilizer(std::span<const Mat4f> discrete,
                                       std::optional<Vec3f> axis,
                                       std::optional<Vec3f> point) {
  if (discrete.size() > kMaxDiscrete) {
    throw FoundationPoseError("Too many discrete symmetry transforms");
  }
  if (point && !axis) {
    throw FoundationPoseError("A symmetry axis point requires a continuous axis");
  }
  if (axis) {
    const auto [x, y, z] = *axis;
    const double length = std::hypot(double(x), double(y), double(z));
    if (!std::isfinite(length) || length == 0) {
      throw FoundationPoseError("Continuous symmetry axis must be finite and nonzero");
    }
    axis_ = Vec3f{float(x / length), float(y / length), float(z / length)};
    point_ = point.value_or(Vec3f{});
    if (!std::isfinite(point_.x) || !std::isfinite(point_.y) || !std::isfinite(point_.z)) {
      throw FoundationPoseError("Symmetry axis point must be finite and in metres");
    }
  }
  if (!axis && discrete.empty()) return;
  discrete_.reserve(discrete.size() + 1);
  discrete_.push_back(Mat4f::identity());
  for (const auto& transform : discrete) {
    if (!rigid(transform, 1e-4f)) {
      throw FoundationPoseError("Expected a finite, proper rigid symmetry transform");
    }
    discrete_.push_back(transform);
  }
}

void SymmetryStabilizer::reset() {
  previous_.reset();
  selected_ = Mat4f::identity();
}

Mat4f SymmetryStabilizer::nearest(const Mat3f& target) const {
  double best = -std::numeric_limits<double>::infinity();
  Mat4f selected = Mat4f::identity();
  for (const auto& d : discrete_) {
    Mat4f candidate = d;
    if (axis_) {
      // BOP composes continuous and discrete symmetries as C * D.
      const auto spin_target = multiply(target, transpose(rotationPart(d)));
      candidate = multiply(nearestSpin(spin_target, *axis_, point_), d);
    }
    // Maximize trace(target^T * candidate). Identity is first on exact ties.
    double score = 0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) score += double(target(i, j)) * candidate(i, j);
    }
    if (score > best) {
      selected = candidate;
      best = score;
    }
  }
  return selected;
}

Mat4f SymmetryStabilizer::report(const Mat4f& raw, bool registration) {
  if (discrete_.empty()) return raw;
  if (!rigid(raw, 0.01f) || raw(2, 3) <= 0) {
    reset();
    return raw;
  }
  if (registration && previous_) {
    selected_ = nearest(multiply(transpose(rotationPart(raw)), rotationPart(*previous_)));
  }
  // Always apply the fixed transform to the current raw pose. This preserves
  // real motion between registrations and never feeds a correction into FP.
  const auto reported = multiply(raw, selected_);
  if (!rigid(reported, 0.01f) || reported(2, 3) <= 0) {
    reset();
    return raw;
  }
  previous_ = reported;
  return reported;
}

}  // namespace foundation_pose_nvidia::detail
