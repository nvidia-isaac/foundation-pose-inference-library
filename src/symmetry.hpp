/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <optional>
#include <span>
#include <vector>

#include "foundation_pose_nvidia/types.hpp"

namespace foundation_pose_nvidia::detail {

// Object-local transforms in the original mesh frame, after conversion to metres.
class SymmetryStabilizer {
 public:
  static constexpr std::size_t kMaxDiscrete = 256;

  SymmetryStabilizer() = default;
  SymmetryStabilizer(std::span<const Mat4f> discrete,
                     std::optional<Vec3f> axis,
                     std::optional<Vec3f> point);

  void reset();
  Mat4f report(const Mat4f& raw, bool registration);

 private:
  Mat4f nearest(const Mat3f& target) const;

  std::vector<Mat4f> discrete_;
  std::optional<Vec3f> axis_;
  Vec3f point_{};
  std::optional<Mat4f> previous_;
  Mat4f selected_ = Mat4f::identity();
};

}  // namespace foundation_pose_nvidia::detail
