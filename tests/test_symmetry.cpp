/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "foundation_pose_nvidia/exception.hpp"
#include "math_utils.hpp"
#include "symmetry.hpp"

namespace {
using namespace foundation_pose_nvidia;
using namespace foundation_pose_nvidia::detail;

void expectPose(const Mat4f& actual, const Mat4f& expected) {
  for (std::size_t i = 0; i < actual.values.size(); ++i) {
    if (!(std::abs(actual.values[i] - expected.values[i]) < 1e-5f)) {
      throw std::runtime_error("Unexpected pose or non-finite value");
    }
  }
}

Mat4f spin(Vec3f axis, float angle, Vec3f point = {}) {
  const auto r = so3Exp(normalize(axis) * angle);
  return makeTransform(r, point - multiply(r, point));
}

void testCarryAndReset() {
  const Vec3f z{0, 0, 1};
  const Vec3f center{0.01f, -0.02f, 0};
  const Mat4f first = makeTransform(rotationZ(0.2f), {0, 0.1f, 1});
  const std::array turns{spin(z, kPi / 2, center), spin(z, kPi, center),
                         spin(z, -kPi / 2, center)};
  SymmetryStabilizer filter(turns, {}, {});
  expectPose(filter.report(first, true), first);
  const auto other = multiply(first, turns[0]);
  expectPose(filter.report(other, true), first);
  // A real 90-degree turn during tracking must survive the chosen convention.
  expectPose(filter.report(multiply(other, turns[0]), false), other);
  // Re-register against the *latest* output, not the first observation.
  expectPose(filter.report(first, true), other);
  for (int i = 0; i < 500; ++i) expectPose(filter.report(first, false), other);
  filter.reset();
  expectPose(filter.report(first, true), first);
  expectPose(filter.report(other, true), first);
  auto invalid = first;
  invalid(2, 3) = 0;
  expectPose(filter.report(invalid, false), invalid);
  expectPose(filter.report(other, true), other);
  SymmetryStabilizer disabled;
  expectPose(disabled.report(first, true), first);
  expectPose(disabled.report(other, true), other);
}

void testContinuousAndCombined() {
  const Vec3f axis{1, -2, 3};
  const Vec3f point{0.03f, 0.01f, -0.02f};
  const auto first = makeTransform(so3Exp({0.1f, -0.2f, 1.0f}), {0.1f, 0.2f, 1.5f});
  SymmetryStabilizer continuous({}, axis, point);
  expectPose(continuous.report(first, true), first);
  for (float a : {0.0f, -1.4f, 0.123f, kPi, -0.4f}) {
    expectPose(continuous.report(multiply(first, spin(axis, a, point)), true), first);
  }
  // A spinning cylinder with interchangeable ends has both a flip and free spin.
  const Vec3f z{0, 0, 3};
  const std::array flip{spin({1, 0, 0}, kPi, point)};
  SymmetryStabilizer combined(flip, z, point);
  const auto s = multiply(spin(z, 0.7f, point), flip[0]);
  expectPose(combined.report(first, true), first);
  expectPose(combined.report(multiply(first, inverseRigid(s)), true), first);
  // When the axis is reversed, all spin angles tie and identity wins.
  SymmetryStabilizer axial({}, z, point);
  expectPose(axial.report(first, true), first);
  const auto reversed = multiply(first, flip[0]);
  expectPose(axial.report(reversed, true), reversed);
}

void testInvalidInputs() {
  auto rejects = [](auto construct) {
    try {
      construct();
    } catch (const FoundationPoseError&) {
      return;
    }
    throw std::runtime_error("Invalid symmetry was accepted");
  };
  const auto nan = std::numeric_limits<float>::quiet_NaN();
  rejects([] { SymmetryStabilizer({}, Vec3f{}, {}); });
  rejects([] { SymmetryStabilizer({}, {}, Vec3f{}); });
  rejects([&] { SymmetryStabilizer({}, Vec3f{nan, 0, 0}, {}); });
  rejects([&] { SymmetryStabilizer({}, Vec3f{1, 0, 0}, Vec3f{0, 0, nan}); });
  std::array transforms{Mat4f::identity()};
  auto construct = [&] { SymmetryStabilizer(transforms, {}, {}); };
  transforms[0](0, 0) = -1;
  rejects(construct);
  transforms[0](0, 0) = 1.5f;
  rejects(construct);
  transforms[0](0, 0) = 1;
  transforms[0](3, 1) = 0.1f;
  rejects(construct);
  transforms[0](3, 1) = 0;
  transforms[0](1, 3) = nan;
  rejects(construct);
}
}  // namespace

int main() {
  try {
    testCarryAndReset();
    testContinuousAndCombined();
    testInvalidInputs();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
