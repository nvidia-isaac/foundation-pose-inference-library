/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "foundation_pose_nvidia/exception.hpp"
#include "foundation_pose_nvidia/foundation_pose.hpp"
#include "math_utils.hpp"

namespace {
namespace fp = foundation_pose_nvidia;

void expect(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void expectError(auto operation, const char* message) {
  try {
    operation();
  } catch (const fp::FoundationPoseError&) {
    return;
  }
  throw std::runtime_error(message);
}

void expectPose(const fp::PoseEstimate& actual, const fp::PoseEstimate& expected) {
  for (std::size_t i = 0; i < actual.pose.values.size(); ++i) {
    expect(std::abs(actual.pose.values[i] - expected.pose.values[i]) < 1e-5f,
           "unexpected pose in original mesh coordinates");
  }
}

struct Runner final : fp::IInferenceRunner {
  std::vector<int> calls;  // Positive batch sizes for refinement, negative for scoring.
  std::array<float, 4> scores{0.1f, 0.8f, 0.9f, 0.2f};
  const std::array<float, 12> shift{0.1f, 0, 0, 0.1f, 0, 0, 0.1f, 0, 0, 0.1f, 0, 0};

  void enqueueRefine(const float*, const float*, float* translation, float* rotation,
                     int batch, cudaStream_t stream) override {
    calls.push_back(batch);
    const auto bytes = batch * 3 * sizeof(float);
    fp::checkCuda(cudaMemcpyAsync(translation, shift.data(), bytes, cudaMemcpyHostToDevice,
                                  stream), "copy test translation");
    fp::checkCuda(cudaMemsetAsync(rotation, 0, bytes, stream), "clear test rotation");
  }

  void enqueueScore(const float*, const float*, float* out, int batch,
                    cudaStream_t stream) override {
    calls.push_back(-batch);
    fp::checkCuda(cudaMemcpyAsync(out, scores.data(), batch * sizeof(float),
                                  cudaMemcpyHostToDevice, stream), "copy test scores");
  }
};

struct Renderer final : fp::IRenderer {
  explicit Renderer(const fp::Config& config)
      : pixels(config.input_width * config.input_height),
        xyz(config.n_hypotheses * pixels, float3{0, 0, 1.3f}) {
    // Only the runner-up's surface matches the observed plane at one metre.
    std::fill_n(xyz.begin() + pixels, pixels, float3{0, 0, 1});
  }

  void render(const fp::DeviceMesh&, const float*, const float*, int batch,
              fp::CameraIntrinsics, int, int, float3* rgb, float3* out,
              cudaStream_t stream) override {
    const auto bytes = batch * pixels * sizeof(float3);
    fp::checkCuda(cudaMemsetAsync(rgb, 0, bytes, stream), "clear test RGB");
    fp::checkCuda(cudaMemcpyAsync(out, xyz.data(), bytes, cudaMemcpyHostToDevice, stream),
                  "copy test XYZ");
  }

  int pixels;
  std::vector<float3> xyz;
};

void testRegistration() {
  constexpr int size = 64;
  fp::Config config;
  config.n_hypotheses = 4;
  config.max_image_width = config.max_image_height = size;
  fp::Mesh mesh;  // Nonzero center catches applying the mesh offset twice during tracking.
  mesh.vertices = {{0, 0, 0}, {0.1f, 0, 0}, {0, 0.08f, 0}, {0, 0, 0.07f}};
  mesh.faces = {{0, 2, 1}, {0, 1, 3}, {1, 2, 3}, {2, 0, 3}};
  const auto model = fp::preprocessMesh(mesh, config);
  auto runner = std::make_unique<Runner>();
  auto renderer = std::make_unique<Renderer>(config);
  auto& net = *runner;
  auto& surface = renderer->xyz;
  fp::FoundationPose estimator(model, {}, std::move(runner), std::move(renderer), config);
  const fp::CameraIntrinsics camera{192, 192, 31.5f, 31.5f};
  const std::vector<std::uint8_t> rgb(size * size * 3, 127);
  std::vector<std::uint8_t> mask(size * size);
  auto centerMask = [&](int radius) {
    std::fill(mask.begin(), mask.end(), 0);
    const int start = size / 2 - radius;
    for (int y = start; y < start + 2 * radius; ++y) {
      std::fill_n(mask.begin() + y * size + start, 2 * radius, 255);
    }
  };
  centerMask(16);  // Approximate footprint of the rendered plane.
  const std::vector<float> depth(size * size, 1.0f);
  auto run = [&](int iterations, const std::vector<int>& expected) {
    net.calls.clear();
    const auto result = estimator.registerFrame(rgb.data(), depth.data(), mask.data(), size,
                                                size, camera, iterations);
    expect(net.calls == expected, "unexpected sequence of refinement and scoring calls");
    const auto tracked = estimator.trackFrame(rgb.data(), depth.data(), size, size, camera, 0);
    expectPose(tracked, result);
    return result;
  };

  const std::vector<int> full{4, 4, 4, 4, 4, -4}, early{4, 4, 4, -4, 1, 1};
  const auto baseline = run(5, full);
  expect(baseline.score == 0.9f, "default registration changed the neural winner");
  estimator.setRegistrationPolicy(true, false);
  net.calls.clear();
  const auto single = estimator.registerFrame(rgb.data(), depth.data(), mask.data(), size,
                                               size, camera, 5, 1);
  expect(net.calls == std::vector<int>({1, 1, 1, 1, 1, -1}) && single.score == net.scores[0],
         "a single hypothesis should finish all rounds before scoring");
  run(0, {-4});
  run(2, {4, 4, -4});
  const auto three = run(3, {4, 4, 4, -4});
  const auto selected = run(5, early);
  expectPose(selected, baseline);
  expect(selected.score == baseline.score, "singleton refinement lost the selection score");
  expect(std::abs(selected.pose(0, 3) - three.pose(0, 3) - 0.1f * model.diameter) < 1e-5f,
         "singleton updates were not applied to the selected pose");

  net.scores[2] = 0.7f;
  estimator.setRegistrationPolicy(false, false);
  const auto alternate = run(5, full);
  net.scores[2] = 0.8f;
  estimator.setRegistrationPolicy(true, false);
  expectPose(run(5, early), alternate);  // First maximum wins a tie.
  net.scores[2] = 0.9f;
  estimator.setRegistrationPolicy(false, true);
  expectPose(run(5, full), alternate);
  estimator.setRegistrationPolicy(true, true);
  const auto guarded = run(5, early);
  expectPose(guarded, alternate);
  expect(guarded.score == alternate.score, "guard returned the wrong candidate's score");
  centerMask(2);
  expectPose(run(5, early), baseline);  // Too few measured target pixels.
  centerMask(16);
  // The neural winner explains half the target. Keep it even though the
  // runner-up explains more: the winner is above the replacement gate.
  const int pixels = config.input_width * config.input_height;
  std::fill_n(surface.begin() + 2 * pixels, pixels / 2, float3{0, 0, 1});
  expectPose(run(5, early), baseline);
  std::fill(surface.begin(), surface.end(), float3{});
  expectPose(run(5, early), baseline);  // No rendered support for any pose.

  // Change the raw winner with both registration policies enabled. The
  // reported pose stays on the original branch through a zero-step track.
  const std::array symmetries{
      fp::detail::multiply(fp::detail::inverseRigid(alternate.pose), baseline.pose)};
  estimator.setSymmetryPolicy(symmetries);
  expectPose(run(5, early), baseline);
  net.scores[2] = 0.7f;
  const auto aligned = run(5, early);
  expectPose(aligned, baseline);
  expect(aligned.score == alternate.score, "alignment changed the score");
  expectPose({estimator.rawPose()}, alternate);
  expectError([&] { estimator.setSymmetryPolicy({}, fp::Vec3f{}); }, "accepted zero axis");
  expectPose(estimator.trackFrame(rgb.data(), depth.data(), size, size, camera, 0), baseline);
  estimator.setSymmetryPolicy();
  expectPose(estimator.trackFrame(rgb.data(), depth.data(), size, size, camera, 0), alternate);
  estimator.resetTracking();
  expectError([&] { estimator.rawPose(); }, "reset left a stale raw pose");
  expectError([&] { estimator.trackFrame(rgb.data(), depth.data(), size, size, camera, 0); },
              "tracking succeeded without a new registration");
  expectPose(run(5, early), alternate);

  config.capture_cuda_graph = true;
  fp::FoundationPose graph(model, {}, std::make_unique<Runner>(),
                           std::make_unique<Renderer>(config), config);
  expectError([&] { graph.setRegistrationPolicy(true, false); },
              "early selection accepted CUDA graph capture");
}
}  // namespace

int main() {
  try {
    testRegistration();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}
