/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "foundation_pose_nvidia/exception.hpp"
#include "foundation_pose_nvidia/foundation_pose.hpp"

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
  const std::array<float, 4> final_scores{0.95f, 0.8f, 0.7f, 0.2f};
  std::array<float, 3> singleton_turn{};
  bool fail_rescore = false;
  const std::array<float, 12> shift{0.1f, 0, 0, 0.1f, 0, 0, 0.1f, 0, 0, 0.1f, 0, 0};

  void enqueueRefine(const float*, const float*, float* translation, float* rotation,
                     int batch, cudaStream_t stream) override {
    calls.push_back(batch);
    const auto bytes = batch * 3 * sizeof(float);
    fp::checkCuda(cudaMemcpyAsync(translation, shift.data(), bytes, cudaMemcpyHostToDevice,
                                  stream), "copy test translation");
    if (batch == 1) {
      fp::checkCuda(cudaMemcpyAsync(rotation, singleton_turn.data(), bytes,
                                    cudaMemcpyHostToDevice, stream), "copy test rotation");
    } else {
      fp::checkCuda(cudaMemsetAsync(rotation, 0, bytes, stream), "clear test rotation");
    }
  }

  void enqueueScore(const float*, const float*, float* out, int batch,
                    cudaStream_t stream) override {
    calls.push_back(-batch);
    const bool rescore = std::count(calls.begin(), calls.end(), -batch) == 2;
    if (rescore && fail_rescore) throw fp::FoundationPoseError("test rescore failed");
    const auto& logits = rescore ? final_scores : scores;
    fp::checkCuda(cudaMemcpyAsync(out, logits.data(), batch * sizeof(float),
                                  cudaMemcpyHostToDevice, stream), "copy test scores");
  }
};

struct Renderer final : fp::IRenderer {
  explicit Renderer(const fp::Config& config)
      : pixels(config.input_width * config.input_height) {}

  void render(const fp::DeviceMesh&, const float*, const float*, int batch,
              fp::CameraIntrinsics, int, int, float3* rgb, float3* xyz,
              cudaStream_t stream) override {
    const auto bytes = batch * pixels * sizeof(float3);
    fp::checkCuda(cudaMemsetAsync(rgb, 0, bytes, stream), "clear test RGB");
    fp::checkCuda(cudaMemsetAsync(xyz, 0, bytes, stream), "clear test XYZ");
  }

  int pixels;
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
  fp::FoundationPose estimator(model, {}, std::move(runner), std::move(renderer), config);
  const fp::CameraIntrinsics camera{192, 192, 31.5f, 31.5f};
  const std::vector<std::uint8_t> rgb(size * size * 3, 127);
  const std::vector<std::uint8_t> mask(size * size, 255);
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
  const std::vector<int> retry{4, 4, 4, -4, 1, 1, 4, 4, -4};
  bool used = true;
  auto guarded = [&](float threshold) {
    net.calls.clear();
    return estimator.registerFrameWithFallback(rgb.data(), depth.data(), mask.data(), size,
                                                size, camera, threshold, 5, 4, &used);
  };
  for (float invalid : {-1.f, 0.f, 180.f, 181.f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
    expectError([&] { guarded(invalid); }, "invalid fallback threshold accepted");
    expect(net.calls.empty(), "invalid threshold ran inference");
  }
  estimator.setEarlySelection(3);
  const auto seed = guarded(90);
  expect(!used && net.calls == early, "first registration should have no fallback");
  estimator.setEarlySelection(0);
  used = true;
  expectPose(guarded(90), seed);
  expect(!used && net.calls == full, "disabled selection should use stock registration");
  const auto baseline = run(5, full);
  expect(baseline.score == 0.9f, "default registration changed the neural winner");
  estimator.setEarlySelection(3);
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

  estimator.setEarlySelection(1);
  expectError([&] { estimator.setEarlySelection(-1); }, "accepted a negative selection round");
  expectPose(run(5, {4, -4, 1, 1, 1, 1}), baseline);  // Invalid settings leave round one active.
  estimator.setEarlySelection(4);
  expectPose(run(5, {4, 4, 4, 4, -4, 1}), baseline);

  net.scores[2] = 0.7f;
  estimator.setEarlySelection(0);
  const auto alternate = run(5, full);
  net.scores[2] = 0.8f;
  estimator.setEarlySelection(3);
  expectPose(run(5, early), alternate);  // First maximum wins a tie.
  net.scores[0] = 1.0f;
  const auto first = run(5, early);
  expectPose(first, single);
  expect(first.score == 1.0f, "winner in slot zero was overwritten");

  fp::FoundationPose moved(std::move(estimator));
  estimator = std::move(moved);
  expectPose(run(5, early), first);

  // Candidate two is 120 degrees from zero. Full scoring picks the original
  // slot zero, which must still contain the candidate from the scoring round.
  net.scores = {0.1f, 0.8f, 0.9f, 0.2f};
  const auto retried = guarded(90);
  expect(used && net.calls == retry && retried.score == net.final_scores[0],
         "fallback did not finish and rescore the original batch");
  expectPose(retried, first);
  expectPose(run(5, early), baseline);  // Ordinary registration never retries.
  expectPose(guarded(0.001f), baseline);
  expect(!used && net.calls == early, "unchanged orientation triggered fallback");

  // Each singleton step turns about 15 degrees. Only the finished pose
  // crosses 20 degrees, even though the ranking-round winner is unchanged.
  net.singleton_turn[2] = 1.f;
  expectPose(guarded(20), first);
  expect(used && net.calls == retry, "fallback ignored the final singleton pose");
  expectPose(estimator.trackFrame(rgb.data(), depth.data(), size, size, camera, 0), first);
  const auto tracked = estimator.trackFrame(rgb.data(), depth.data(), size, size, camera, 1);
  net.singleton_turn[2] = 0.f;
  net.scores[0] = 1.f;
  net.fail_rescore = true;
  expectError([&] { guarded(10); }, "fallback did not use the latest tracked pose");
  expect(net.calls == retry, "failure did not occur during the second scoring pass");
  expectPose(estimator.trackFrame(rgb.data(), depth.data(), size, size, camera, 0), tracked);

  config.capture_cuda_graph = true;
  fp::FoundationPose graph(model, {}, std::make_unique<Runner>(),
                           std::make_unique<Renderer>(config), config);
  expectError([&] { graph.setEarlySelection(3); },
              "early selection accepted CUDA graph capture");
  graph.setEarlySelection(0);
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
