/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <filesystem>
#include <memory>
#include <optional>
#include <span>

#include "foundation_pose_nvidia/config.hpp"
#include "foundation_pose_nvidia/cuda_pipeline.hpp"
#include "foundation_pose_nvidia/device_buffer.hpp"
#include "foundation_pose_nvidia/inference_runner.hpp"
#include "foundation_pose_nvidia/mesh.hpp"
#include "foundation_pose_nvidia/renderer.hpp"
#include "foundation_pose_nvidia/tensorrt_runner.hpp"
#include "foundation_pose_nvidia/types.hpp"

namespace foundation_pose_nvidia {

class FoundationPose {
 public:
  FoundationPose(PreprocessedMesh mesh, RuntimeOptions runtime_options, Config config = {});
  FoundationPose(PreprocessedMesh mesh,
                 RuntimeOptions runtime_options,
                 std::unique_ptr<IInferenceRunner> inference_runner,
                 std::unique_ptr<IRenderer> renderer,
                 Config config = {});
  ~FoundationPose();

  FoundationPose(const FoundationPose&) = delete;
  FoundationPose& operator=(const FoundationPose&) = delete;
  FoundationPose(FoundationPose&&) noexcept;
  FoundationPose& operator=(FoundationPose&&) noexcept;

  static FoundationPose createFromCadFile(const std::filesystem::path& cad_path,
                                          RuntimeOptions runtime_options,
                                          Config config = {});
  static FoundationPose createFromReferenceImages(
      std::span<const ModelFreeReferenceView> references,
      RuntimeOptions runtime_options,
      Config config = {});

  void prepareForBatch(int batch_size);

  /// Score all candidates after selection_round refinements, then refine only the winner.
  /// Zero (default) disables early selection. Positive rounds require CUDA graphs off.
  /// A single candidate or a round at or beyond n_refine keeps the usual schedule.
  void setEarlySelection(int selection_round);

  /// With early selection, score ranks the candidate before the remaining refinements.
  /// The final pose seeds tracking. Revalidate any score thresholds when changing rounds.
  PoseEstimate registerFrame(const std::uint8_t* rgb_u8,
                             const float* depth_m,
                             const std::uint8_t* mask_u8,
                             int width,
                             int height,
                             CameraIntrinsics intrinsics,
                             int n_refine = -1,
                             int n_hypotheses = -1);

  /// For a refresh of the same instance only. With a prior pose and active early
  /// selection, finish and rescore the full pool if the refined winner differs
  /// from the last register/track rotation by more than fallback_rotation_deg.
  /// The threshold must be finite and strictly between 0 and 180 degrees.
  /// On success, fallback_used reports whether the final score came from a retry.
  PoseEstimate registerFrameWithFallback(const std::uint8_t* rgb_u8,
                                         const float* depth_m,
                                         const std::uint8_t* mask_u8,
                                         int width,
                                         int height,
                                         CameraIntrinsics intrinsics,
                                         float fallback_rotation_deg,
                                         int n_refine = -1,
                                         int n_hypotheses = -1,
                                         bool* fallback_used = nullptr);

  PoseEstimate trackFrame(const std::uint8_t* rgb_u8,
                          const float* depth_m,
                          int width,
                          int height,
                          CameraIntrinsics intrinsics,
                          int n_refine = -1);

  const PreprocessedMesh& mesh() const { return mesh_; }
  const Config& config() const { return config_; }

 private:
  PoseEstimate registerFrameImpl(const std::uint8_t* rgb_u8,
                                 const float* depth_m,
                                 const std::uint8_t* mask_u8,
                                 int width,
                                 int height,
                                 CameraIntrinsics intrinsics,
                                 int n_refine,
                                 int n_hypotheses,
                                 std::optional<float> fallback_rotation_deg,
                                 bool* fallback_used);

  void validateFrame(const std::uint8_t* rgb_u8,
                     const float* depth_m,
                     const std::uint8_t* mask_u8,
                     int width,
                     int height,
                     bool require_mask) const;

  void prepareNetworkInputs(const float* poses,
                            int batch_size,
                            int image_width,
                            int image_height,
                            CameraIntrinsics intrinsics,
                            float invalid_depth_threshold);

  void runRefinementLoop(float* poses,
                         int refine_iters,
                         int batch_size,
                         int image_width,
                         int image_height,
                         CameraIntrinsics intrinsics);
  void captureRefinementGraph(float* poses,
                              int batch_size,
                              int image_width,
                              int image_height,
                              CameraIntrinsics intrinsics);
  void destroyRefinementGraph() noexcept;
  DevicePoseResult readBestResult();

  PreprocessedMesh mesh_;
  RuntimeOptions runtime_options_;
  Config config_;
  int max_hypotheses_ = 0;
  int active_hypotheses_ = 0;
  bool has_previous_pose_ = false;
  int selection_round_ = 0;

  std::unique_ptr<CudaStream> stream_;
  std::unique_ptr<GpuWorkspace> workspace_;
  DeviceMesh device_mesh_;
  std::unique_ptr<IInferenceRunner> inference_;
  std::unique_ptr<IRenderer> renderer_;

  cudaGraph_t refine_graph_ = nullptr;
  cudaGraphExec_t refine_graph_exec_ = nullptr;
  int graph_batch_size_ = 0;
  int graph_image_width_ = 0;
  int graph_image_height_ = 0;
  CameraIntrinsics graph_intrinsics_{};
};

}  // namespace foundation_pose_nvidia
