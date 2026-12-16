#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""End-to-end test for CUDA device-buffer frame input.

fp_image_view_t buffers (rgb/depth/mask) may be host OR device pointers; the
library resolves the location via unified virtual addressing. This test loads a
BOP YCB-V frame, stages it into GPU memory with raw libcudart (no torch/cupy
dependency), and checks that register and track produce bit-identical results
from device input and host input. The register path is deterministic, so any
difference is a real ingest bug.

Run inside the benchmark container (see tests/README.md):
  docker compose run --rm test tests/test_device_input.py
"""

from __future__ import annotations

import argparse
import ctypes as C
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import run_benchmark as rb  # noqa: E402

CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2
CUDA_STREAM_NON_BLOCKING = 1
CUDA_STREAM_CAPTURE_MODE_RELAXED = 2
FP_ASYNC_FAILED = 1
FP_ASYNC_FAILED_WORK_PENDING = 2
HOST_FN = C.CFUNCTYPE(None, C.c_void_p)
STREAM_GATE_TIMEOUT_SEC = 60.0
# Work queued behind a held stream counts against CUDA's launch queue, which blocks
# kernel launches when full; one refine iteration keeps the gated submission within it.
GATED_REFINE_ITERS = int(os.environ.get("FP_GATED_REFINE_ITERS", "1"))


FAULT_SHIM_SOURCE = r"""
#define _GNU_SOURCE
#include <dlfcn.h>

typedef int (*wait_fn)(void*, void*, unsigned int);
typedef int (*sync_fn)(void*);

static void* fail_wait_stream = 0;
static int fail_wait_armed = 0;
static int fail_sync_armed = 0;

/* libcudart is usually loaded RTLD_LOCAL, where RTLD_NEXT cannot see it. */
static void* real_symbol(const char* name) {
  static const char* const libraries[] = {"libcudart.so.13", "libcudart.so.12", "libcudart.so"};
  void* symbol = dlsym(RTLD_NEXT, name);
  for (unsigned i = 0; !symbol && i < sizeof(libraries) / sizeof(libraries[0]); ++i) {
    void* library = dlopen(libraries[i], RTLD_LAZY | RTLD_NOLOAD);
    if (library) symbol = dlsym(library, name);
  }
  return symbol;
}

void fp_fault_arm_wait(void* wait_stream) {
  fail_wait_stream = wait_stream;
  fail_wait_armed = 1;
}

void fp_fault_arm_sync(void) {
  fail_sync_armed = 1;
}

void fp_fault_disarm(void) {
  fail_wait_armed = 0;
  fail_sync_armed = 0;
}

int cudaStreamWaitEvent(void* stream, void* event, unsigned int flags) {
  static wait_fn real = 0;
  if (!real) real = (wait_fn)real_symbol("cudaStreamWaitEvent");
  if (fail_wait_armed && stream == fail_wait_stream) return 801; /* cudaErrorNotSupported */
  return real(stream, event, flags);
}

int cudaStreamSynchronize(void* stream) {
  static sync_fn real = 0;
  if (!real) real = (sync_fn)real_symbol("cudaStreamSynchronize");
  if (fail_sync_armed) return 801;
  return real(stream);
}
"""
FAULT_SHIM_ENV = "FP_TEST_FAULT_SHIM"


def reexec_with_fault_shim() -> None:
    """Re-run this script with a CUDA runtime fault-injection shim preloaded."""
    if os.environ.get(FAULT_SHIM_ENV):
        return
    build_dir = Path(tempfile.mkdtemp(prefix="fp_fault_shim_"))
    source = build_dir / "fault_shim.c"
    shim = build_dir / "libfp_fault_shim.so"
    source.write_text(FAULT_SHIM_SOURCE)
    subprocess.run(["cc", "-shared", "-fPIC", "-O2", "-o", str(shim), str(source), "-ldl"],
                   check=True)
    env = dict(os.environ)
    env[FAULT_SHIM_ENV] = str(shim)
    env["LD_PRELOAD"] = ":".join(filter(None, [str(shim), env.get("LD_PRELOAD")]))
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


class StreamGate:
    """Host callback that holds a CUDA stream until released.

    The timeout bounds the wait so a submission that blocks on the gated stream
    fails the test instead of deadlocking it.
    """

    def __init__(self) -> None:
        self.opened = threading.Event()
        self.timed_out = False
        self.callback = HOST_FN(self._wait)

    def _wait(self, _user_data) -> None:
        self.timed_out = not self.opened.wait(STREAM_GATE_TIMEOUT_SEC)

    def open(self) -> None:
        self.opened.set()


class Cuda:
    """Minimal libcudart shim for device memory and streams."""

    def __init__(self) -> None:
        last_error = None
        for name in ("libcudart.so", "libcudart.so.13", "libcudart.so.12"):
            try:
                self.rt = C.CDLL(name)
                break
            except OSError as exc:
                last_error = exc
        else:
            raise RuntimeError(f"could not load libcudart: {last_error}")
        self.rt.cudaMalloc.argtypes = [C.POINTER(C.c_void_p), C.c_size_t]
        self.rt.cudaMemcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
        self.rt.cudaMemcpyAsync.argtypes = [
            C.c_void_p, C.c_void_p, C.c_size_t, C.c_int, C.c_void_p
        ]
        self.rt.cudaFree.argtypes = [C.c_void_p]
        self.rt.cudaStreamCreate.argtypes = [C.POINTER(C.c_void_p)]
        self.rt.cudaStreamSynchronize.argtypes = [C.c_void_p]
        self.rt.cudaStreamDestroy.argtypes = [C.c_void_p]
        self.rt.cudaGetDeviceCount.argtypes = [C.POINTER(C.c_int)]
        self.rt.cudaSetDevice.argtypes = [C.c_int]
        self.rt.cudaLaunchHostFunc.argtypes = [C.c_void_p, HOST_FN, C.c_void_p]
        self.rt.cudaStreamCreateWithFlags.argtypes = [C.POINTER(C.c_void_p), C.c_uint]
        self.rt.cudaMemset.argtypes = [C.c_void_p, C.c_int, C.c_size_t]
        self.rt.cudaStreamBeginCapture.argtypes = [C.c_void_p, C.c_int]
        self.rt.cudaStreamEndCapture.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
        self.rt.cudaGraphDestroy.argtypes = [C.c_void_p]
        self.allocations: list[C.c_void_p] = []
        self.streams: list[C.c_void_p] = []

    def check(self, status: int, what: str) -> None:
        if status != 0:
            raise RuntimeError(f"{what} failed with CUDA error {status}")

    def to_device(self, array: np.ndarray) -> C.c_void_p:
        ptr = self.alloc(array.nbytes)
        self.check(
            self.rt.cudaMemcpy(ptr, array.ctypes.data_as(C.c_void_p), array.nbytes,
                               CUDA_MEMCPY_HOST_TO_DEVICE),
            "cudaMemcpy H2D")
        return ptr

    def alloc(self, size: int) -> C.c_void_p:
        ptr = C.c_void_p()
        self.check(self.rt.cudaMalloc(C.byref(ptr), size), "cudaMalloc")
        self.allocations.append(ptr)
        return ptr

    def copy_async(self, dst, src, size: int, kind: int, stream: C.c_void_p) -> None:
        self.check(
            self.rt.cudaMemcpyAsync(dst, src, size, kind, stream),
            "cudaMemcpyAsync")

    def device_count(self) -> int:
        count = C.c_int()
        self.check(self.rt.cudaGetDeviceCount(C.byref(count)), "cudaGetDeviceCount")
        return count.value

    def alloc_on(self, device: int, size: int) -> C.c_void_p:
        self.check(self.rt.cudaSetDevice(device), "cudaSetDevice")
        try:
            return self.alloc(size)
        finally:
            self.check(self.rt.cudaSetDevice(0), "cudaSetDevice")

    def create_stream(self) -> C.c_void_p:
        stream = C.c_void_p()
        self.check(self.rt.cudaStreamCreate(C.byref(stream)), "cudaStreamCreate")
        self.streams.append(stream)
        return stream

    def synchronize(self, stream: C.c_void_p) -> None:
        self.check(self.rt.cudaStreamSynchronize(stream), "cudaStreamSynchronize")

    def create_nonblocking_stream(self) -> C.c_void_p:
        stream = C.c_void_p()
        self.check(self.rt.cudaStreamCreateWithFlags(C.byref(stream), CUDA_STREAM_NON_BLOCKING),
                   "cudaStreamCreateWithFlags")
        self.streams.append(stream)
        return stream

    def clear(self, ptr: C.c_void_p, size: int) -> None:
        self.check(self.rt.cudaMemset(ptr, 0, size), "cudaMemset")

    def read_result(self, d_result: C.c_void_p, stream: C.c_void_p) -> rb.PoseResult:
        """Copy a device result on @p stream without waiting for other streams."""
        result = rb.PoseResult()
        self.copy_async(C.byref(result), d_result, C.sizeof(result),
                        CUDA_MEMCPY_DEVICE_TO_HOST, stream)
        self.synchronize(stream)
        return result

    def begin_capture(self, stream: C.c_void_p) -> None:
        self.check(self.rt.cudaStreamBeginCapture(stream, CUDA_STREAM_CAPTURE_MODE_RELAXED),
                   "cudaStreamBeginCapture")

    def end_capture(self, stream: C.c_void_p) -> None:
        graph = C.c_void_p()
        self.check(self.rt.cudaStreamEndCapture(stream, C.byref(graph)), "cudaStreamEndCapture")
        if graph:
            self.rt.cudaGraphDestroy(graph)

    def gate_stream(self, stream: C.c_void_p) -> "StreamGate":
        """Block @p stream until the returned gate opens (or its timeout expires)."""
        gate = StreamGate()
        self.check(self.rt.cudaLaunchHostFunc(stream, gate.callback, None),
                   "cudaLaunchHostFunc")
        return gate

    def free_all(self) -> None:
        for stream in self.streams:
            self.rt.cudaStreamDestroy(stream)
        self.streams.clear()
        for ptr in self.allocations:
            self.rt.cudaFree(ptr)
        self.allocations.clear()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--bop_path", default=os.environ.get("FP_BOP_PATH"),
                        required="FP_BOP_PATH" not in os.environ,
                        help="Path containing ycbv/.")
    parser.add_argument("--library", default=os.environ.get("FP_LIBRARY"),
                        help="Path to libfoundation_pose_nvidia.so (default: auto-discover).")
    parser.add_argument("--refine-model-path",
                        default=os.environ.get("FP_REFINE_MODEL_PATH"),
                        required="FP_REFINE_MODEL_PATH" not in os.environ,
                        help="Path to refiner_net.onnx.")
    parser.add_argument("--score-model-path",
                        default=os.environ.get("FP_SCORE_MODEL_PATH"),
                        required="FP_SCORE_MODEL_PATH" not in os.environ,
                        help="Path to score_net.onnx.")
    parser.add_argument("--engine-cache-dir",
                        default=os.environ.get(
                            "FP_ENGINE_CACHE_DIR",
                            str(Path(__file__).resolve().parents[1] / "engine_cache")),
                        help="Directory for TensorRT plan files.")
    parser.add_argument("--scene-id", type=int, default=48, help="YCB-V test scene.")
    parser.add_argument("--image-id", type=int, default=1, help="Register frame image ID.")
    parser.add_argument("--obj-id", type=int, default=1, help="Object ID in the frame.")
    parser.add_argument("--mesh-unit-scale", type=float, default=0.001,
                        help="YCB-V PLY meshes are in millimeters.")
    return parser.parse_args()


def make_view(width: int, height: int, rgb_ptr, depth_ptr, mask_ptr, k: np.ndarray) -> rb.ImageView:
    view = rb.ImageView()
    view.width, view.height = width, height
    view.rgb_u8 = C.cast(rgb_ptr, C.POINTER(C.c_uint8))
    view.depth_m = C.cast(depth_ptr, C.POINTER(C.c_float))
    view.mask_u8 = C.cast(mask_ptr, C.POINTER(C.c_uint8)) if mask_ptr else None
    view.k_row_major = k.ctypes.data_as(C.POINTER(C.c_float))
    return view


def expect_failure(rc: int, err, expected: str, what: str) -> None:
    message = err.value.decode()
    assert rc != 0, f"{what}: expected failure, got success"
    assert expected in message, f"{what}: expected {expected!r} in error, got {message!r}"
    print(f"error path ok: {what}")


def expect_no_seed(lib, handle, view, err, what: str) -> None:
    """A track after a failed register/track must not reuse an older pose."""
    result = rb.PoseResult()
    rc = lib.fp_track_frame(handle, C.byref(view), -1, C.byref(result), err, len(err))
    expect_failure(rc, err, "No previous pose", f"track after {what}")


def pose_of(result: rb.PoseResult) -> np.ndarray:
    return np.array(result.pose_row_major, dtype=np.float32).reshape(4, 4)


def main() -> int:
    args = parse_args()
    reexec_with_fault_shim()
    lib = rb.load_library(Path(args.library) if args.library else None)
    lib.fp_synchronize_device.argtypes = [C.c_char_p, C.c_size_t]
    lib.fp_synchronize_device.restype = C.c_int
    lib.fp_register_frame_async.argtypes = [
        C.c_void_p, C.POINTER(rb.ImageView), C.c_int, C.c_int,
        C.c_void_p, C.c_void_p, C.c_char_p, C.c_size_t,
    ]
    lib.fp_register_frame_async.restype = C.c_int
    lib.fp_track_frame_async.argtypes = [
        C.c_void_p, C.POINTER(rb.ImageView), C.c_int,
        C.c_void_p, C.c_void_p, C.c_char_p, C.c_size_t,
    ]
    lib.fp_track_frame_async.restype = C.c_int
    layout = rb.validate_dataset(Path(args.bop_path), None, Path("/tmp"))
    if layout.errors:
        print(f"dataset validation failed: {layout.errors}")
        return 1
    cuda = Cuda()
    err = C.create_string_buffer(512)

    config = rb.Config()
    lib.fp_default_config(C.byref(config))
    config.n_hypotheses = int(os.environ.get("FP_N_HYPOTHESES", config.n_hypotheses))
    config.max_image_width, config.max_image_height = 1280, 720

    opt = rb.CreateOptions()
    opt.cad_path = str(layout.models_dir / f"obj_{args.obj_id:06d}.ply").encode()
    opt.device_id = 0
    opt.mesh_unit_scale = args.mesh_unit_scale
    opt.refine_model_path = args.refine_model_path.encode()
    opt.score_model_path = args.score_model_path.encode()
    opt.engine_cache_dir = args.engine_cache_dir.encode()

    handle = lib.fp_create(C.byref(opt), C.byref(config), err, len(err))
    assert handle, f"fp_create failed: {err.value.decode()}"
    handle = C.c_void_p(handle)
    lib.fp_prepare(handle, config.n_hypotheses, err, len(err))

    # Host frame (register frame with mask) + the following frame for track.
    rgb, depth, mask, k = rb.load_frame(layout, args.scene_id, args.image_id, args.obj_id, True)
    rgb = np.ascontiguousarray(rgb)
    depth = np.ascontiguousarray(depth.astype(np.float32))
    mask = np.ascontiguousarray(mask)
    k = np.ascontiguousarray(k.astype(np.float32))
    h, w = rgb.shape[:2]

    scene_camera = rb.read_json(layout.dataset_root / "test" / f"{args.scene_id:06d}"
                                / "scene_camera.json")
    next_im = next(i for i in sorted(int(x) for x in scene_camera) if i > args.image_id)
    rgb2, depth2, _, k2 = rb.load_frame(layout, args.scene_id, next_im, args.obj_id, False)
    rgb2 = np.ascontiguousarray(rgb2)
    depth2 = np.ascontiguousarray(depth2.astype(np.float32))
    k2 = np.ascontiguousarray(k2.astype(np.float32))

    # Device copies of both frames.
    d_rgb, d_depth, d_mask = cuda.to_device(rgb), cuda.to_device(depth), cuda.to_device(mask)
    d_rgb2, d_depth2 = cuda.to_device(rgb2), cuda.to_device(depth2)

    host_reg = make_view(w, h, rgb.ctypes.data_as(C.c_void_p),
                         depth.ctypes.data_as(C.c_void_p),
                         mask.ctypes.data_as(C.c_void_p), k)
    dev_reg = make_view(w, h, d_rgb, d_depth, d_mask, k)
    host_trk = make_view(w, h, rgb2.ctypes.data_as(C.c_void_p),
                         depth2.ctypes.data_as(C.c_void_p), None, k2)
    dev_trk = make_view(w, h, d_rgb2, d_depth2, None, k2)

    result = rb.PoseResult()

    # --- Register: host baseline, then device input, must be bit-identical. ---
    rc = lib.fp_register_frame(handle, C.byref(host_reg), -1, -1, C.byref(result), err, len(err))
    assert rc == 0, f"host register failed: {err.value.decode()}"
    host_reg_pose, host_reg_score = pose_of(result), result.score

    rc = lib.fp_track_frame(handle, C.byref(host_trk), -1, C.byref(result), err, len(err))
    assert rc == 0, f"host track failed: {err.value.decode()}"
    host_trk_pose = pose_of(result)

    rc = lib.fp_register_frame(handle, C.byref(dev_reg), -1, -1, C.byref(result), err, len(err))
    assert rc == 0, f"device register failed: {err.value.decode()}"
    dev_reg_pose, dev_reg_score = pose_of(result), result.score
    reg_delta = np.abs(dev_reg_pose - host_reg_pose).max()
    print(f"register: host score={host_reg_score:.4f} device score={dev_reg_score:.4f} "
          f"max|host-device| pose delta={reg_delta:.2e}")
    assert dev_reg_score == host_reg_score, "register score differs for device input"
    assert reg_delta == 0.0, f"register pose differs for device input ({reg_delta})"

    # --- Track from device buffers (state re-seeded by the device register). ---
    rc = lib.fp_track_frame(handle, C.byref(dev_trk), -1, C.byref(result), err, len(err))
    assert rc == 0, f"device track failed: {err.value.decode()}"
    trk_delta = np.abs(pose_of(result) - host_trk_pose).max()
    print(f"track:    max|host-device| pose delta={trk_delta:.2e}")
    assert trk_delta == 0.0, f"track pose differs for device input ({trk_delta})"

    # --- Async API: input production and result consumption share a caller stream. ---
    stream = cuda.create_stream()
    d_async_rgb = cuda.alloc(rgb.nbytes)
    d_async_depth = cuda.alloc(depth.nbytes)
    d_async_mask = cuda.alloc(mask.nbytes)
    d_async_rgb2 = cuda.alloc(rgb2.nbytes)
    d_async_depth2 = cuda.alloc(depth2.nbytes)
    d_result = cuda.alloc(C.sizeof(rb.PoseResult))
    cuda.copy_async(d_async_rgb, rgb.ctypes.data_as(C.c_void_p), rgb.nbytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE, stream)
    cuda.copy_async(d_async_depth, depth.ctypes.data_as(C.c_void_p), depth.nbytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE, stream)
    cuda.copy_async(d_async_mask, mask.ctypes.data_as(C.c_void_p), mask.nbytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE, stream)
    async_reg_view = make_view(w, h, d_async_rgb, d_async_depth, d_async_mask, k)
    async_reg = rb.PoseResult()
    rc = lib.fp_register_frame_async(
        handle, C.byref(async_reg_view), -1, -1, d_result, stream, err, len(err))
    assert rc == 0, f"async register submission failed: {err.value.decode()}"
    cuda.copy_async(C.byref(async_reg), d_result, C.sizeof(async_reg),
                    CUDA_MEMCPY_DEVICE_TO_HOST, stream)

    cuda.copy_async(d_async_rgb2, rgb2.ctypes.data_as(C.c_void_p), rgb2.nbytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE, stream)
    cuda.copy_async(d_async_depth2, depth2.ctypes.data_as(C.c_void_p), depth2.nbytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE, stream)
    async_trk_view = make_view(w, h, d_async_rgb2, d_async_depth2, None, k2)
    async_trk = rb.PoseResult()
    rc = lib.fp_track_frame_async(
        handle, C.byref(async_trk_view), -1, d_result, stream, err, len(err))
    assert rc == 0, f"async track submission failed: {err.value.decode()}"
    cuda.copy_async(C.byref(async_trk), d_result, C.sizeof(async_trk),
                    CUDA_MEMCPY_DEVICE_TO_HOST, stream)
    cuda.synchronize(stream)

    async_reg_delta = np.abs(pose_of(async_reg) - host_reg_pose).max()
    async_trk_delta = np.abs(pose_of(async_trk) - host_trk_pose).max()
    print(f"async:   register delta={async_reg_delta:.2e} "
          f"track delta={async_trk_delta:.2e}")
    assert async_reg.score == host_reg_score
    assert async_reg_delta == 0.0
    assert async_trk.score == 1.0
    assert async_trk_delta == 0.0

    # Tracking ignores the mask, so a pageable host mask left on the view is not rejected.
    host_mask_ptr = mask.ctypes.data_as(C.c_void_p)
    retained_trk_view = make_view(w, h, d_async_rgb2, d_async_depth2, host_mask_ptr, k2)
    rc = lib.fp_track_frame_async(
        handle, C.byref(retained_trk_view), -1, d_result, stream, err, len(err))
    assert rc == 0, f"async track with pageable mask failed: {err.value.decode()}"
    cuda.synchronize(stream)
    print("async track with pageable host mask: OK")

    # --- Async API error paths: rejected submissions return non-zero with a message. ---
    rc = lib.fp_register_frame_async(
        None, C.byref(async_reg_view), -1, -1, d_result, stream, err, len(err))
    expect_failure(rc, err, "Invalid handle or image", "register with NULL handle")
    rc = lib.fp_register_frame_async(handle, None, -1, -1, d_result, stream, err, len(err))
    expect_failure(rc, err, "Invalid handle or image", "register with NULL image")
    rc = lib.fp_register_frame_async(
        handle, C.byref(async_reg_view), -1, -1, None, stream, err, len(err))
    expect_failure(rc, err, "device_result is required", "register with NULL device_result")
    host_result = rb.PoseResult()
    rc = lib.fp_register_frame_async(
        handle, C.byref(async_reg_view), -1, -1, C.byref(host_result), stream, err, len(err))
    expect_failure(rc, err, "CUDA device or managed memory", "register into host memory")
    rc = lib.fp_track_frame_async(
        handle, C.byref(async_trk_view), -1, C.byref(host_result), stream, err, len(err))
    expect_failure(rc, err, "CUDA device or managed memory", "track into host memory")
    rc = lib.fp_register_frame_async(
        handle, C.byref(host_reg), -1, -1, d_result, stream, err, len(err))
    expect_failure(rc, err, "page-locked host memory", "register from pageable host frame")
    rc = lib.fp_track_frame_async(
        handle, C.byref(host_trk), -1, d_result, stream, err, len(err))
    expect_failure(rc, err, "page-locked host memory", "track from pageable host frame")
    pageable_mask_view = make_view(w, h, d_async_rgb, d_async_depth, host_mask_ptr, k)
    rc = lib.fp_register_frame_async(
        handle, C.byref(pageable_mask_view), -1, -1, d_result, stream, err, len(err))
    expect_failure(rc, err, "page-locked host memory", "register with pageable host mask")
    if cuda.device_count() > 1:
        d_other_result = cuda.alloc_on(1, C.sizeof(rb.PoseResult))
        rc = lib.fp_register_frame_async(
            handle, C.byref(async_reg_view), -1, -1, d_other_result, stream, err, len(err))
        expect_failure(rc, err, "estimator device", "register into another GPU's memory")
    else:
        print("error path skipped: register into another GPU's memory (single GPU)")

    # A failure after stream bridging must leave the handle and stream usable.
    fresh = lib.fp_create(C.byref(opt), C.byref(config), err, len(err))
    assert fresh, f"fp_create failed: {err.value.decode()}"
    fresh = C.c_void_p(fresh)
    rc = lib.fp_track_frame_async(
        fresh, C.byref(async_trk_view), -1, d_result, stream, err, len(err))
    expect_failure(rc, err, "No previous pose", "track before register")
    recovered = rb.PoseResult()
    rc = lib.fp_register_frame_async(
        fresh, C.byref(async_reg_view), -1, -1, d_result, stream, err, len(err))
    assert rc == 0, f"async register after failure failed: {err.value.decode()}"
    cuda.copy_async(C.byref(recovered), d_result, C.sizeof(recovered),
                    CUDA_MEMCPY_DEVICE_TO_HOST, stream)
    cuda.synchronize(stream)
    recovered_delta = np.abs(pose_of(recovered) - host_reg_pose).max()
    print(f"async:   register after failure delta={recovered_delta:.2e}")
    assert recovered.score == host_reg_score
    assert recovered_delta == 0.0
    lib.fp_destroy(fresh)

    # --- Micro-batched async register must return without waiting for the caller stream. ---
    chunked_config = rb.Config()
    C.memmove(C.byref(chunked_config), C.byref(config), C.sizeof(config))
    chunked_config.n_hypotheses, chunked_config.batch_size = 252, 42
    chunked = lib.fp_create(C.byref(opt), C.byref(chunked_config), err, len(err))
    assert chunked, f"fp_create (batch_size=42) failed: {err.value.decode()}"
    chunked = C.c_void_p(chunked)
    rc = lib.fp_prepare(chunked, chunked_config.n_hypotheses, err, len(err))
    assert rc == 0, f"fp_prepare (batch_size=42) failed: {err.value.decode()}"
    rc = lib.fp_register_frame(chunked, C.byref(dev_reg), GATED_REFINE_ITERS, -1,
                               C.byref(result), err, len(err))
    assert rc == 0, f"micro-batched register failed: {err.value.decode()}"
    chunked_pose, chunked_score = pose_of(result), result.score
    print(f"register: micro-batched score={chunked_score:.6f}")

    gate = cuda.gate_stream(stream)
    submit_start = time.monotonic()
    rc = lib.fp_register_frame_async(
        chunked, C.byref(async_reg_view), GATED_REFINE_ITERS, -1, d_result, stream, err,
        len(err))
    submit_sec = time.monotonic() - submit_start
    gate_held = not gate.timed_out
    gate.open()
    assert rc == 0, f"micro-batched async register failed: {err.value.decode()}"
    assert gate_held, (
        f"micro-batched async register blocked on the caller stream ({submit_sec:.1f}s)")
    chunked_async = rb.PoseResult()
    cuda.copy_async(C.byref(chunked_async), d_result, C.sizeof(chunked_async),
                    CUDA_MEMCPY_DEVICE_TO_HOST, stream)
    cuda.synchronize(stream)
    chunked_delta = np.abs(pose_of(chunked_async) - chunked_pose).max()
    print(f"async:   micro-batched register submitted in {submit_sec * 1e3:.1f} ms "
          f"with the caller stream held, delta={chunked_delta:.2e}")
    assert chunked_async.score == chunked_score
    assert chunked_delta == 0.0
    lib.fp_destroy(chunked)

    # --- Failed submissions must not leave estimator work unordered behind the caller. ---
    fault = C.CDLL(os.environ[FAULT_SHIM_ENV])
    fault.fp_fault_arm_wait.argtypes = [C.c_void_p]
    fault.fp_fault_arm_sync.argtypes = []
    fault.fp_fault_disarm.argtypes = []
    probe = cuda.create_nonblocking_stream()

    # The caller wait fails, so the estimator stream is synchronized before returning:
    # its result is complete when read from an unrelated non-blocking stream.
    cuda.clear(d_result, C.sizeof(rb.PoseResult))
    fault.fp_fault_arm_wait(stream)
    rc = lib.fp_register_frame_async(
        handle, C.byref(async_reg_view), -1, -1, d_result, stream, err, len(err))
    fault.fp_fault_disarm()
    message = err.value.decode()
    assert rc == FP_ASYNC_FAILED, f"expected FP_ASYNC_FAILED, got {rc}: {message}"
    assert "estimator stream was synchronized" in message, message
    quiesced = cuda.read_result(d_result, probe)
    quiesced_delta = np.abs(pose_of(quiesced) - host_reg_pose).max()
    print(f"error path ok: caller wait failure synchronizes the estimator "
          f"(delta={quiesced_delta:.2e})")
    assert quiesced.score == host_reg_score
    assert quiesced_delta == 0.0
    expect_no_seed(lib, handle, host_trk, err, "async register whose output handoff failed")

    # Neither the caller wait nor the estimator synchronization succeeds: the status says
    # the buffers are still in use, and fp_synchronize_device is the recovery signal.
    cuda.clear(d_result, C.sizeof(rb.PoseResult))
    fault.fp_fault_arm_wait(stream)
    fault.fp_fault_arm_sync()
    rc = lib.fp_register_frame_async(
        handle, C.byref(async_reg_view), -1, -1, d_result, stream, err, len(err))
    fault.fp_fault_disarm()
    message = err.value.decode()
    assert rc == FP_ASYNC_FAILED_WORK_PENDING, (
        f"expected FP_ASYNC_FAILED_WORK_PENDING, got {rc}: {message}")
    assert "fp_synchronize_device" in message, message
    rc = lib.fp_synchronize_device(err, len(err))
    assert rc == 0, f"fp_synchronize_device failed: {err.value.decode()}"
    recovered = cuda.read_result(d_result, probe)
    recovered_delta = np.abs(pose_of(recovered) - host_reg_pose).max()
    print(f"error path ok: pending work reported, recovered after fp_synchronize_device "
          f"(delta={recovered_delta:.2e})")
    assert recovered.score == host_reg_score
    assert recovered_delta == 0.0
    expect_no_seed(lib, handle, host_trk, err, "async register with pending work")

    # A rejected submission that queued no work leaves the committed seed in place.
    rc = lib.fp_register_frame(handle, C.byref(host_reg), -1, -1, C.byref(result), err, len(err))
    assert rc == 0, f"host register failed: {err.value.decode()}"
    capture_stream = cuda.create_stream()
    cuda.begin_capture(capture_stream)
    try:
        rc = lib.fp_register_frame_async(
            handle, C.byref(async_reg_view), -1, -1, d_result, capture_stream, err, len(err))
    finally:
        cuda.end_capture(capture_stream)
    assert rc == FP_ASYNC_FAILED, f"expected FP_ASYNC_FAILED, got {rc}"
    expect_failure(rc, err, "capturing caller streams", "register on a capturing stream")
    rc = lib.fp_track_frame(handle, C.byref(host_trk), -1, C.byref(result), err, len(err))
    assert rc == 0, f"track after a rejected submission failed: {err.value.decode()}"
    seed_delta = np.abs(pose_of(result) - host_trk_pose).max()
    print(f"seed ok:  rejected submission kept the committed seed (delta={seed_delta:.2e})")
    assert seed_delta == 0.0

    # Synchronous register whose readback fails must not seed tracking either.
    fault.fp_fault_arm_sync()
    rc = lib.fp_register_frame(handle, C.byref(host_reg), -1, -1, C.byref(result), err, len(err))
    fault.fp_fault_disarm()
    expect_failure(rc, err, "cudaStreamSynchronize", "register whose readback fails")
    rc = lib.fp_synchronize_device(err, len(err))
    assert rc == 0, f"fp_synchronize_device failed: {err.value.decode()}"
    expect_no_seed(lib, handle, host_trk, err, "register whose readback failed")

    # Async track whose output handoff fails clears the seed it advanced.
    rc = lib.fp_register_frame(handle, C.byref(host_reg), -1, -1, C.byref(result), err, len(err))
    assert rc == 0, f"host register failed: {err.value.decode()}"
    fault.fp_fault_arm_wait(stream)
    rc = lib.fp_track_frame_async(
        handle, C.byref(async_trk_view), -1, d_result, stream, err, len(err))
    fault.fp_fault_disarm()
    assert rc == FP_ASYNC_FAILED, f"expected FP_ASYNC_FAILED, got {rc}: {err.value.decode()}"
    expect_no_seed(lib, handle, host_trk, err, "async track whose output handoff failed")

    # A successful register restores tracking.
    rc = lib.fp_register_frame(handle, C.byref(host_reg), -1, -1, C.byref(result), err, len(err))
    assert rc == 0, f"host register failed: {err.value.decode()}"
    rc = lib.fp_track_frame(handle, C.byref(host_trk), -1, C.byref(result), err, len(err))
    assert rc == 0, f"track after a successful register failed: {err.value.decode()}"
    assert np.abs(pose_of(result) - host_trk_pose).max() == 0.0

    lib.fp_destroy(handle)
    cuda.free_all()
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
