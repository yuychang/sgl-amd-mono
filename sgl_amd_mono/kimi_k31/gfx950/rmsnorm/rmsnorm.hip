// SPDX-License-Identifier: Apache-2.0
// out = bf16(x * rsqrt(mean(x^2) + eps) * w), a row a workgroup, with the bits of aiter's rmsnorm2d_fwd
// (https://github.com/ROCm/aiter at 014f81208, MIT License, Copyright (C) 2024-2026, Advanced Micro Devices, Inc.:
// csrc/kernels/rmsnorm_quant_kernels.cu, add_rmsnorm_quant_kernel).
//
// aiter builds that kernel with -ffast-math, so its source does not say how it rounds. The steps here are those of its
// machine code: every square rounded before it is added, the additions one after another in a thread and pairwise
// above that, the mean through v_rcp_f32, eps added in fp64, v_rsq_f32, and the two products each rounded.

#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

#ifndef C10_HIP_KERNEL_LAUNCH_CHECK
#define C10_HIP_KERNEL_LAUNCH_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()
#endif

namespace {

constexpr int kThreads = 256, kWave = 64, kWaves = kThreads / kWave;
constexpr int kVec = 8;  // bf16 in 16 bytes
// loaded and stored whole: a uint4 behind a condition becomes four 4-byte loads, each with a branch of its own
using pack = uint32_t __attribute__((__vector_size__(16)));

template <int kCtrl>
__device__ __forceinline__ float dpp(float v) {
  return __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), kCtrl, 0xf, 0xf, false));
}

__device__ __forceinline__ float lane_value(float v, int lane) {
  return __int_as_float(__builtin_amdgcn_readlane(__float_as_int(v), lane));
}

// Lanes i ^ 1, i ^ 2, the half row mirrored, the row mirrored, then the four rows as (0 + 1) + (2 + 3).
__device__ __forceinline__ float wave_sum(float v) {
#pragma clang fp contract(off) reassociate(off)
  v += dpp<0xb1>(v);
  v += dpp<0x4e>(v);
  v += dpp<0x141>(v);
  v += dpp<0x140>(v);
  return (lane_value(v, 0) + lane_value(v, 16)) + (lane_value(v, 32) + lane_value(v, 48));
}

// The eight values of v, or zeros.
__device__ __forceinline__ void unpack(const pack& v, bool valid, float* f) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t w = valid ? v[i] : 0u;
    f[2 * i] = __uint_as_float(w << 16);
    f[2 * i + 1] = __uint_as_float(w & 0xffff0000u);
  }
}

__device__ __forceinline__ uint32_t bits(float f) {
  return __builtin_bit_cast(uint16_t, static_cast<__bf16>(f));
}

// A wave holds kWave * kVectors consecutive vectors of the row; vector i of a thread is i * kWave after its first.
// cols is a kernel argument also where it is known: the compiler would round 1 / cols, v_rcp_f32 does not.
template <int kVectors>
__global__ __launch_bounds__(kThreads) void rmsnorm_kernel(
    const pack* __restrict__ x, const pack* __restrict__ w, pack* __restrict__ out, int64_t x_stride, int cols,
    double eps) {
#pragma clang fp contract(off) reassociate(off)
  __shared__ float part[kWaves];
  const int lane = threadIdx.x % kWave, wave = threadIdx.x / kWave;
  const int first = wave * kWave * kVectors + lane, vectors = cols / kVec;
  const pack* row = x + blockIdx.x * x_stride;
  float xs[kVectors][kVec], ws[kVectors][kVec];
  pack xv[kVectors], wv[kVectors];
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    const int at = min(first + i * kWave, vectors - 1);  // past the row: its last vector, not used
    xv[i] = row[at];
    wv[i] = w[at];
  }
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    const bool valid = first + i * kWave < vectors;
    unpack(xv[i], valid, xs[i]);
    unpack(wv[i], valid, ws[i]);
  }
  float sum = xs[0][0] * xs[0][0];
#pragma unroll
  for (int e = 1; e < kVectors * kVec; ++e) {
    const float v = xs[e / kVec][e % kVec];
    sum = sum + v * v;
  }
  sum = wave_sum(sum);
  if (lane == 0) part[wave] = sum;
  __syncthreads();
  const float total = (part[0] + part[1]) + (part[2] + part[3]);
  const float mean = __builtin_amdgcn_rcpf(static_cast<float>(cols)) * total;
  const float scale = __builtin_amdgcn_rsqf(static_cast<float>(eps + static_cast<double>(mean)));
  pack* dst = out + static_cast<int64_t>(blockIdx.x) * vectors;
#pragma unroll
  for (int i = 0; i < kVectors; ++i) {
    const int at = first + i * kWave;
    uint32_t y[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      // + 0.f: aiter's offset of the weight, which makes a -0 weight a +0
      const float lo = xs[i][2 * e] * scale * (ws[i][2 * e] + 0.f);
      const float hi = xs[i][2 * e + 1] * scale * (ws[i][2 * e + 1] + 0.f);
      y[e] = bits(lo) | bits(hi) << 16;
    }
    if (at < vectors) dst[at] = pack{y[0], y[1], y[2], y[3]};
  }
}

// x, out [rows, cols] and w [cols] bf16; x's rows may lie apart. cols: the widths of these two thread layouts.
void rms_norm(const at::Tensor& out, const at::Tensor& x, const at::Tensor& w, double eps) {
  TORCH_CHECK(x.dim() == 2 && w.dim() == 1 && w.size(0) == x.size(1) && out.sizes() == x.sizes(), "shapes");
  const int64_t rows = x.size(0), cols = x.size(1);
  for (const at::Tensor* t : {&out, &x, &w}) {
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16, "bf16 tensors on the GPU");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t->data_ptr()) % 16 == 0, "16-byte aligned tensors");
  }
  TORCH_CHECK(out.is_contiguous() && w.is_contiguous() && x.stride(1) == 1 && x.stride(0) % kVec == 0, "strides");
  const bool narrow = cols > 2048 && cols <= 4096, wide = cols > 6144 && cols <= 8192;
  TORCH_CHECK((narrow || wide) && cols % kVec == 0, "no layout for ", cols, " columns");
  if (rows == 0) return;
  hipLaunchKernelGGL(
      (narrow ? rmsnorm_kernel<2> : rmsnorm_kernel<4>), dim3(static_cast<uint32_t>(rows)), dim3(kThreads), 0,
      at::hip::getCurrentHIPStreamMasqueradingAsCUDA(), static_cast<const pack*>(x.data_ptr()),
      static_cast<const pack*>(w.data_ptr()), static_cast<pack*>(out.data_ptr()), x.stride(0) / kVec,
      static_cast<int>(cols), eps);
  C10_HIP_KERNEL_LAUNCH_CHECK();
}

}  // namespace

#define MONO_LIBRARY(NAME, MODULE) TORCH_LIBRARY_FRAGMENT(NAME, MODULE)
MONO_LIBRARY(TORCH_EXTENSION_NAME, m) { m.def("rms_norm", rms_norm); }
