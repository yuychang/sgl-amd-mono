// SPDX-License-Identifier: Apache-2.0
// What the DCP8 launches share: the flag numbers, the compute units of a stream, tensor checks and the launch call.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>

#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#ifndef C10_HIP_KERNEL_LAUNCH_CHECK
#define C10_HIP_KERNEL_LAUNCH_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()
#endif

#define DCP8_DEVICE __forceinline__ __device__

// TORCH_LIBRARY_FRAGMENT with the extension's name expanded first.
#define DCP8_LIBRARY(NAME, MODULE) TORCH_LIBRARY_FRAGMENT(NAME, MODULE)

namespace dcp8 {

inline constexpr int kWorld = 8;

// The number a launch raises its flags to. 0 is the zeroed memory: the wrap goes to 2, so the parity still alternates.
DCP8_DEVICE uint32_t next_flag(int32_t epoch) {
  const uint32_t f = static_cast<uint32_t>(epoch) + 1u;
  return f == 0u ? 2u : f;
}

// ---- host

// Compute units the current stream runs on; 1 where a mask from the environment hides the number. A block that waits
// for others needs them resident, which one block a compute unit is.
inline int64_t stream_compute_units() {
  hipDevice_t device;
  C10_HIP_CHECK(hipGetDevice(&device));
  int cus = 0;
  C10_HIP_CHECK(hipDeviceGetAttribute(&cus, hipDeviceAttributeMultiprocessorCount, device));
  for (const char* name : {"HSA_CU_MASK", "ROC_GLOBAL_CU_MASK"}) {
    const char* mask = std::getenv(name);
    if (mask != nullptr && mask[0] != '\0') return 1;
  }
  uint32_t mask[32] = {};
  const uint32_t words = static_cast<uint32_t>((cus + 31) / 32);
  const hipStream_t stream = at::hip::getCurrentHIPStreamMasqueradingAsCUDA();
  if (words > 32 || hipExtStreamGetCUMask(stream, words, mask) != hipSuccess) return 1;
  int units = 0;
  for (uint32_t w = 0; w < words; ++w) {
    const int rest = cus - static_cast<int>(w * 32);
    units += __builtin_popcount(rest < 32 ? mask[w] & ((1u << rest) - 1u) : mask[w]);
  }
  return std::clamp(units, 1, cus);
}

// `t` lies on the GPU with this type and shape (-1: any size), dense from dimension `dense` on.
inline void expect(
    const at::Tensor& t, at::ScalarType dtype, std::initializer_list<int64_t> shape, const char* name,
    int64_t dense = 0) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == dtype, name, " must be a GPU tensor of ", dtype);
  TORCH_CHECK(t.dim() == static_cast<int64_t>(shape.size()), name, " has shape ", t.sizes());
  int64_t stride = 1;
  for (int64_t d = t.dim() - 1; d >= 0; --d) {
    const int64_t size = shape.begin()[d];
    TORCH_CHECK(size < 0 || t.size(d) == size, name, " has shape ", t.sizes());
    TORCH_CHECK(d < dense || t.size(d) == 1 || t.stride(d) == stride, name, " has strides ", t.strides());
    stride *= t.size(d);
  }
}

inline void expect_aligned(const at::Tensor& t, const char* name) {
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, name, " is not 16-byte aligned");
}

// The ranks' addresses of one peer buffer, as this process maps them.
template <class T>
void read_addresses(const at::Tensor& addresses, T* (&out)[kWorld], const char* name) {
  TORCH_CHECK(
      addresses.device().is_cpu() && addresses.scalar_type() == at::kLong && addresses.numel() == kWorld &&
          addresses.is_contiguous(),
      name, " must be ", kWorld, " int64 addresses on the CPU");
  for (int r = 0; r < kWorld; ++r) out[r] = reinterpret_cast<T*>(addresses.data_ptr<int64_t>()[r]);
}

template <class Kernel, class... Args>
void launch(Kernel kernel, int64_t blocks, int threads, const Args&... args) {
  hipLaunchKernelGGL(
      kernel, dim3(static_cast<uint32_t>(blocks)), dim3(static_cast<uint32_t>(threads)), 0,
      at::hip::getCurrentHIPStreamMasqueradingAsCUDA(), args...);
  C10_HIP_KERNEL_LAUNCH_CHECK();
}

}  // namespace dcp8
