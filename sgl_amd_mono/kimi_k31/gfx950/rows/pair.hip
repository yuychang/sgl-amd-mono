#include <hip/hip_runtime.h>
#include <cstdint>

namespace {
using HalfPair = __bf16 __attribute__((ext_vector_type(2)));
using HalfQuad = __bf16 __attribute__((ext_vector_type(4)));
using Fragment = __bf16 __attribute__((ext_vector_type(8)));
using Quad = float __attribute__((ext_vector_type(4)));
using Packed = int __attribute__((ext_vector_type(2)));
using Local = __attribute__((address_space(3))) Packed;
constexpr int row_bytes = 656;
constexpr int heads = 96;
constexpr int groups = 2;
constexpr int blocks = heads / (16 * groups);
constexpr int tile = 32;
constexpr int tiles = 2048 / tile;

struct Inputs {
  const __bf16* query;
  const __bf16* rope;
  const uint8_t* cache;
  const int* indices;
  __bf16* output;
  int bytes;
  int stride;
  int row_stride;
  float scale;
};

__device__ __forceinline__ Fragment convert(Packed words) {
  const HalfPair low = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(words[0], 1.0f, false);
  const HalfPair mid = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(words[0], 1.0f, true);
  const HalfPair high = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(words[1], 1.0f, false);
  const HalfPair end = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(words[1], 1.0f, true);
  return {low[0], low[1], mid[0], mid[1], high[0], high[1], end[0], end[1]};
}

__device__ __forceinline__ Quad product(Fragment lhs, Fragment rhs, Quad acc) {
  return __builtin_amdgcn_mfma_f32_16x16x32_bf16(lhs, rhs, acc, 0, 0, 0);
}

__device__ __forceinline__ void rendezvous() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
}

template<bool maximum>
__device__ __forceinline__ float reduce(float value) {
  const auto bits = __float_as_uint(value);
  const auto wide = __builtin_amdgcn_permlane32_swap(bits, bits, false, true);
  const float left = __uint_as_float(wide[0]), right = __uint_as_float(wide[1]);
  const auto partial = __float_as_uint(maximum ? fmaxf(left, right) : left + right);
  const auto narrow = __builtin_amdgcn_permlane16_swap(partial, partial, false, true);
  const float first = __uint_as_float(narrow[0]), second = __uint_as_float(narrow[1]);
  return maximum ? fmaxf(first, second) : first + second;
}

struct Online {
  float largest;
  float sum;
  Quad acc[8];

  __device__ __forceinline__ Fragment update(const Quad scores[2], const Quad scale[2]) {
    float local = -INFINITY;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int item = 0; item < 4; ++item) local = fmaxf(local, scores[half][item]);
    }
    local = reduce<true>(local);
    if (__builtin_amdgcn_ballot_w64(local > largest + 8.0f)) {
      const float next = fmaxf(local, largest);
      const float alpha = __builtin_amdgcn_exp2f(largest - (next == -INFINITY ? 0.0f : next));
      sum *= alpha;
#pragma unroll
      for (int chunk = 0; chunk < 8; ++chunk) acc[chunk] *= alpha;
      largest = next;
    }
    const float offset = largest == -INFINITY ? 0.0f : largest;
    Fragment result;
    float subtotal = 0.0f;
#pragma unroll
    for (int item = 0; item < 4; ++item) {
      const float low = __builtin_amdgcn_exp2f(scores[0][item] - offset);
      const float high = __builtin_amdgcn_exp2f(scores[1][item] - offset);
      subtotal += low + high;
      result[item] = static_cast<__bf16>(low * scale[0][item]);
      result[4 + item] = static_cast<__bf16>(high * scale[1][item]);
    }
    sum += subtotal;
    return result;
  }
};

__global__ __launch_bounds__(256) void sparse_pair(const Inputs params) {
  __shared__ alignas(16) uint8_t data[2][tile * row_bytes];
  __shared__ alignas(16) float masks[2][tile];
  __shared__ Quad partial[groups][2][4][64];
  const int per_die = gridDim.x / 8;
  const int ordinal = blockIdx.x;
  const int work = ordinal < per_die * 8 ? (ordinal % 8) * per_die + ordinal / 8 : ordinal;
  const int row = work / blocks;
  const int lane = threadIdx.x % 64;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / 64);
  const int column = lane % 16;
  const int stripe = lane / 16;
  const int head = work % blocks * groups * 16 + column;
  const int* ids = params.indices + row * 2048 + wave * 8;
  const auto cache = __builtin_amdgcn_make_buffer_rsrc(const_cast<uint8_t*>(params.cache), 0, params.bytes, 0x20000);
  auto fetch = [&](int stage, int key) {
    if (lane < 8) masks[stage][wave * 8 + lane] = key >= 0 ? 0.0f : -INFINITY;
    if (lane < 41) {
#pragma unroll
      for (int position = 0; position < 8; ++position) {
        const int id = __builtin_amdgcn_readlane(key, position);
        auto* destination = (__attribute__((address_space(3))) void*)&data[stage][(wave * 8 + position) * row_bytes];
        __builtin_amdgcn_raw_ptr_buffer_load_lds(cache, destination, 16, lane * 16 + unsigned(id) * row_bytes, 0, 0, 0);
      }
    }
  };
  const int kv_column = wave * 128;
  const int rope_column = (wave % 2) * 32 + stripe * 8;
  fetch(0, ids[lane % 8]);
  int next = ids[tile + lane % 8];
  Fragment query[groups][4], rope[groups];
  Online states[groups] = {};
#pragma unroll
  for (int group = 0; group < groups; ++group) {
    const int actual = head + group * 16;
    const auto* base = params.query + (row * heads + actual) * 512 + kv_column + stripe * 8;
#pragma unroll
    for (int step = 0; step < 4; ++step) query[group][step] = *reinterpret_cast<const Fragment*>(base + step * 32);
    rope[group] = *reinterpret_cast<const Fragment*>(params.rope + row * params.row_stride + actual * params.stride + rope_column);
    states[group].largest = -INFINITY;
  }
  const int key_row = (column / 8) * 16 + stripe * 4 + (column / 2) % 4;
  const int value = key_row * row_bytes + kv_column + (column % 2) * 8;
#pragma unroll 1
  for (int iteration = 0; iteration < tiles; ++iteration) {
    const int slot = iteration % 2;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    rendezvous();
    if (iteration + 1 < tiles) fetch(1 - slot, next);
    next = ids[min(iteration + 2, tiles - 1) * tile + lane % 8];
    const auto* local = data[slot];
    Quad scale[2];
    Quad dots[groups][2] = {};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const auto* keys = local + 16 * half * row_bytes;
#pragma unroll
      for (int step = 0; step < 4; ++step) {
        const auto* ptr = keys + column * row_bytes + kv_column + stripe * 8 + step * 32;
        const Fragment key = convert(*reinterpret_cast<const Packed*>(ptr));
#pragma unroll
        for (int group = 0; group < groups; ++group)
          dots[group][half] = product(key, query[group][step], dots[group][half]);
      }
#pragma unroll
      for (int item = 0; item < 4; ++item)
        scale[half][item] = *reinterpret_cast<const float*>(keys + (stripe * 4 + item) * row_bytes + 512 + 4 * wave);
    }
    const auto rotation = *reinterpret_cast<const Fragment*>(local + (wave / 2 * 16 + column) * row_bytes + 528 + 2 * rope_column);
#pragma unroll
    for (int group = 0; group < groups; ++group) {
      Quad low = dots[group][0] * scale[0], high = dots[group][1] * scale[1];
      if (wave < 2) low = product(rotation, rope[group], low);
      else high = product(rotation, rope[group], high);
      partial[group][0][wave][lane] = low;
      partial[group][1][wave][lane] = high;
    }
    rendezvous();
    Fragment probs[groups];
#pragma unroll
    for (int group = 0; group < groups; ++group) {
      Quad scores[2];
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        Quad total = partial[group][half][0][lane];
#pragma unroll
        for (int source = 1; source < 4; ++source) total += partial[group][half][source][lane];
        const auto mask = *reinterpret_cast<const Quad*>(masks[slot] + half * 16 + stripe * 4);
#pragma unroll
        for (int item = 0; item < 4; ++item) scores[half][item] = fmaf(total[item], params.scale, mask[item]);
      }
      probs[group] = states[group].update(scores, scale);
    }
#pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk) {
      const Fragment fragment = convert(__builtin_amdgcn_ds_read_tr8_b64_v2i32((Local*)(local + value + chunk * 16)));
#pragma unroll
      for (int group = 0; group < groups; ++group)
        states[group].acc[chunk] = product(fragment, probs[group], states[group].acc[chunk]);
    }
  }
#pragma unroll
  for (int group = 0; group < groups; ++group) {
    const float denominator = reduce<false>(states[group].sum);
    const float factor = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    auto* out = params.output + (row * heads + head + 16 * group) * 512 + kv_column + stripe * 4;
#pragma unroll
    for (int chunk = 0; chunk < 8; ++chunk)
      *reinterpret_cast<HalfQuad*>(out + chunk * 16) = __builtin_convertvector(states[group].acc[chunk] * factor, HalfQuad);
  }
}
}

#ifndef ASSEMBLY_ONLY
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#include <torch/library.h>

void run_pair(const at::Tensor& query, const at::Tensor& rope, const at::Tensor& cache,
              const at::Tensor& indices, const at::Tensor& output, double scale) {
  const auto rows = query.size(0);
  TORCH_CHECK(rows > 0 && rows <= 2048 && query.is_cuda());
  for (const auto* arg : {&query, &rope, &cache, &indices, &output}) {
    TORCH_CHECK(arg->device() == query.device() && reinterpret_cast<uintptr_t>(arg->data_ptr()) % 16 == 0);
  }
  TORCH_CHECK(query.scalar_type() == at::kBFloat16 && query.is_contiguous());
  TORCH_CHECK(query.sizes() == at::IntArrayRef({rows, heads, 512}));
  TORCH_CHECK(rope.scalar_type() == at::kBFloat16 && rope.sizes() == at::IntArrayRef({rows, heads, 64}));
  TORCH_CHECK(rope.stride(2) == 1 && rope.stride(1) == 192 && rope.stride(0) == heads * 192);
  TORCH_CHECK(cache.is_contiguous() && cache.element_size() == 1 && cache.numel() < INT32_MAX);
  TORCH_CHECK(cache.size(-1) == row_bytes && cache.numel() == cache.size(0) * row_bytes);
  TORCH_CHECK(indices.is_contiguous() && indices.scalar_type() == at::kInt);
  TORCH_CHECK(indices.sizes() == at::IntArrayRef({rows, 2048}));
  TORCH_CHECK(output.is_contiguous() && output.scalar_type() == at::kBFloat16 && output.sizes() == query.sizes());
  const Inputs params{static_cast<const __bf16*>(query.data_ptr()), static_cast<const __bf16*>(rope.data_ptr()),
                      static_cast<const uint8_t*>(cache.data_ptr()), indices.data_ptr<int>(),
                      static_cast<__bf16*>(output.data_ptr()), int(cache.numel()), int(rope.stride(1)),
                      int(rope.stride(0)), float(scale * 1.4426950408889634)};
  hipLaunchKernelGGL(sparse_pair, dim3(rows * blocks), dim3(256), 0, at::hip::getCurrentHIPStreamMasqueradingAsCUDA(), params);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

TORCH_LIBRARY_FRAGMENT(TORCH_EXTENSION_NAME, library) {
  library.def("pair", run_pair);
}
#endif
