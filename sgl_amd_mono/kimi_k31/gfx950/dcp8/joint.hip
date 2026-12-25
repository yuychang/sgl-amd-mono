#include <torch/library.h>

#define DCP8_JOINT_SELECT
#include "topk.h"

namespace dcp8::topk {

using Input = __bf16 __attribute__((ext_vector_type(8)));
using Output = __bf16 __attribute__((ext_vector_type(4)));
using Accum = float __attribute__((ext_vector_type(4)));
union Workspace {
  LocalSmem<kLocalPer> select;
  Input query[7][4][64];
};

DCP8_DEVICE void absorb(
    int head, int rows, const Input* __restrict__ query,
    const Input* __restrict__ weight, Output* __restrict__ result, Workspace& scratch) {
  const int group = head * 32 + threadIdx.x / 64;
  const int lane = threadIdx.x % 64;
  Input tiles[2][4];
  #pragma unroll
  for (int half = 0; half < 2; ++half) {
    #pragma unroll
    for (int depth = 0; depth < 4; ++depth) {
      tiles[half][depth] = weight[((group + 16 * half) * 4 + depth) * 64 + lane];
    }
  }
  for (int item = threadIdx.x; item < 112 * 16; item += kThreads) {
    const int row = item / 16;
    const int col = item % 16;
    scratch.query[row / 16][col / 4][(col % 4) * 16 + row % 16] =
        query[min(row, rows - 1) * (22528 / 8) + head * (192 / 8) + col];
  }
  __syncthreads();
  #pragma unroll
  for (int base = 0; base < 108; base += 16) {
    if (base >= rows) break;
    const int row = base + lane % 16;
    Accum acc[2] = {};
    #pragma unroll
    for (int depth = 0; depth < 4; ++depth) {
      const Input value = scratch.query[base / 16][depth][lane];
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        acc[half] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(tiles[half][depth], value, acc[half], 0, 0, 0);
      }
    }
    if (row < rows) {
      #pragma unroll
      for (int half = 0; half < 2; ++half) {
        result[row * (96 * 512 / 4) + (group + 16 * half) * 4 + lane / 16] = __builtin_convertvector(acc[half], Output);
      }
    }
  }
}

__global__ __launch_bounds__(kThreads) void joint_select_kernel(
    const Params params, const LocalParams local, const Input* __restrict__ query,
    const Input* __restrict__ weight, Output* __restrict__ result) {
  __shared__ Workspace scratch;
  const int block = blockIdx.x;
  const int grid = gridDim.x;
  gather_block(params, local, block, grid, scratch.select);
  const int head = block - (grid - 96);
  if (head < 0) return;
  __syncthreads();
  absorb(head, params.rows, query, weight, result, scratch);
}

void joint_select(
    const at::Tensor& logits, const at::Tensor& local_lens, const at::Tensor& chunk_scores,
    const at::Tensor& chunk_positions, const at::Tensor& chunk_flags, int64_t min_chunks, const at::Tensor& global_lens,
    const at::Tensor& page_table, const at::Tensor& out, const at::Tensor& out_len, const at::Tensor& data,
    const at::Tensor& flags, const at::Tensor& state, int64_t span, int64_t rank,
    const at::Tensor& query, const at::Tensor& weight, const at::Tensor& result) {
  const Launch work = launch_of(
      logits, local_lens, chunk_scores, chunk_positions, chunk_flags, min_chunks, global_lens, page_table, out, out_len,
      data, flags, state, span, rank);
  const int64_t rows = out.size(0);
  const int64_t blocks = resident_grid(256);
  TORCH_CHECK(rows >= 48 && rows <= 108 && rows % 6 == 0 && blocks == 256);
  expect(query, at::kBFloat16, {rows, 22528}, "query");
  expect(weight, at::kBFloat16, {96, 32, 4, 4, 16, 8}, "weight");
  expect(result, at::kBFloat16, {rows, 96, 512}, "result");
  expect_aligned(query, "query");
  expect_aligned(weight, "weight");
  expect_aligned(result, "result");
  launch(joint_select_kernel, blocks, kThreads, work.params, work.local, static_cast<const Input*>(query.data_ptr()),
         static_cast<const Input*>(weight.data_ptr()), static_cast<Output*>(result.data_ptr()));
}

}

DCP8_LIBRARY(TORCH_EXTENSION_NAME, module) {
  module.def("joint_select", dcp8::topk::joint_select);
}
