// SPDX-License-Identifier: Apache-2.0
// The DCP8 top-2048 as a launch of its own (topk.h).
#include <torch/library.h>

#include "ahead.h"

namespace dcp8 {
namespace topk {

// gather_block on every block of the grid, written out: called, it compiles to other code than SGLang's kernel.
__global__ __launch_bounds__(kThreads) void topk_kernel(const Params p, const LocalParams q) {
  __shared__ LocalSmem<kLocalPer> lds;
  const int grid = static_cast<int>(gridDim.x);
  const auto chunks_of = [&](int row) { return local_chunk_count<kLocalPer>(q.lens[row], q.min_chunks, q.max_chunks); };
  if (q.max_chunks > 1) {
    for (int task = static_cast<int>(blockIdx.x); task < p.rows * q.max_chunks; task += grid) {
      const int row = task % p.rows, c = task / p.rows;
      const int nch = chunks_of(row);
      if (nch > 1 && c < nch) select_chunk(p, q, row, c, nch, next_flag(p.state[row]), lds);
    }
  }
  for (int row = static_cast<int>(blockIdx.x); row < p.rows; row += grid) {
    const uint32_t flag = next_flag(p.state[row]);
    const OwnCandidates own = select_own(p, q, row, chunks_of(row), flag, lds);
    gather_row(p, row, flag, own, lds.sm);
    if (row + grid < p.rows) __syncthreads();
  }
}

// The same rows by way of the keys ahead of the cut (ahead.h).
__global__ __launch_bounds__(kThreads) void topk_ahead_kernel(const Params p, const LocalParams q) {
  __shared__ LocalSmem<kLocalPer> lds;
  gather_block_ahead(p, q, static_cast<int>(blockIdx.x), static_cast<int>(gridDim.x), lds);
}

int64_t data_bytes() {
  return 2 * kHalfWords * static_cast<int64_t>(sizeof(uint32_t));
}

int64_t flag_bytes() {
  return (kFlagBase + int64_t{kMaxRows} * kWorld) * static_cast<int64_t>(sizeof(uint32_t));
}

// launch_of's arguments
template <bool kAhead>
void run(
    const at::Tensor& logits, const at::Tensor& local_lens, const at::Tensor& chunk_scores,
    const at::Tensor& chunk_positions, const at::Tensor& chunk_flags, int64_t min_chunks, const at::Tensor& global_lens,
    const at::Tensor& page_table, const at::Tensor& out, const at::Tensor& out_len, const at::Tensor& data,
    const at::Tensor& flags, const at::Tensor& state, int64_t span, int64_t rank) {
  const Launch l = launch_of(
      logits, local_lens, chunk_scores, chunk_positions, chunk_flags, min_chunks, global_lens, page_table, out, out_len,
      data, flags, state, span, rank);
  launch(kAhead ? topk_ahead_kernel : topk_kernel, resident_grid(l.tasks), kThreads, l.params, l.local);
}

}  // namespace topk
}  // namespace dcp8

DCP8_LIBRARY(TORCH_EXTENSION_NAME, m) {
  m.def("topk_data_bytes", dcp8::topk::data_bytes);
  m.def("topk_flag_bytes", dcp8::topk::flag_bytes);
  m.def("topk", dcp8::topk::run<false>);
  m.def("topk_ahead", dcp8::topk::run<true>);
}
