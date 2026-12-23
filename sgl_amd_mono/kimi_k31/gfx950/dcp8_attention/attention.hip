// SPDX-License-Identifier: Apache-2.0
// Ported from aiter (https://github.com/ROCm/aiter), which carries this notice:
//
// Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
//
// MIT License
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
//
// A DCP rank's sparse attention of an MLA decode step past 24 rows in one launch (wave64, gfx950): SGLang's MXFP8 launch and its
// sparse_mla_decode_gfx950, with a row's heads on several blocks. The output bytes are those of the two launches.
//
// SGLang gives a row one block: at 48 rows 48 of the 256 compute units work. Here ``groups`` blocks take 96 / groups heads of it each,
// so nothing is merged. A wave still holds 16 heads for good; the waves without heads load, dequantize and store the KV rows with the
// others and leave the scores, the softmax and p V out. The wave that holds 16 heads makes MXFP8 of their query itself (Query).
#include <torch/library.h>

#include "mla.h"

namespace dcp8 {
namespace attention {

// Block b: row b / groups, heads b % groups * H / groups on.
template <class Traits>
__global__ __launch_bounds__(Traits::BLOCK_SIZE, 2) void sparse_mla_decode_kernel(Kargs kargs) {
  using T = opus::remove_cvref_t<Traits>;

  __shared__ char smem_kv[4 * T::smem_kv_bytes()];
  __shared__ char smem_kv_scale[2 * T::smem_mxscl_bytes];

  constexpr float LOG2_E = 1.44269504089f;
  const int block = opus::block_id_x();
  mla_decode_one_work<Traits>(
      kargs, block / kargs.groups, block % kargs.groups, smem_kv, smem_kv_scale, kargs.softmax_scale * LOG2_E);
}

// ---- host

void attend(
    const at::Tensor& q_nope, const at::Tensor& q_rope, const at::Tensor& kv, const at::Tensor& slots, const at::Tensor& lens,
    const at::Tensor& out, const at::Tensor& lse, double sm_scale, int64_t groups) {
  const Kargs k = make_kargs(q_nope, q_rope, kv, slots, lens, out, lse, sm_scale, groups);
  launch(sparse_mla_decode_kernel<Traits>, q_nope.size(0) * groups, Traits::BLOCK_SIZE, k);
}

}  // namespace attention
}  // namespace dcp8

DCP8_LIBRARY(TORCH_EXTENSION_NAME, m) {
  m.def("attend", dcp8::attention::attend);
}
