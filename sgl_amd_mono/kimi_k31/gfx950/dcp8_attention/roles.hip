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
// The DCP rank's sparse attention of attention.hip with the work of 16 heads shared out to the waves of a block: the same bytes, 3 us a launch less.
//
// There one wave has 16 heads for good: their scores, softmax and p V, one after another, four barriers a tile of 32 keys, while the others only
// load. Here a wave has the scores and the softmax of 16 heads (kScores), one, two or four waves have 512, 256 or 128 columns each of their p V
// (kColumns), and all eight load the KV rows and dequantize V; one barrier a tile. p, the softmax's rescale and 1 / sum go from the first to the
// others through LDS, lane by lane. The loop reads tile t's scores while it sums tile t - 1's p V.
#include <torch/library.h>

#include "mla.h"

namespace dcp8 {
namespace attention {

constexpr int kMost = 24;  // tiles of the new path; a longer row takes the pipeline above
enum { kScores = 0, kColumns = 1, kLoads = 2 };

template <class T, int TILES>
struct Ring {
  static constexpr int PARTS = TILES == 1 ? 4 : TILES == 2 ? 2 : 1;  // waves of a head tile's p V
  static constexpr int DEPTH = 2;  // tiles of KV rows in LDS or on their way: three or four are no faster
  static constexpr int K = static_cast<int>(T::smem_k_nope_bytes + T::smem_k_rope_bytes), S = static_cast<int>(T::smem_mxscl_bytes), V = static_cast<int>(T::smem_v_bytes);
  static constexpr int P = 64 * (16 + 4 + 4);  // p, rescale, 1 / sum of 64 lanes
  static constexpr int LDS_BYTES = DEPTH * (K + S) + 2 * V + 2 * TILES * P;
  static constexpr int OLD_BYTES = static_cast<int>(4 * T::smem_kv_bytes() + 2 * T::smem_mxscl_bytes);
  static_assert(LDS_BYTES <= 160 * 1024);
  // the (tile, part) wave w has, -1 for none: the four SIMDs take waves in turn, and a scores wave has one to itself where it can
  __device__ static int part_of(int w) {
    if constexpr (TILES == 1) return w >= 1 && w <= 3 ? w - 1 : w == 5 ? 3 : -1;
    if constexpr (TILES == 2) return w == 2 ? 0 : w == 3 ? 1 : w == 6 ? 2 : w == 7 ? 3 : -1;
    return w >= 3 && w <= 5 ? w - 3 : -1;
  }
};

__device__ __forceinline__ void meet() {
  using namespace opus;
  __builtin_amdgcn_sched_barrier(0);
  s_waitcnt_lgkmcnt(0_I);
  asm volatile("" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
  __builtin_amdgcn_sched_barrier(0);
}

template <class T, int TILES, int ROLE>
__device__ void ring(const Kargs& kargs, int row, int group, int wave, char* lds, float temperature_scale) {
  using namespace opus;
  using R = Ring<T, TILES>;
  using D_NOPE = typename T::D_NOPE;
  using D_ROPE = typename T::D_ROPE;
  using D_ACC = typename T::D_ACC;
  constexpr bool SCORES = ROLE == kScores, COLUMNS = ROLE == kColumns;
  constexpr int DEPTH = R::DEPTH, PARTS = R::PARTS, SLICES = T::NUM_D_SLICES / PARTS;
  int lane = thread_id_x() % T::WARP_SIZE;
  asm volatile("" : "+v"(lane));
  const int sixteen = lane / T::W_M;
  const int part = COLUMNS ? R::part_of(wave) : 0;
  const int tile16 = SCORES ? wave : part / PARTS, column = part % PARTS * (T::D_NOPE_SIZE / PARTS);
  const int head = group * TILES * T::Q_TILE_SIZE + tile16 * T::Q_TILE_SIZE;

  Query<T> query;
  vector_t<D_NOPE, T::W_M * T::D_NOPE_SIZE / T::WARP_SIZE> v_q;
  vector_t<D_ROPE, T::W_M * T::D_ROPE_SIZE / T::WARP_SIZE> v_qr;
  int scale_q = 0;
  if constexpr (SCORES) query.load(kargs, row, head + lane % T::W_M, sixteen, v_qr);

  // the slots of the first tiles are asked for before the row's count is known; those past it become 0 below, as a read past the end is
  auto g_slots = make_gmem(kargs.indices + row * kargs.topk, kargs.topk * sizeof(int));
  const int place = lane / 8 * 4 + wave % 4;  // of a wave's eight rows of a tile
  int page[kMost];
  static_for<kMost / 2>([&](auto t) { page[t.value] = g_slots.template _load<1>((t.value * T::KV_TILE_SIZE + place) * 4)[0]; });
  const int keys = min(max(kargs.topk_length[row], 0), kargs.topk);
  const int n = ceil_div(keys, T::KV_TILE_SIZE);
  if (n > kMost / 2) static_for<kMost / 2>([&](auto t) { page[kMost / 2 + t.value] = g_slots.template _load<1>(((kMost / 2 + t.value) * T::KV_TILE_SIZE + place) * 4)[0]; });

  auto g_k_nope = make_gmem(reinterpret_cast<const D_NOPE*>(kargs.kv), kargs.total_tokens * kRowBytes * sizeof(D_NOPE));
  auto g_k_rope = make_gmem(reinterpret_cast<const D_ROPE*>(kargs.kv + kRopeOff), kargs.total_tokens * (kRowBytes / 2) * sizeof(D_ROPE));
  auto g_scale = make_gmem(reinterpret_cast<const D_NOPE*>(kargs.kv + kScaleOff), kargs.total_tokens * kRowBytes * sizeof(D_NOPE));
  auto u_gk_nope = make_layout_gk_nope<T>(wave, lane);
  auto u_sk_nope = make_layout_sk_nope<T>(wave);
  auto u_gk_rope = make_layout_gk_rope<T>(lane);
  auto u_sk_rope = make_layout_sk_rope<T>(wave);
  auto u_gk_mxscl = make_layout_gk_mxscl<T>(lane);
  auto u_sk_mxscl = make_layout_sk_mxscl<T>(wave);
  auto u_rk_nope = make_layout_rk_nope<T>(lane);
  auto u_rk_rope = make_layout_rk_rope<T>(lane);
  auto u_rk_mxscl = make_layout_rk_mxscl<T>(lane);
  auto u_rv_dequant = make_layout_rv_dequant<T>(wave, lane);
  auto u_sv_dequant = make_layout_sv_dequant<T>(wave, lane);
  auto u_rv = make_layout_rv<T>(lane);

  char* const scales = lds + DEPTH * R::K;
  char* const values = scales + DEPTH * R::S;
  char* const shared = values + 2 * R::V + tile16 * 2 * R::P;

  // three loads a wave: the counts of the waits below
  auto ask = [&](int t, int slot) {
    const int at = t * T::KV_TILE_SIZE + place < keys ? page[t] : 0;
    char* k = lds + slot * R::K;
    async_load<T::VEC_KV_NOPE>(g_k_nope, k, u_gk_nope + at * kRowBytes, u_sk_nope);
    if (wave < 4) {
      async_load<T::VEC_KV_ROPE>(g_k_rope, k + T::smem_k_nope_bytes, u_gk_rope + at * (kRowBytes / 2), u_sk_rope);
    } else {
      async_load<4>(g_scale, scales + slot * R::S, u_gk_mxscl + at * kRowBytes, u_sk_mxscl);
    }
  };
  static_assert(T::kv_buffer_load_insts == 3);
  auto wait_for = [&](int after) {  // the rows of a tile, with ``after`` tiles asked for behind it
    __builtin_amdgcn_sched_barrier(0);
    if (after >= DEPTH - 1) s_waitcnt_vmcnt(number<3 * (DEPTH - 1)>{});
    else if (after == 2 && DEPTH > 3) s_waitcnt_vmcnt(6_I);
    else if (after == 1) s_waitcnt_vmcnt(3_I);
    else s_waitcnt_vmcnt(0_I);
  };

  vector_t<D_ACC, T::Q_TILE_SIZE * T::D_NOPE_SIZE / PARTS / T::WARP_SIZE> v_o;
  auto* o_slice = reinterpret_cast<vector_t<D_ACC, T::Q_TILE_SIZE * T::SLICE_D / T::WARP_SIZE>*>(&v_o);
  D_ACC m_row = numeric_limits<D_ACC>::lowest(), l_row = 0.0f;

  if (n > 0) {
    static_for<DEPTH>([&](auto t) { if (t.value < n) ask(t.value, t.value); });
    if constexpr (SCORES) query.quantize(sixteen, v_q, scale_q);
    if constexpr (COLUMNS) clear(v_o);
    wait_for(min(DEPTH, n) - 1);
    meet();
  }

  auto mfma_nope = make_mfma<D_NOPE, D_NOPE, D_ACC>(number<T::W_M>{}, number<T::W_N>{}, number<T::W_K_NOPE>{});
  auto mma_rope = make_tiled_mma<D_ROPE, D_ROPE, D_ACC>(
      seq<T::GEMM0_E_M, T::GEMM0_E_N, 1_I>{}, seq<1_I, 1_I, 1_I>{}, seq<T::W_M, T::W_N, T::W_K_ROPE>{}, mfma_adaptor_swap_ab{});
  auto mma_pv = make_tiled_mma<D_ROPE, D_ROPE, D_ACC>(
      seq<T::GEMM1_E_M, T::GEMM1_E_N, T::GEMM1_E_K>{}, seq<T::T_M, T::T_N, T::T_K>{}, seq<T::W_M, T::W_N, T::W_K_ROPE>{}, mfma_adaptor_swap_ab{});
  using k_tile = vector_t<D_NOPE, T::W_N * T::W_K_NOPE / T::WARP_SIZE>;
  using s_tile = vector_t<D_ACC, T::W_M * T::W_N / T::WARP_SIZE>;
  using four = vector_t<u32_t, 4>;
  auto* q_slice = reinterpret_cast<vector_t<D_NOPE, T::W_M * T::W_K_NOPE / T::WARP_SIZE>*>(&v_q);
  auto* qr_slice = reinterpret_cast<vector_t<D_ROPE, T::W_M * T::W_K_ROPE / T::WARP_SIZE>*>(&v_qr);
  using p_t = typename decltype(mma_pv)::vtype_a;
  static_assert(sizeof(p_t) == 16);
  auto word = [&](char* at) { return reinterpret_cast<OPUS_LDS_ADDR float*>(reinterpret_cast<__UINTPTR_TYPE__>(at)) + lane; };
  auto quad = [&](char* at) { return reinterpret_cast<OPUS_LDS_ADDR four*>(reinterpret_cast<__UINTPTR_TYPE__>(at)) + lane; };
  // the last tiles rescale whatever the maximum does, those before only past 2^8: as the pipeline above, whose bytes these are
  const int lazy = n - 3 - (n % 2 == 0);

  auto dequantize = [&](int t, auto& codes, auto& v_scale) {
    auto s_v = make_smem(reinterpret_cast<D_ROPE*>(values + (t & 1) * R::V));
    const u32_t e8m0 = (reinterpret_cast<vector_t<u32_t, T::GEMM0_E_N>&>(v_scale)[wave % T::GEMM0_E_N] >> (wave / T::GEMM0_E_N * 8)) & 0xFFu;
    const float scale = bits_as<float>(e8m0 << 23);
    constexpr index_t len = vector_traits<decltype(codes)>::size();
    vector_t<D_ROPE, len> wide;
    auto& words = reinterpret_cast<vector_t<u32_t, len / 4>&>(codes);
    auto* pairs = reinterpret_cast<vector_t<D_ROPE, 2>*>(&wide);
    static_for<len / 4>([&](auto d) {
      pairs[d.value * 2 + 0] = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(words[d.value], scale, false);
      pairs[d.value * 2 + 1] = __builtin_amdgcn_cvt_scalef32_pk_bf16_fp8(words[d.value], scale, true);
    });
    store<T::VEC_KV_ROPE>(s_v, wide, u_sv_dequant);
  };

  auto scores = [&](int t, auto& v_scale) {
    char* k = lds + t % DEPTH * R::K;
    auto s_k = make_smem(reinterpret_cast<D_NOPE*>(k));
    auto s_kr = make_smem(reinterpret_cast<D_ROPE*>(k + T::smem_k_nope_bytes));
    auto& scale_k = reinterpret_cast<vector_t<int, T::GEMM0_E_N>&>(v_scale);
    vector_t<D_NOPE, T::GEMM0_E_N * T::W_N * T::W_K_NOPE / T::WARP_SIZE> v_k[4];
    vector_t<D_ROPE, T::GEMM0_E_N * T::W_N * T::W_K_ROPE / T::WARP_SIZE> v_kr[2];
    static_for<4>([&](auto e) { v_k[e.value] = load<T::VEC_KV_NOPE>(s_k, u_rk_nope + number<e.value * T::smem_n_rpt * (T::smem_linear_wave_nope + T::smem_padding_32B_nope)>{}); });
    static_for<2>([&](auto e) { v_kr[e.value] = load<T::VEC_KV_ROPE>(s_kr, u_rk_rope + number<e.value * T::SLICE_D>{}); });
    auto codes = load<T::VEC_KV_NOPE>(s_k, u_rv_dequant);
    __builtin_amdgcn_sched_barrier(0);
    dequantize(t, codes, v_scale);
    typename decltype(mma_rope)::vtype_c v_s;
    clear(v_s);
    auto* s2 = reinterpret_cast<s_tile*>(&v_s);
    static_for<4>([&](auto e) {
      auto* k2 = reinterpret_cast<k_tile*>(&v_k[e.value]);
      s2[0] = mfma_nope(k2[0], q_slice[e.value], s2[0], scale_k[0], scale_q, e, e);
      s2[1] = mfma_nope(k2[1], q_slice[e.value], s2[1], scale_k[1], scale_q, e, e);
    });
    v_s = mma_rope(qr_slice[0], v_kr[0], v_s);
    v_s = mma_rope(qr_slice[1], v_kr[1], v_s);
    constexpr index_t len = vector_traits<decltype(v_s)>::size();
    D_ACC rescale;
    if (t == n - 1 && n * T::KV_TILE_SIZE > keys) attn_mask_kv_tail<T>(v_s, keys, t, bits_as<u32_t>(-numeric_limits<D_ACC>::infinity()));
    // Where the pipeline's bytes come from one rounding of a product and a sum, and where from two, is what its compiler chose: written out here, so
    // that no branch changes it. Three tiles and more: score * scale - maximum in one, sum * rescale + a tile's sum in one at
    // the last tiles, which always rescale, in two before them. One or two tiles (another loop there): score * scale and the maximum in two.
    {
#pragma clang fp contract(off)
      const bool few = n <= 2;
      decltype(v_s) scaled = v_s;
      static_for<len>([&](auto i) {
#pragma clang fp contract(off)
        scaled[i.value] = v_s[i.value] * temperature_scale;
      });
      D_ACC top = attn_row_max<T>(scaled);
      rescale = 1.0f;
      const bool keep = t > 0 && t <= lazy && __builtin_amdgcn_ballot_w64((top - m_row) <= 8.0f) == __builtin_amdgcn_read_exec();
      if (!keep) {
        top = max(m_row, top);
        if (t > 0) rescale = __builtin_amdgcn_exp2f(m_row - top);
        m_row = top;
      }
      static_for<len>([&](auto i) {
#pragma clang fp contract(off)
        v_s[i.value] = few ? scaled[i.value] - m_row : __builtin_fmaf(v_s[i.value], temperature_scale, -m_row);
      });
      attn_exp2_slice<T, 0, len>(v_s);
      const float sum = attn_row_sum<T>(v_s);
      const float twice = l_row * rescale;
      l_row = t > lazy ? __builtin_fmaf(l_row, rescale, sum) : twice + sum;  // t > lazy: every tile of a row of one or two
    }
    const p_t v_p = cast<D_ROPE>(v_s);
    char* to = shared + (t & 1) * R::P;
    *quad(to) = __builtin_bit_cast(four, v_p);
    *word(to + 1024) = rescale;
    if (t == n - 1) *word(to + 1280) = l_row > 0.0f ? 1.0f / l_row : 0.0f;
  };

  auto columns = [&](int t) {
    char* from = shared + (t & 1) * R::P;
    auto s_v = make_smem(reinterpret_cast<D_ROPE*>(values + (t & 1) * R::V + column * sizeof(D_ROPE)));
    const float rescale = *word(from + 1024);
    const p_t v_p = __builtin_bit_cast(p_t, four(*quad(from)));
    if (__builtin_amdgcn_ballot_w64(rescale != 1.0f)) scale_output_tile<T>(v_o, rescale);
    typename decltype(mma_pv)::vtype_b v_v[3];
    __builtin_amdgcn_sched_barrier(0);
    static_for<3>([&](auto i) { v_v[i.value] = tr_load<T::VEC_TR_V>(s_v, u_rv + number<i.value * T::SLICE_D>{}); });
    static_for<SLICES>([&](auto i) {
      constexpr int behind = SLICES - 1 - i.value < 2 ? SLICES - 1 - i.value : 2;  // slices asked for after this one
      s_waitcnt_lgkmcnt(number<behind * T::v_ds_read_insts>{});
      __builtin_amdgcn_sched_barrier(0);
      o_slice[i.value] = mma_pv(v_p, v_v[i.value % 3], o_slice[i.value]);
      if constexpr (i.value + 3 < SLICES) v_v[i.value % 3] = tr_load<T::VEC_TR_V>(s_v, u_rv + number<(i.value + 3) * T::SLICE_D>{});
      __builtin_amdgcn_sched_barrier(0);
    });
  };

  if constexpr (SCORES) __builtin_amdgcn_s_setprio(1);
  for (int t = 0; t < n; ++t) {  // tile t: scores, softmax, V to bf16; tile t - 1: p V
    if (t > 0 && t + DEPTH - 1 < n) ask(t + DEPTH - 1, (t - 1) % DEPTH);
    auto s_scale = make_smem(reinterpret_cast<D_NOPE*>(scales + t % DEPTH * R::S));
    auto v_scale = load_k_mxscl_from_fp32(s_scale, u_rk_mxscl);
    if constexpr (SCORES) {
      scores(t, v_scale);
    } else {
      auto s_k = make_smem(reinterpret_cast<D_NOPE*>(lds + t % DEPTH * R::K));
      auto codes = load<T::VEC_KV_NOPE>(s_k, u_rv_dequant);
      dequantize(t, codes, v_scale);
    }
    if constexpr (COLUMNS) if (t > 0) columns(t - 1);
    if (t + 1 < n) wait_for(min(t + DEPTH - 1, n - 1) - (t + 1));
    meet();
  }
  if constexpr (SCORES) __builtin_amdgcn_s_setprio(0);

  if constexpr (COLUMNS) {
    if (n > 0) {
      columns(n - 1);
      scale_output_tile<T>(v_o, *word(shared + (n - 1 & 1) * R::P + 1280));
      pin_output_tile(v_o);
    } else {
      clear(v_o);
    }
    auto g_o = make_gmem(reinterpret_cast<typename T::D_OUT*>(kargs.out) + row * kargs.stride_o_b + head * T::D_NOPE_SIZE + column, (T::Q_TILE_SIZE * T::D_NOPE_SIZE - column) * sizeof(typename T::D_OUT));
    constexpr auto shape = opus::make_tuple(number<T::GEMM1_E_M>{}, number<T::W_M>{}, number<T::D_NOPE_SIZE / PARTS / T::W_N>{}, number<T::W_M * T::W_N / T::WARP_SIZE / T::VEC_O>{}, number<T::WARP_SIZE / T::W_M>{}, number<T::VEC_O>{});
    constexpr auto dim = opus::make_tuple(opus::make_tuple(y_dim{}, p_dim{}), opus::make_tuple(y_dim{}, y_dim{}, p_dim{}, y_dim{}));
    auto u_o = make_layout(shape, unfold_x_stride(dim, shape, opus::tuple{number<T::D_NOPE_SIZE>{}, 1_I}), unfold_p_coord(dim, opus::tuple{lane % T::W_M, lane / T::W_M}));
    store<T::VEC_O>(g_o, cast<typename T::D_OUT>(v_o), u_o);
  }
  if constexpr (SCORES) {
    if (lane < T::W_M) {
      constexpr float ln2 = 0.69314718055994531f;
      reinterpret_cast<float*>(kargs.lse)[static_cast<int64_t>(row) * kargs.H + head + lane] = l_row > 0.0f ? (m_row + log2f(l_row)) * ln2 : -__builtin_inff();
    }
  }
  s_waitcnt_vmcnt(0_I);
}

template <class Traits, int TILES>
__global__ __launch_bounds__(Traits::BLOCK_SIZE, 2) void roles_kernel(Kargs kargs) {
  using T = opus::remove_cvref_t<Traits>;
  using R = Ring<T, TILES>;
  __shared__ __align__(16) char lds[R::LDS_BYTES > R::OLD_BYTES ? R::LDS_BYTES : R::OLD_BYTES];
  constexpr float LOG2_E = 1.44269504089f;
  const int block = opus::block_id_x();
  const int row = block / kargs.groups, group = block % kargs.groups;
  const int wave = __builtin_amdgcn_readfirstlane(opus::thread_id_x() / T::WARP_SIZE);
  if (kargs.topk_length[row] > kMost * T::KV_TILE_SIZE) {
    mla_decode_one_work<Traits>(kargs, row, group, lds, lds + 4 * T::smem_kv_bytes(), kargs.softmax_scale * LOG2_E);
  } else if (wave < TILES) {
    ring<T, TILES, kScores>(kargs, row, group, wave, lds, kargs.softmax_scale * LOG2_E);
  } else if (R::part_of(wave) >= 0) {
    ring<T, TILES, kColumns>(kargs, row, group, wave, lds, kargs.softmax_scale * LOG2_E);
  } else {
    ring<T, TILES, kLoads>(kargs, row, group, wave, lds, kargs.softmax_scale * LOG2_E);
  }
}

// ---- host

void attend_roles(
    const at::Tensor& q_nope, const at::Tensor& q_rope, const at::Tensor& kv, const at::Tensor& slots, const at::Tensor& lens,
    const at::Tensor& out, const at::Tensor& lse, double sm_scale, int64_t groups) {
  const Kargs k = make_kargs(q_nope, q_rope, kv, slots, lens, out, lse, sm_scale, groups);
  const int64_t blocks = q_nope.size(0) * groups, tiles = q_nope.size(1) / groups / Traits::Q_TILE_SIZE;
  TORCH_CHECK(tiles <= 3, groups, " blocks a row leave ", tiles, " tiles of 16 heads a block, at most 3");
  if (tiles == 1) launch(roles_kernel<Traits, 1>, blocks, Traits::BLOCK_SIZE, k);
  else if (tiles == 2) launch(roles_kernel<Traits, 2>, blocks, Traits::BLOCK_SIZE, k);
  else launch(roles_kernel<Traits, 3>, blocks, Traits::BLOCK_SIZE, k);
}

}  // namespace attention
}  // namespace dcp8

DCP8_LIBRARY(TORCH_EXTENSION_NAME, m) {
  m.def("attend_roles", dcp8::attention::attend_roles);
}
