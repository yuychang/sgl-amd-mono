// SPDX-License-Identifier: Apache-2.0
// The front of a Kimi-K3.1 DSA layer's decode step under DCP8, up to 32 rows: q_b and w_kc beside the index's
// top-2048 (topk.h), in one launch.
//
// Of the normed q's projections only wq_b, the index query, feeds the index. SGLang runs q @ [q_b | wq_b] as one GEMM
// ahead of the index and q_b[..., :128] @ w_kc after it. Here a first launch runs wq_b alone; the scores are SGLang's;
// a second runs the rest on the compute units its select leaves idle. `stages` says what a launch does:
//
//   kWq     q @ wq_b, on every block                  kIndex  topk.hip's rows, on blocks [0, index_ctas)
//   kQb     q @ q_b, on blocks [index_ctas, grid)     kWkc    each head's q[..., :128] @ w_kc, behind its q_b
//
// The select gets a block a row and chunk, up to kMaxIndexBlocks: a server's logits are as wide as its longest
// context, eight chunks a row, and 32 rows would leave q_b no block. Past that a block takes several chunks, which
// gather_block runs before it waits for anything. Most are empty: a row is chunked past 32K local keys only.
//
// Bytes: AITER's band-stream GEMM sums a column over K in one FP32 chain of 32-wide MFMAs that starts at an offset of
// its workgroup's. A chain here starts at the same offset (chain_start), so the outputs are equal bit for bit; w_kc's
// chain is that of SGLang's dsa_bmm96_hip.
//
// A block's waves share a column group's weights: each wave loads 96 of the 1536 K into registers, groups ahead of
// their use, and stages them in LDS, where one wave runs the whole chain. Only the select's blocks wait for peers.
#include <torch/library.h>

#include "ahead.h"

namespace dcp8 {
namespace front {

using namespace topk;

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using bf16x4 = __bf16 __attribute__((ext_vector_type(4)));
using fp32x4 = float __attribute__((ext_vector_type(4)));

enum Stage : int { kWq = 1, kQb = 2, kWkc = 4, kIndex = 8 };

inline constexpr int kBlocks = 256;
inline constexpr int kMaxFrontRows = 32;     // the LDS of a q_b block holds x of two 16-row tiles
inline constexpr int kMaxIndexBlocks = 128;  // at least a row each, so a block waits for one row's peers only
static_assert(kMaxFrontRows <= kMaxIndexBlocks && kMaxIndexBlocks < kBlocks);
inline constexpr int kHeads = 96;
inline constexpr int kDimK = 1536;
inline constexpr int kDimQb = kHeads * 192;
inline constexpr int kDimWq = 32 * 128;
inline constexpr int kDimN = kDimQb + kDimWq;
inline constexpr int kNope = 128;
inline constexpr int kAbsorbed = 512;

inline constexpr int kGroupCols = 16;  // columns of one MFMA
inline constexpr int kOps = kDimK / 32;
inline constexpr int kWaveOps = kOps / kWaves;
inline constexpr int kWqGroup = kDimQb / kGroupCols;
static_assert(kDimWq / kGroupCols == kBlocks, "one wq_b group a block");

// A unit is eight column groups of one block: a head's 128 NoPE columns, or the 64 others of two heads.
inline constexpr int kUnitGroups = 8;
inline constexpr int kUnits = kHeads + kHeads / 2;

struct Proj {
  const __hip_bfloat16* __restrict__ x;    // [rows, 1536]
  const __hip_bfloat16* __restrict__ w;    // [22528, 1536] in MFMA operand tiles (host.py's tile_weight)
  const bf16x8* __restrict__ w_kc;         // [96][32 column groups][4 operands][64 lanes]
  __hip_bfloat16* __restrict__ out;        // [rows, 22528]
  __hip_bfloat16* __restrict__ absorbed;   // [rows, 96, 512]
  int32_t rows;
};

template <int kMT>
struct ProjSmem {
  static constexpr int kPer = kMT == 1 ? 2 : 1;  // column groups staged at a time
  bf16x8 x[kOps][kMT][64];
  bf16x8 w[kOps][kPer][64];
  bf16x8 nope[kNope / 32][kMT][64];
};

template <int kMT>
union BlockSmem {
  LocalSmem<kLocalPer> index;
  ProjSmem<kMT> proj;
};

// AITER's band-stream layout of N = 22528 over 256 workgroups, its K stagger at up to 32 rows: workgroup i
// owns columns [64 i, 64 i + 64) and one 24-column strip behind column 16384.
inline constexpr int kBandMainGroups = 256 * 64 / kGroupCols;
inline constexpr int kBandStagger = 3;
inline constexpr int kBandStepOps = 4;

DCP8_DEVICE int workgroup_start(int i) {
  return i * kBandStagger % (kOps / kBandStepOps) * kBandStepOps;
}

// First K operand of the sum of a group's columns [0, 8) (half 0) or [8, 16) (half 1).
DCP8_DEVICE int chain_start(int group, int half) {
  if (group < kBandMainGroups) return workgroup_start(group / (64 / kGroupCols));
  // two strips span three groups, the middle one half and half
  const int g = group - kBandMainGroups, in = g % 3;
  const int strip = g / 3 * 2 + (in == 2 || (in == 1 && half == 1));
  return workgroup_start(strip % 32 * 8 + strip / 32);
}

// Column group g of unit u.
DCP8_DEVICE int unit_group(int u, int g) {
  constexpr int kHeadGroups = 192 / kGroupCols, kNopeGroups = kNope / kGroupCols;
  if (u < kHeads) return u * kHeadGroups + g;
  const int h = (u - kHeads) * 2 + g / 4;
  return h * kHeadGroups + kNopeGroups + g % 4;
}

DCP8_DEVICE bf16x4 round_bf16(const fp32x4& v) {
  return __builtin_convertvector(v, bf16x4);
}

// x @ w^T for kGroups column groups on one block. With absorb_head >= 0 they are that head's NoPE columns,
// which then go through its w_kc. load_x: x is not in this block's LDS yet.
template <int kMT, int kGroups, class GroupOf>
DCP8_DEVICE void project(const Proj& b, ProjSmem<kMT>& sm, bool load_x, int absorb_head, GroupOf group_of) {
  constexpr int kPer = ProjSmem<kMT>::kPer;
  constexpr int kWindow = kGroups < 4 ? kGroups : 4;
  const int tid = row_thread();
  const int wave = tid >> 6, lane = tid & 63, r16 = lane & 15, k4 = lane >> 4;

  constexpr int kOpStride = 64 * 8;
  const uint32_t at = wave * kWaveOps * kOpStride + lane * 8;
  const auto load = [&](bf16x8(&v)[kWaveOps], int g) {
    const __hip_bfloat16* p = b.w + static_cast<int64_t>(group_of(g)) * (kGroupCols * kDimK) + at;
#pragma unroll
    for (int i = 0; i < kWaveOps; ++i)
      v[i] = __builtin_nontemporal_load(reinterpret_cast<const bf16x8*>(p + i * kOpStride));
  };
  bf16x8 w[kWindow][kWaveOps];
#pragma unroll
  for (int g = 0; g < kWindow; ++g)
    load(w[g], g);

  if (load_x) {
    bf16x8 x[kMT][kWaveOps];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
      const int m = min(mt * 16 + r16, b.rows - 1);  // a lane past the rows re-reads the last: never stored
      const __hip_bfloat16* p = b.x + m * kDimK + wave * kWaveOps * 32 + k4 * 8;
#pragma unroll
      for (int i = 0; i < kWaveOps; ++i)
        x[mt][i] = *reinterpret_cast<const bf16x8*>(p + i * 32);
    }
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt)
#pragma unroll
      for (int i = 0; i < kWaveOps; ++i)
        sm.x[wave * kWaveOps + i][mt][lane] = x[mt][i];
  }

  constexpr int kWkcGroups = kAbsorbed / kGroupCols / kWaves, kWkcOps = kNope / 32;
  bf16x8 v[kWkcGroups][kWkcOps];
  const int staged = wave % kPer, half = wave / kPer % 2, mt = wave / (2 * kPer);
#pragma unroll
  for (int g0 = 0; g0 < kGroups; g0 += kPer) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      if (g0 + j < kGroups) {
#pragma unroll
        for (int i = 0; i < kWaveOps; ++i)
          sm.w[wave * kWaveOps + i][j][lane] = w[(g0 + j) % kWindow][i];
        if (g0 + j + kWindow < kGroups) load(w[(g0 + j) % kWindow], g0 + j + kWindow);
      }
    }
    if (g0 + kPer >= kGroups && absorb_head >= 0) {
#pragma unroll
      for (int n = 0; n < kWkcGroups; ++n) {
        const bf16x8* p = b.w_kc + ((absorb_head * kWaves + wave) * kWkcGroups + n) * kWkcOps * 64 + lane;
#pragma unroll
        for (int o = 0; o < kWkcOps; ++o)
          v[n][o] = __builtin_nontemporal_load(p + o * 64);
      }
    }
    lds_barrier();
    if (mt < kMT && g0 + staged < kGroups) {
      const int g = g0 + staged, group = group_of(g);
      const int first = chain_start(group, 0), second = chain_start(group, 1);
      const bool whole = first == second;
      if (half == 0 || !whole) {
        int o = half == 0 ? first : second;
        fp32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
        bf16x8 cw[2][kBandStepOps], cx[2][kBandStepOps];
        const auto fetch = [&](int to, int at_op) {
#pragma unroll
          for (int i = 0; i < kBandStepOps; ++i) {
            cw[to][i] = sm.w[at_op + i][staged][lane];
            cx[to][i] = sm.x[at_op + i][mt][lane];
          }
        };
        fetch(0, o);
#pragma unroll
        for (int s = 0; s < kOps / kBandStepOps; ++s) {
          o = o + kBandStepOps == kOps ? 0 : o + kBandStepOps;
          if (s + 1 < kOps / kBandStepOps) fetch((s + 1) & 1, o);
#pragma unroll
          for (int i = 0; i < kBandStepOps; ++i)
            acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(cw[s & 1][i], cx[s & 1][i], acc, 0, 0, 0);
        }
        const int m = mt * 16 + r16;
        if (m < b.rows && (whole || (k4 >> 1) == half)) {
          const bf16x4 y = round_bf16(acc);
          *reinterpret_cast<bf16x4*>(b.out + static_cast<int64_t>(m) * kDimN + group * kGroupCols + k4 * 4) = y;
          if (absorb_head >= 0) {
            // column c = 16 g + 4 k4 + i of the head is K of w_kc: operand c / 32, lane group c % 32 / 8
            bf16x8& to = sm.nope[g >> 1][mt][((g & 1) * 2 + (k4 >> 1)) * 16 + r16];
            reinterpret_cast<bf16x4*>(&to)[k4 & 1] = y;
          }
        }
      }
    }
    lds_barrier();
  }

  if (absorb_head >= 0) {
#pragma unroll
    for (int t = 0; t < kMT; ++t) {
      const int m = t * 16 + r16;
#pragma unroll
      for (int n = 0; n < kWkcGroups; ++n) {
        fp32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int o = 0; o < kWkcOps; ++o)
          acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(v[n][o], sm.nope[o][t][lane], acc, 0, 0, 0);
        if (m < b.rows) {
          const int col = (wave * kWkcGroups + n) * kGroupCols + k4 * 4;
          *reinterpret_cast<bf16x4*>(
              b.absorbed + (static_cast<int64_t>(m) * kHeads + absorb_head) * kAbsorbed + col) = round_bf16(acc);
        }
      }
    }
  }
}

// kAhead: the select of ahead.h
template <int kMT, bool kAhead>
__global__ __launch_bounds__(kThreads) void front_kernel(
    const Params p, const LocalParams q, const Proj b, const int index_ctas, const int stages) {
  __shared__ BlockSmem<kMT> lds;
  const int block = static_cast<int>(blockIdx.x), grid = static_cast<int>(gridDim.x);
  if (stages & kWq) {
    project<kMT, 1>(b, lds.proj, true, -1, [&](int) { return kWqGroup + block; });
  }
  if (block < index_ctas) {
    if (stages & kIndex) {
      lds_barrier();
      if constexpr (kAhead) {
        gather_block_ahead(p, q, block, index_ctas, lds.index);
      } else {
        gather_block(p, q, block, index_ctas, lds.index);
      }
    }
    return;
  }
  if (stages & kQb) {
    bool load_x = !(stages & kWq);
    for (int u = block - index_ctas; u < kUnits; u += grid - index_ctas) {
      const int head = (stages & kWkc) && u < kHeads ? u : -1;
      project<kMT, kUnitGroups>(b, lds.proj, load_x, head, [&](int g) { return unit_group(u, g); });
      load_x = false;
    }
  }
}

// ---- host

// Whether the current stream has the compute units: blocks of the select wait, so the whole grid must be resident.
bool fits() {
  return resident_grid(kBlocks) == kBlocks;
}

int32_t check_operands(std::initializer_list<const at::Tensor*> operands) {
  const int64_t rows = (*operands.begin())->size(0);
  TORCH_CHECK(rows >= 1 && rows <= kMaxFrontRows, "rows ", rows, " out of [1, ", kMaxFrontRows, "]");
  TORCH_CHECK(fits(), "the stream has fewer than ", kBlocks, " compute units");
  for (const at::Tensor* t : operands) expect_aligned(*t, "an operand");
  return static_cast<int32_t>(rows);
}

template <bool kAhead>
void go(const Params& p, const LocalParams& q, const Proj& b, int index_ctas, int stages) {
  const auto kernel = b.rows <= 16 ? front_kernel<1, kAhead> : front_kernel<2, kAhead>;
  launch(kernel, kBlocks, kThreads, p, q, b, index_ctas, stages);
}

// x @ wq_b into projected[:, kDimQb:], ahead of the index's scores. x: [rows, 1536], weight: [22528, 1536] tiled,
// projected: [rows, 22528].
void query(const at::Tensor& x, const at::Tensor& weight, const at::Tensor& projected) {
  const int64_t rows = x.size(0);
  expect(x, at::kBFloat16, {rows, kDimK}, "x");
  expect(weight, at::kBFloat16, {kDimN, kDimK}, "weight");
  expect(projected, at::kBFloat16, {rows, kDimN}, "projected");
  Proj b{};
  b.rows = check_operands({&x, &weight, &projected});
  b.x = static_cast<const __hip_bfloat16*>(x.data_ptr());
  b.w = static_cast<const __hip_bfloat16*>(weight.data_ptr());
  b.out = static_cast<__hip_bfloat16*>(projected.data_ptr());
  go<false>(Params{}, LocalParams{}, b, 0, kWq);
}

// launch_of's arguments, then query's, whose projected[:, :kDimQb] this fills, and w_kc: [96, 32, 4, 4, 16, 8] tiled,
// absorbed: [rows, 96, 512].
template <bool kAhead>
void select(
    const at::Tensor& logits, const at::Tensor& local_lens, const at::Tensor& chunk_scores,
    const at::Tensor& chunk_positions, const at::Tensor& chunk_flags, int64_t min_chunks, const at::Tensor& global_lens,
    const at::Tensor& page_table, const at::Tensor& out, const at::Tensor& out_len, const at::Tensor& data,
    const at::Tensor& flags, const at::Tensor& state, int64_t span, int64_t rank, const at::Tensor& x,
    const at::Tensor& weight, const at::Tensor& projected, const at::Tensor& w_kc, const at::Tensor& absorbed) {
  const Launch l = launch_of(
      logits, local_lens, chunk_scores, chunk_positions, chunk_flags, min_chunks, global_lens, page_table, out, out_len,
      data, flags, state, span, rank);
  const int64_t rows = out.size(0);
  expect(x, at::kBFloat16, {rows, kDimK}, "x");
  expect(weight, at::kBFloat16, {kDimN, kDimK}, "weight");
  expect(projected, at::kBFloat16, {rows, kDimN}, "projected");
  expect(w_kc, at::kBFloat16, {kHeads, kAbsorbed / kGroupCols, kNope / 32, 4, 16, 8}, "w_kc");
  expect(absorbed, at::kBFloat16, {rows, kHeads, kAbsorbed}, "absorbed");
  Proj b{};
  b.rows = check_operands({&x, &weight, &projected, &w_kc, &absorbed});
  b.x = static_cast<const __hip_bfloat16*>(x.data_ptr());
  b.w = static_cast<const __hip_bfloat16*>(weight.data_ptr());
  b.w_kc = static_cast<const bf16x8*>(w_kc.data_ptr());
  b.out = static_cast<__hip_bfloat16*>(projected.data_ptr());
  b.absorbed = static_cast<__hip_bfloat16*>(absorbed.data_ptr());
  go<kAhead>(
      l.params, l.local, b, static_cast<int>(std::min<int64_t>(l.tasks, kMaxIndexBlocks)), kQb | kWkc | kIndex);
}

}  // namespace front
}  // namespace dcp8

DCP8_LIBRARY(TORCH_EXTENSION_NAME, m) {
  m.def("front_fits", dcp8::front::fits);
  m.def("front_query", dcp8::front::query);
  m.def("front_select", dcp8::front::select<false>);
  m.def("front_select_ahead", dcp8::front::select<true>);
}
