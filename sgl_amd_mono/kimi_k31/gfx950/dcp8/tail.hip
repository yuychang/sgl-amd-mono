// SPDX-License-Identifier: Apache-2.0
// DCP8 V projection, exchange and LSE combine of an MLA decode step in one launch (wave64, gfx950).
//
// The bytes of SGLang's three steps: the V projection (dsa_bmm96_hip.cuh's wvc_splitk4_kernel up to 24 rows,
// torch.bmm's GEMM past them), dcp_a2a_hip.cuh's all-to-all and its LSE combine with the output gate.
//   1. Two blocks a head project [M, 512] @ [512, 128], half of the columns each, and store the result in the
//      head owner's uncached inbox (the own rank included).
//   2. When its stores are acknowledged, a block raises its flag at the owner. No barrier before the exchange.
//   3. The last blocks each wait for one local head's flags from every rank, weight its partials by their
//      LSE, sum and gate them.
// Every inbox access is at system scope. A nontemporal or plain load may keep hitting an old copy in the
// compute unit's L1, and a release or acquire fence would write back or invalidate the whole L2.
// A block waits only after it has pushed, and the waiting blocks have the highest indices: they are
// dispatched last, so the projections never wait for a free compute unit behind them.
#include <torch/library.h>

#include "device.h"

namespace dcp8 {
namespace tail {

using bf16x8 = __bf16 __attribute__((ext_vector_type(8)));
using fp32x4 = float __attribute__((ext_vector_type(4)));

inline constexpr int kWave = 64;
inline constexpr int kHeads = 96;
inline constexpr int kLocalHeads = kHeads / kWorld;
inline constexpr int kIn = 512;
inline constexpr int kDim = 128;
inline constexpr int kKTiles = kIn / 32;                 // MFMA steps over K
inline constexpr int kHalves = 2;                        // blocks a head
inline constexpr int kColTiles = kDim / 16;              // 16-column MFMA tiles a head
inline constexpr int kBlockTiles = kColTiles / kHalves;  // of them in one block
inline constexpr int kWaves = 16;
inline constexpr int kThreads = kWaves * kWave;
inline constexpr int kBlocks = kHeads * kHalves;
inline constexpr int kMaxRows = 96;
inline constexpr int kMaxWideRows = 144;                 // of a launch on the second, larger inbox
inline constexpr int kMaxSplitKRows = 32;                // rows of a projection split over K
inline constexpr int kVals = 4;                          // elements a lane sends and combines, 8 bytes
inline constexpr int kRowLanes = kDim / kVals;
inline constexpr int kFlags = kWorld * kHalves;          // a head's
inline constexpr int kRowGroups = 5;                     // waiting blocks a local head
inline constexpr int kCombineBlocks = kLocalHeads * kRowGroups;

static_assert(kBlockTiles * 4 == kWaves && kRowLanes * 2 == kWave);
static_assert((kMaxWideRows + kRowGroups - 1) / kRowGroups * kRowLanes <= kThreads);

// A rank's inbox, a half for each launch parity: a rank one launch ahead writes the other half, and it
// cannot be two ahead because its own launch waits for every rank. That holds for launches of one kRows: launches
// of another have their own inbox and epochs, or the two layouts' halves would overlap.
template <int kRows>
struct Inbox {
  // a wave's stores to [row][lane group] of its column tile are one contiguous run
  uint64_t data[2][kLocalHeads][kWorld][kColTiles][kRows][16 / kVals];
  uint32_t lse[2][kLocalHeads][kWorld][kRows];
  uint32_t flags[kLocalHeads][kFlags];  // [src rank * kHalves + half]
};

template <int kRows>
struct Params {
  const __hip_bfloat16* __restrict__ a;        // [M, kHeads, kIn]
  const __hip_bfloat16* __restrict__ w_tiled;  // [kHeads, kColTiles, kKTiles, 4, 16, 8]
  const float* __restrict__ lse;               // [M, kHeads]
  uint2* __restrict__ out;                     // [M, kLocalHeads, kRowLanes]
  const uint2* __restrict__ gate;              // optional [M, kLocalHeads * kRowLanes], rows gate_stride apart
  int64_t gate_stride;
  Inbox<kRows>* inbox[kWorld];
  int32_t* __restrict__ epochs;  // [kBlocks], rank-local
  int64_t stride_a_m;
  int64_t stride_a_h;
  int32_t m;
  int32_t rank;
  bool base_e;
};

template <class T>
DCP8_DEVICE void store_sys(T* dst, T v) {
  __hip_atomic_store(dst, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

template <class T>
DCP8_DEVICE T load_sys(const T* src) {
  return __hip_atomic_load(src, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

// Waits for the acknowledgement of the wave's stores.
DCP8_DEVICE void wait_stores() {
  asm volatile("" ::: "memory");
  __builtin_amdgcn_s_waitcnt(0x0f70);  // vmcnt(0), other counters untouched
  asm volatile("" ::: "memory");
}

// Workgroup barrier for LDS only. __syncthreads() also waits for the acknowledgements of the wave's remote stores,
// which take microseconds.
DCP8_DEVICE void lds_barrier() {
  asm volatile("" ::: "memory");
  __builtin_amdgcn_s_waitcnt(0xc07f);  // lgkmcnt(0), other counters untouched
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// ---- projection

// The K pieces' accumulators.
template <int kSplitK>
struct Lds {
  float acc[kSplitK > 1 ? kWaves : 1][kMaxSplitKRows / 16][kWave][4];
};

// Four bf16 columns a lane of a 16-row tile, to the head owner's inbox.
template <int kRows>
DCP8_DEVICE void
push_tile(const Params<kRows>& p, Inbox<kRows>& box, int parity, int hl, int nb, int mt, const float v[4]) {
  const int lane = threadIdx.x % kWave;
  const int row = mt * 16 + (lane & 15);
  if (row >= p.m) return;
  uint64_t word = 0;
#pragma unroll
  for (int r = 0; r < 4; ++r) {
    const __hip_bfloat16 b = __float2bfloat16(v[r]);
    word |= static_cast<uint64_t>(reinterpret_cast<const uint16_t&>(b)) << (16 * r);
  }
  store_sys(&box.data[parity][hl][p.rank][nb][row][lane >> 4], word);
}

// Column half `half` of head h for every row, kMine row tiles a wave when K is not split.
template <int kSplitK, int kMine, int kRows>
DCP8_DEVICE void project_and_push(const Params<kRows>& p, int h, int half, int parity, Lds<kSplitK>& lds) {
  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int nb = half * kBlockTiles + wave / 4;
  const int r16 = lane & 15;
  const int k_grp = lane >> 4;
  const int hl = h % kLocalHeads;
  const int tiles = (p.m + 15) / 16;
  Inbox<kRows>& box = *p.inbox[h / kLocalHeads];
  const bf16x8* w0 =
      reinterpret_cast<const bf16x8*>(p.w_tiled) + ((static_cast<int64_t>(h) * kColTiles + nb) * kKTiles) * 64 + lane;

  // eight elements of row m_idx at K tile k
  const auto load_a = [&](int m_idx, int k) {
    bf16x8 v = {0, 0, 0, 0, 0, 0, 0, 0};
    if (m_idx < p.m) {
      v = *reinterpret_cast<const bf16x8*>(p.a + m_idx * p.stride_a_m + h * p.stride_a_h + k * 32 + k_grp * 8);
    }
    return v;
  };

  if constexpr (kSplitK == 4) {
    const int piece = wave % 4;
    bf16x8 wk[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      wk[i] = w0[(piece * 4 + i) * 64];
    }
#pragma unroll
    for (int mt = 0; mt < kMaxSplitKRows / 16; ++mt) {
      if (mt >= tiles) break;
      fp32x4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
      bf16x8 a[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        a[i] = load_a(mt * 16 + r16, piece * 4 + i);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc = __builtin_amdgcn_mfma_f32_16x16x32_bf16(wk[i], a[i], acc, 0, 0, 0);
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        lds.acc[wave][mt][lane][r] = acc[r];
      }
    }
    lds_barrier();
    if (piece == 0) {
      for (int mt = 0; mt < tiles; ++mt) {
        float v[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          v[r] = lds.acc[wave][mt][lane][r] + lds.acc[wave + 1][mt][lane][r] + lds.acc[wave + 2][mt][lane][r] +
                 lds.acc[wave + 3][mt][lane][r];
        }
        push_tile(p, box, parity, hl, nb, mt, v);
      }
    }
  } else {
    static_assert(kSplitK == 1);
    // A wave's row tiles share its weights: one pass over K, each tile its own chain.
    // Sixteen waves leave each 128 VGPRs: a third tile's operands fit with half the K tiles in flight.
    constexpr int kChunk = kMine > 2 ? 4 : 8;
    const int first = wave % 4;
    if (first < tiles) {
      fp32x4 acc[kMine];
#pragma unroll
      for (int i = 0; i < kMine; ++i) {
        acc[i] = {0.0f, 0.0f, 0.0f, 0.0f};
      }
      for (int k = 0; k < kKTiles; k += kChunk) {
        bf16x8 wk[kChunk], a[kMine][kChunk];
#pragma unroll
        for (int j = 0; j < kChunk; ++j) {
          wk[j] = w0[(k + j) * 64];
#pragma unroll
          for (int i = 0; i < kMine; ++i) {
            a[i][j] = load_a((first + 4 * i) * 16 + r16, k + j);
          }
        }
#pragma unroll
        for (int i = 0; i < kMine; ++i) {
#pragma unroll
          for (int j = 0; j < kChunk; ++j) {
            acc[i] = __builtin_amdgcn_mfma_f32_16x16x32_bf16(wk[j], a[i][j], acc[i], 0, 0, 0);
          }
        }
      }
#pragma unroll
      for (int i = 0; i < kMine; ++i) {
        const float v[4] = {acc[i][0], acc[i][1], acc[i][2], acc[i][3]};
        push_tile(p, box, parity, hl, nb, first + 4 * i, v);
      }
    }
  }
  if (half == 0 && wave == 1) {
    for (int row = lane; row < p.m; row += kWave) {
      store_sys(&box.lse[parity][hl][p.rank][row], __float_as_uint(p.lse[static_cast<int64_t>(row) * kHeads + h]));
    }
  }
}

// ---- combine: dcp_a2a_lse_kernel's arithmetic, on four elements a lane

DCP8_DEVICE float sanitize_lse(float v) {
  return (isnan(v) || (isinf(v) && v > 0.0f)) ? -INFINITY : v;
}

DCP8_DEVICE uint16_t float_to_bf16_rne(float x) {
  const uint32_t u = __float_as_uint(x);
  if ((u & 0x7F800000u) == 0x7F800000u) {
    return (u & 0x007FFFFFu) ? static_cast<uint16_t>((u >> 16) | 0x0040u) : static_cast<uint16_t>(u >> 16);
  }
  const uint32_t bias = 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<uint16_t>((u + bias) >> 16);
}

DCP8_DEVICE void unpack_bf16x4(uint2 v, float out[4]) {
  out[0] = __uint_as_float(v.x << 16);
  out[1] = __uint_as_float(v.x & 0xFFFF0000u);
  out[2] = __uint_as_float(v.y << 16);
  out[3] = __uint_as_float(v.y & 0xFFFF0000u);
}

// bf16(sigmoid) of four gate elements.
DCP8_DEVICE void gate_sigmoid(uint2 gate, float sv[4]) {
  float g[4];
  unpack_bf16x4(gate, g);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float sig = 1.0f / (1.0f + expf(-g[k]));
    sv[k] = __uint_as_float(static_cast<uint32_t>(float_to_bf16_rne(sig)) << 16);
  }
}

// Weights exp(lse - max) over their sum, indexed by rank; the sum is in rank order.
DCP8_DEVICE void lse_weights(const float lse[kWorld], bool base_e, float weights[kWorld]) {
  float top = -INFINITY;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    top = fmaxf(top, lse[r]);
  }
  if (top == -INFINITY) {
    top = 0.0f;
  }
  float sum = 0.0f;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    const float centered = lse[r] - top;
    weights[r] = isfinite(lse[r]) ? (base_e ? expf(centered) : exp2f(centered)) : 0.0f;
    sum += weights[r];
  }
  const float inv = 1.0f / fmaxf(sum, 1.0f);
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    weights[r] *= inv;
  }
}


// Rows [row0, row0 + rows) of local head hl, two a wave, once every rank's blocks have pushed the head.
template <bool kHasGate, int kRows>
DCP8_DEVICE void combine_head(const Params<kRows>& p, int hl, int row0, int rows, uint32_t flag) {
  const int lane = threadIdx.x % kRowLanes;
  const int slot = threadIdx.x / kRowLanes;
  const int row = row0 + slot;
  const bool mine = slot < rows && row < p.m;
  const int64_t col = static_cast<int64_t>(hl) * kRowLanes + lane;
  float sv[4];
  if constexpr (kHasGate) {
    // read and evaluated here, while the partials are on their way
    if (mine) gate_sigmoid(p.gate[row * p.gate_stride + col], sv);
  }
  const int parity = static_cast<int>(flag & 1u);
  const Inbox<kRows>& box = *p.inbox[p.rank];
  if (threadIdx.x < kFlags) {
    // 100 MHz gfx950 wall clock: a peer that never arrives traps after 60 s instead of hanging
    constexpr uint64_t kWaitTimeoutTicks = 6000000000ULL;
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    uint32_t seen;
    while (static_cast<int32_t>((seen = load_sys(&box.flags[hl][threadIdx.x])) - flag) < 0) {
      if ((__builtin_amdgcn_s_memrealtime() - t0) > kWaitTimeoutTicks) {
        __builtin_trap();
      }
    }
  }
  lds_barrier();
  if (!mine) return;

  float lse[kWorld], weights[kWorld];
  uint64_t part[kWorld];
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    lse[r] = __uint_as_float(load_sys(&box.lse[parity][hl][r][row]));
  }
#pragma unroll
  for (int step = 0; step < kWorld; ++step) {
    part[step] = load_sys(&box.data[parity][hl][(p.rank + step) & (kWorld - 1)][lane >> 2][row][lane & 3]);
  }
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    lse[r] = sanitize_lse(lse[r]);
  }
  lse_weights(lse, p.base_e, weights);

  // In the order rank, rank + 1, ... A zero weight skips its partial, so a rank with no key may hold NaN; the
  // skip is a select, which keeps acc's bits and needs no branch.
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int step = 0; step < kWorld; ++step) {
    float w = weights[0];
#pragma unroll
    for (int r = 1; r < kWorld; ++r) {
      w = ((p.rank + step) & (kWorld - 1)) == r ? weights[r] : w;
    }
    float v[4];
    unpack_bf16x4(make_uint2(static_cast<uint32_t>(part[step]), static_cast<uint32_t>(part[step] >> 32)), v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float next = fmaf(v[k], w, acc[k]);
      acc[k] = w != 0.0f ? next : acc[k];
    }
  }
  uint32_t half_word[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    if constexpr (kHasGate) {
      acc[k] = __uint_as_float(static_cast<uint32_t>(float_to_bf16_rne(acc[k])) << 16) * sv[k];
    }
    half_word[k] = float_to_bf16_rne(acc[k]);
  }
  p.out[static_cast<int64_t>(row) * kLocalHeads * kRowLanes + col] =
      make_uint2(half_word[0] | (half_word[1] << 16), half_word[2] | (half_word[3] << 16));
}

template <int kSplitK, int kMine, int kRows, bool kHasGate>
__global__ __launch_bounds__(kThreads) void tail_kernel(const Params<kRows> p) {
  __shared__ Lds<kSplitK> lds;
  const int bid = blockIdx.x;
  const uint32_t flag = next_flag(p.epochs[bid]);
  const int parity = static_cast<int>(flag & 1u);

  const int h = bid / kHalves;
  const int half = bid % kHalves;
  if (h < kHeads) {
    project_and_push<kSplitK, kMine>(p, h, half, parity, lds);
    // Every store is acknowledged before the block's flag, and every flag is out before a wave of the block polls:
    // polling waves can keep another wave of their block from issuing its store.
    wait_stores();
    lds_barrier();
    if (threadIdx.x == 0) {
      store_sys(&p.inbox[h / kLocalHeads]->flags[h % kLocalHeads][p.rank * kHalves + half], flag);
    }
    lds_barrier();
  }

  const int c = bid - (kBlocks - kCombineBlocks);
  if (c >= 0) {
    const int rows = (p.m + kRowGroups - 1) / kRowGroups;
    combine_head<kHasGate>(p, c % kLocalHeads, (c / kLocalHeads) * rows, rows, flag);
  }
  if (threadIdx.x == 0) {
    p.epochs[bid] = static_cast<int32_t>(flag);
  }
}

// ---- host

// Of the inbox for launches of up to max_rows rows: kMaxRows or kMaxWideRows.
int64_t inbox_bytes(int64_t max_rows) {
  TORCH_CHECK(max_rows == kMaxRows || max_rows == kMaxWideRows, "no inbox for ", max_rows, " rows");
  return max_rows == kMaxRows ? sizeof(Inbox<kMaxRows>) : sizeof(Inbox<kMaxWideRows>);
}

struct Step {
  const at::Tensor &a, &w_tiled, &lse, &out;
  const c10::optional<at::Tensor>& gate;
  const at::Tensor &inboxes, &epochs;
  int64_t rank;
  bool base_e;
};

template <int kSplitK, int kMine, int kRows>
void launch_step(const Step& s) {
  Params<kRows> p{};
  p.a = static_cast<const __hip_bfloat16*>(s.a.data_ptr());
  p.w_tiled = static_cast<const __hip_bfloat16*>(s.w_tiled.data_ptr());
  p.lse = static_cast<const float*>(s.lse.data_ptr());
  p.out = static_cast<uint2*>(s.out.data_ptr());
  p.gate = s.gate ? static_cast<const uint2*>(s.gate->data_ptr()) : nullptr;
  p.gate_stride = s.gate ? s.gate->stride(0) / kVals : 0;
  read_addresses(s.inboxes, p.inbox, "inboxes");
  p.epochs = static_cast<int32_t*>(s.epochs.data_ptr());
  p.stride_a_m = s.a.stride(0);
  p.stride_a_h = s.a.stride(1);
  p.m = static_cast<int32_t>(s.a.size(0));
  p.rank = static_cast<int32_t>(s.rank);
  p.base_e = s.base_e;
  if (s.gate) {
    launch(tail_kernel<kSplitK, kMine, kRows, true>, kBlocks, kThreads, p);
  } else {
    launch(tail_kernel<kSplitK, kMine, kRows, false>, kBlocks, kThreads, p);
  }
}

// a: [M, 96, 512] bf16 partials, lse: [M, 96], out: [M, 12, 128] bf16, gate: [M, 1536] bf16.
// split_k: 4 for the order of operations of dsa_bmm96_hip.cuh, 1 for torch.bmm's.
// inboxes, epochs: up to kMaxRows rows those made with inbox_bytes(kMaxRows), past them with inbox_bytes(kMaxWideRows).
void run(
    const at::Tensor& a, const at::Tensor& w_tiled, const at::Tensor& lse, const at::Tensor& out,
    const c10::optional<at::Tensor>& gate, const at::Tensor& inboxes, const at::Tensor& epochs, int64_t rank,
    bool base_e, int64_t split_k) {
  const int64_t m = a.size(0);
  TORCH_CHECK(split_k == 1 || split_k == 4, "split_k must be 1 or 4");
  TORCH_CHECK(m > 0 && m <= (split_k == 1 ? kMaxWideRows : kMaxSplitKRows), "too many rows: ", m);
  TORCH_CHECK(rank >= 0 && rank < kWorld, "rank ", rank);
  expect(a, at::kBFloat16, {m, kHeads, kIn}, "a", 2);
  expect(w_tiled, at::kBFloat16, {kHeads, kColTiles, kKTiles, 4, 16, 8}, "w_tiled");
  expect(lse, at::kFloat, {m, kHeads}, "lse");
  expect(out, at::kBFloat16, {m, kLocalHeads, kDim}, "out");
  expect(epochs, at::kInt, {kBlocks}, "epochs");
  expect_aligned(a, "a");
  expect_aligned(w_tiled, "w_tiled");
  expect_aligned(out, "out");
  if (gate) {
    expect_aligned(*gate, "gate");
    expect(*gate, at::kBFloat16, {m, kLocalHeads * kDim}, "gate", 1);
    TORCH_CHECK(gate->stride(0) % kVals == 0, "gate rows must be ", 2 * kVals, "-byte aligned");
  }
  const int64_t units = stream_compute_units();
  TORCH_CHECK(units >= kCombineBlocks, units, " compute units for ", kCombineBlocks, " waiting blocks");

  const Step s{a, w_tiled, lse, out, gate, inboxes, epochs, rank, base_e};
  if (split_k == 4) {
    launch_step<4, 2, kMaxRows>(s);
  } else if (m <= kMaxRows) {
    launch_step<1, 2, kMaxRows>(s);
  } else if (m <= 128) {
    launch_step<1, 2, kMaxWideRows>(s);
  } else {
    launch_step<1, 3, kMaxWideRows>(s);
  }
}

}  // namespace tail
}  // namespace dcp8

DCP8_LIBRARY(TORCH_EXTENSION_NAME, m) {
  m.def("tail_inbox_bytes", dcp8::tail::inbox_bytes);
  m.def("tail", dcp8::tail::run);
}
