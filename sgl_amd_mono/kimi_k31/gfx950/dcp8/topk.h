// SPDX-License-Identifier: Apache-2.0
// DCP8 sparse-attention top-2048: local step, exchange, global select and local compaction in one launch.
//
// One 1024-thread block per query row selects the rank's 2048 candidates from its logits, publishes their scores
// in IPC memory, crosses one barrier with the 7 peers, selects the global top-2048 over every rank's candidates
// and writes the rank's own winners as local KV slots compacted to the front (-1 after) with their count. The
// slots, their order and the tie order are those of SGLang's separate launches (dcp_topk_hip.cuh's
// dcp_local_candidates_hip and dcp_global_slots_kernel around an all-gather, then dcp_localize_compact).
//
// Each thread keeps the two candidates it would have read back from a separate local step. A row of several
// chunks has them selected by other blocks first: every block runs its chunks, which wait for nothing, before it
// waits for any, and all blocks are resident.
//
// Cut-ahead: next to the full row, a rank publishes the keys of its candidates above a cut edge
// (at least kCutTarget, at most kCutCap of them) and a header {count, edge, min key, max key}.
// Every rank selects over the same published keys with the full set's min and count, so the ranks
// agree on every check below. Whenever every withheld key lies below the threshold's floor, it
// changes no choice of the radix descent and the threshold is the full set's; if the ties at it
// are also taken whole, the result is the full set's. Otherwise the row pulls the full rows, and
// reuses the threshold when only the ties failed.
// DCP interleaves positions over the ranks, so the ranks' candidate scores are alike and a rank
// wins about 2048 / 8 of them: the cut-ahead path is the common one.
//
// Row i only releases and waits on row i of its peers. Each row has its own epoch because
// consecutive launches can have different row counts. The epoch parity selects one of two
// IPC halves so a rank one launch ahead cannot overwrite data still in use.
//
// gather_block and launch_of are for a launch that runs other work on the compute units the select leaves idle;
// topk.hip is the select alone.
#pragma once

#include "select.h"

namespace dcp8 {
namespace topk {

inline constexpr int kMaxRows = 384;
inline constexpr int kPerRank = kTopK / kThreads;
// Measured margin, not a bound: a rank wins about 256 of its candidates, so a cut at 384 or more
// keys leaves the withheld ones well below the threshold bin.
inline constexpr int kCutTarget = 384;
inline constexpr int kCutCap = 512;
inline constexpr int kHeaderWords = 4;
// peers.py's ROW_WORDS: [kTopK fp32 scores][kCutCap uint32 keys][header] per row
inline constexpr int kRowWords = kTopK + kCutCap + kHeaderWords;
inline constexpr int64_t kHalfWords = int64_t{kMaxRows} * kRowWords;
// the flag words ahead of the rows' are unused (in SGLang's communicator they are its all-to-all's)
inline constexpr int kFlagBase = 64 * kWorld;
// 100 MHz gfx950 wall clock: a peer that never arrives traps after 60 s instead of hanging
inline constexpr uint64_t kWaitTimeoutTicks = 6000000000ULL;

// a row's chunks at most: the merge holds their candidates in one block's registers (16 a thread)
inline constexpr int kLocalPer = 16;
inline constexpr int kMaxChunks = kLocalPer * kThreads / kTopK;

inline constexpr int kPeerThreads = kThreads / kWorld;
static_assert(kPeerThreads * 4 == kCutCap && kRowWords % 4 == 0);
// block_exclusive_scan3 packs per-block counts of the kWorld * kTopK full-row keys in 16 bits
static_assert(kWorld * kTopK < (1 << 16));

// select_cut's outcome; the same on every rank of the group.
enum class CutResult { kDone, kFullKnownThreshold, kFull };

struct CutOutcome {
  CutResult result;
  Threshold t;  // the full set's threshold when kFullKnownThreshold
};

// header words
inline constexpr int kHdrCount = 0;  // keys published ahead of the cut; > kCutCap: none
inline constexpr int kHdrEdge = 1;   // every withheld key is below it; 0 when none is withheld
inline constexpr int kHdrMin = 2;    // the rank's smallest candidate key (0xFFFFFFFF if none)
inline constexpr int kHdrMax = 3;

struct Params {
  const int32_t* __restrict__ global_lens;
  const int32_t* __restrict__ page_table;
  int64_t page_table_stride;
  int32_t* __restrict__ out;      // [rows, kTopK]
  int32_t* __restrict__ out_len;  // [rows]
  uint32_t* data[kWorld];         // cached IPC: [2 halves][kMaxRows][kRowWords]
  uint32_t* flags[kWorld];        // uncached IPC: [kMaxRows][kWorld] from kFlagBase on
  // Rank-local: kMaxRows row epochs followed by the cumulative full-row pull count.
  int32_t* __restrict__ state;
  int32_t rows;
  int32_t rank;
  int32_t span;
};

// The local step's inputs and the scratch of rows of several chunks.
struct LocalParams {
  const float* __restrict__ logits;
  int64_t stride;
  const int32_t* __restrict__ lens;  // [rows] this rank's lengths
  float* __restrict__ chunk_scores;  // [rows, max_chunks, kTopK]
  int32_t* __restrict__ chunk_positions;
  uint32_t* __restrict__ chunk_flags;  // rank-local [kMaxRows][kMaxChunks]: the row epoch a chunk is ready for
  int32_t min_chunks;
  int32_t max_chunks;
};

// The candidates e = j * kThreads + tid of this rank's row that thread tid holds from the local step on.
struct OwnCandidates {
  float score[kPerRank];
  int32_t position[kPerRank];
};

// Valid candidates rank r holds for a row of len positions (r, r + world, ...).
DCP8_DEVICE int rank_count(int len, int r) {
  return min((len + kWorld - 1 - r) / kWorld, kTopK);
}

// Exclusive scans of three counts in thread order, 16 bits each (a block holds at most 32768
// keys), with the first two counts' totals.
DCP8_DEVICE void block_exclusive_scan3(
    uint32_t a,
    uint32_t b,
    uint32_t c,
    Smem& sm,
    uint32_t* oa,
    uint32_t* ob,
    uint32_t* oc,
    uint32_t* ta,
    uint32_t* tb) {
  const int lane = threadIdx.x & 63;
  const int wave = threadIdx.x >> 6;
  const uint64_t v = a | (static_cast<uint64_t>(b) << 16) | (static_cast<uint64_t>(c) << 32);
  uint64_t x = v;
#pragma unroll
  for (int o = 1; o < 64; o <<= 1) {
    const uint64_t y = __shfl_up(x, o);
    if (lane >= o) x += y;
  }
  if (lane == 63) {
    sm.wave_sum[wave] = static_cast<uint32_t>(x);
    sm.wave_sum_b[wave] = static_cast<uint32_t>(x >> 32);
  }
  lds_barrier();
  uint64_t base = 0, total = 0;
#pragma unroll
  for (int w = 0; w < kWaves; ++w) {
    const uint64_t s = sm.wave_sum[w] | (static_cast<uint64_t>(sm.wave_sum_b[w]) << 32);
    base += w < wave ? s : 0u;
    total += s;
  }
  const uint64_t ex = base + x - v;
  *oa = static_cast<uint32_t>(ex) & 0xFFFFu;
  *ob = static_cast<uint32_t>(ex >> 16) & 0xFFFFu;
  *oc = static_cast<uint32_t>(ex >> 32) & 0xFFFFu;
  *ta = static_cast<uint32_t>(total) & 0xFFFFu;
  *tb = static_cast<uint32_t>(total >> 16) & 0xFFFFu;
}

// This rank's candidates of the row: thread t holds e = t and e = t + kThreads.
using OwnKeys = CandidateKeys<1>;

// Each pair of waves owns four adjacent keys per lane from one peer.
struct CutKeys {
  static constexpr int kPer = kPerRank + 4;
  uint32_t key[kPer];
  uint32_t valid;

  template <class F>
  DCP8_DEVICE void for_each(F&& f) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      if ((valid >> j) & 1u) f(key[j], j);
    }
  }
};

// Publishes the row's full scores, its keys ahead of the cut and the header in this rank's half.
DCP8_DEVICE void publish_row(const OwnKeys& own_keys, int n_own, const OwnCandidates& own, uint32_t* pub, Smem& sm) {
  const int tid = row_thread();
#pragma unroll
  for (int i = 0; i < kPerRank; ++i)
    pub[i * kThreads + tid] = __float_as_uint(own.score[i]);

  OwnKeys keys = own_keys;
  const KeyRange r = reduce_key_range(keys, sm);
  uint32_t count = static_cast<uint32_t>(n_own);
  uint32_t edge = 0;
  const uint32_t range = r.hi - r.lo;
  if (n_own > kCutTarget && range != 0) {
    // radix passes over the own keys until the highest bins holding at least kCutTarget of them
    // hold at most kCutCap: a coarse bin at the cut can hold more than kCutCap - kCutTarget
    int shift = 32 - __clz(range);
    uint32_t prefix = 0, need = kCutTarget, kept = 0;
    for (int pass = 0; shift > 0; ++pass) {
      const int width = min(kDigitBits, shift);
      const int s = shift - width;
      const uint32_t mask = (1u << width) - 1u;
      uint32_t* hist = sm.hist[pass & 1];
      for (int b = tid; b < kBins; b += kThreads)
        sm.hist[(pass + 1) & 1][b] = 0;
      keys.for_each([&](uint32_t k, int) {
        const uint32_t u = k - r.lo;
        if (high_bits(u, shift) == prefix) atomicAdd(&hist[(u >> s) & mask], 1u);
      });
      lds_barrier();
      pick_digit(hist, sm, need);
      lds_barrier();
      prefix = (prefix << width) | sm.pick[0];
      shift = s;
      count = kept + sm.pick[1] + sm.pick[2];
      if (count <= kCutCap) break;
      kept += sm.pick[1];
      need -= sm.pick[1];
    }
    edge = r.lo + (prefix << shift);
  } else if (n_own > kCutTarget) {
    count = kCutCap + 1;  // all keys equal: no cut separates them
  }
  if (count == static_cast<uint32_t>(n_own)) edge = 0;

  if (count <= kCutCap) {
    uint32_t ahead = 0;
    keys.for_each([&](uint32_t k, int) { ahead += k >= edge; });
    uint32_t at;
    block_inclusive_scan(ahead, sm, &at);
    uint32_t* cut = pub + kTopK;
    keys.for_each([&](uint32_t k, int) {
      if (k >= edge) cut[at++] = k;
    });
  }
  if (tid == 0) {
    uint32_t* hdr = pub + kTopK + kCutCap;
    hdr[kHdrCount] = count;
    hdr[kHdrEdge] = edge;
    hdr[kHdrMin] = r.lo;
    hdr[kHdrMax] = r.hi;
  }
}

// A matching row on every peer must publish before this block pulls its keys.
DCP8_DEVICE void exchange_barrier(const Params& p, int row, uint32_t flag) {
  const int tid = threadIdx.x;
  // The signaling wave must not release before the other waves finish their stores.
#ifdef DCP8_JOINT_SELECT
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
  __syncthreads();
  if (tid < kWorld && tid != p.rank) {
    const int base = kFlagBase + row * kWorld;
    __hip_atomic_store(&p.flags[tid][base + p.rank], flag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint32_t* fp = &p.flags[p.rank][base + tid];
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    while (static_cast<int32_t>(__hip_atomic_load(fp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) - flag) < 0) {
      if ((__builtin_amdgcn_s_memrealtime() - t0) > kWaitTimeoutTicks) __builtin_trap();
    }
  }
  __syncthreads();
}

// Writes the own winners of threshold t: keys above it in thread order, then those at it, of
// which the first t.remaining over every rank's keys in thread order are taken. Returns false,
// writing nothing, when `whole_ties` is set and the keys at the threshold are not all taken.
template <class Keys, class Mine, class Position>
DCP8_DEVICE bool emit_own(
    const Params& p, int row, Keys& keys, const Threshold& t, Smem& sm, bool whole_ties, Mine mine, Position own_pos) {
  const int tid = row_thread();
  uint32_t equal = 0, own_greater = 0, own_equal = 0;
  keys.for_each([&](uint32_t k, int j) {
    const uint32_t m = high_bits(k - t.kmin, t.shift);
    equal += m == t.prefix;
    own_greater += mine(j) && m > t.prefix;
    own_equal += mine(j) && m == t.prefix;
  });
  uint32_t oe, og, oo, total_equal, total_own_greater;
  block_exclusive_scan3(equal, own_greater, own_equal, sm, &oe, &og, &oo, &total_equal, &total_own_greater);
  if (whole_ties && total_equal != t.remaining) return false;

  const int32_t* pt = p.page_table + static_cast<int64_t>(row) * p.page_table_stride;
  int32_t* o = p.out + static_cast<int64_t>(row) * kTopK;
  const auto local_slot = [&](int j) {
    const int g = own_pos(j);
    return (pt[g / p.span] * p.span + g % p.span) / kWorld;
  };
  uint32_t taken = 0;
  keys.for_each([&](uint32_t k, int j) {
    const uint32_t m = high_bits(k - t.kmin, t.shift);
    if (m > t.prefix) {
      if (mine(j)) o[og++] = local_slot(j);
    } else if (m == t.prefix) {
      if (mine(j)) {
        if (oe < t.remaining) {
          o[total_own_greater + oo] = local_slot(j);
          ++taken;
        }
        ++oo;
      }
      ++oe;
    }
  });
  taken = wave_sum(taken);
  if ((tid & 63) == 63) sm.wave_min[tid >> 6] = taken;
  lds_barrier();
  int count = static_cast<int>(total_own_greater);
#pragma unroll
  for (int w = 0; w < kWaves; ++w)
    count += static_cast<int>(sm.wave_min[w]);
  for (int e = count + tid; e < kTopK; e += kThreads)
    o[e] = -1;
  if (tid == 0) p.out_len[row] = count;
  return true;
}

// Global selection over every rank's keys ahead of its cut. Unless kDone, the row must pull the
// full rows.
DCP8_DEVICE CutOutcome select_cut(
    const Params& p, int row, int64_t off, int len, const OwnKeys& own_keys, const OwnCandidates& own, Smem& sm) {
  __shared__ uint32_t hdr[kWorld][kHeaderWords];
  const int tid = row_thread();
  CutKeys keys;
#pragma unroll
  for (int j = 0; j < kPerRank; ++j)
    keys.key[j] = own_keys.key[j];
  const int peer = tid / kPeerThreads;
  const int start = (tid % kPeerThreads) * 4;
  if (peer != p.rank) {
    const uint4 v = *reinterpret_cast<const uint4*>(p.data[peer] + off + kTopK + start);
    keys.key[kPerRank] = v.x;
    keys.key[kPerRank + 1] = v.y;
    keys.key[kPerRank + 2] = v.z;
    keys.key[kPerRank + 3] = v.w;
  }
  if (tid < kWorld * kHeaderWords) {
    const int r = tid / kHeaderWords;
    hdr[r][tid % kHeaderWords] = p.data[r][off + kTopK + kCutCap + tid % kHeaderWords];
  }
  __syncthreads();

  KeyRange full{0xFFFFFFFFu, 0, 0};
  uint32_t published = 0;
  bool cut_ok = true;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    const int n = rank_count(len, r);
    const uint32_t count = hdr[r][kHdrCount];
    full.cnt += n;
    if (n > 0) full.lo = min(full.lo, hdr[r][kHdrMin]);
    full.hi = max(full.hi, hdr[r][kHdrMax]);
    cut_ok &= count <= kCutCap;
    published += min(count, static_cast<uint32_t>(n));
  }
  if (!cut_ok || published < min(full.cnt, static_cast<uint32_t>(kTopK))) return {CutResult::kFull, {}};
  // own keys as published: those at or above the own edge (0 when none is withheld)
  const uint32_t own_edge = hdr[p.rank][kHdrEdge];
  keys.valid = 0;
#pragma unroll
  for (int j = 0; j < kPerRank; ++j)
    if (((own_keys.valid >> j) & 1u) && own_keys.key[j] >= own_edge) keys.valid |= 1u << j;
  if (peer != p.rank) {
    const uint32_t count = hdr[peer][kHdrCount];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      if (start + j < count) keys.valid |= 1u << (kPerRank + j);
  }

  for (int b = tid; b < kBins; b += kThreads)
    sm.hist[0][b] = 0;
  lds_barrier();
  const Threshold t = descend_threshold(keys, full, sm);
  const uint32_t t_floor = threshold_floor(t);
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    const uint32_t edge = hdr[r][kHdrEdge];
    if (edge != 0 && edge > t_floor) return {CutResult::kFull, {}};
  }
  const bool done = emit_own(
      p,
      row,
      keys,
      t,
      sm,
      /*whole_ties=*/true,
      [](int j) { return j < kPerRank; },
      [&](int j) { return own.position[j]; });
  return {done ? CutResult::kDone : CutResult::kFullKnownThreshold, t};
}

// Global selection over every rank's full row. With kKnown,
// `known` is the full set's threshold, which then is not searched again.
template <bool kKnown>
DCP8_DEVICE void select_full(
    const Params& p, int row, int64_t off, int len, const OwnCandidates& own, Smem& sm, const Threshold& known) {
  using Keys = CandidateKeys<kWorld>;
  static_assert(Keys::kPer == kWorld * kPerRank, "a thread holds kPerRank scores of every rank");
  const int tid = row_thread();
  // all pulls are issued before any is used, so the 7 links overlap in one round trip
  uint32_t raw[Keys::kPer];
#pragma unroll
  for (int j = 0; j < Keys::kPer; ++j) {
    const int r = j / kPerRank;
    const int e = (j % kPerRank) * kThreads + tid;
    raw[j] = p.data[r][off + e];
  }
  Keys keys;
  keys.valid = 0;
#pragma unroll
  for (int j = 0; j < Keys::kPer; ++j) {
    const int r = j / kPerRank;
    const int e = (j % kPerRank) * kThreads + tid;
    keys.key[j] = 0;
    // entries past a rank's count are undefined
    if (e < rank_count(len, r)) {
      keys.key[j] = ordered_key(__uint_as_float(raw[j]));
      keys.valid |= 1u << j;
    }
  }
  Threshold t = known;
  if constexpr (!kKnown) {
    uint32_t nvalid;
    t = select_threshold(keys, nvalid, sm);
  }
  emit_own(
      p,
      row,
      keys,
      t,
      sm,
      /*whole_ties=*/false,
      [&](int j) { return j / kPerRank == p.rank; },
      [&](int j) { return own.position[j % kPerRank]; });
}

// Row `row` once its own candidates are known: exchange, global select, this rank's slots.
DCP8_DEVICE void gather_row(const Params& p, int row, uint32_t flag, const OwnCandidates& own, Smem& sm) {
  const int tid = row_thread();
  const int64_t off = static_cast<int64_t>(flag & 1u) * kHalfWords + static_cast<int64_t>(row) * kRowWords;
  const int len = p.global_lens[row];
  const int n_own = rank_count(len, p.rank);

  OwnKeys own_keys;
  own_keys.valid = 0;
#pragma unroll
  for (int i = 0; i < kPerRank; ++i) {
    own_keys.key[i] = 0;
    if (i * kThreads + tid < n_own) {
      own_keys.key[i] = ordered_key(own.score[i]);
      own_keys.valid |= 1u << i;
    }
  }
  publish_row(own_keys, n_own, own, p.data[p.rank] + off, sm);
  exchange_barrier(p, row, flag);

  const CutOutcome cut = select_cut(p, row, off, len, own_keys, own, sm);
  if (cut.result != CutResult::kDone) {
    if (tid == 0) atomicAdd(&p.state[kMaxRows], 1);
    lds_barrier();
    if (cut.result == CutResult::kFullKnownThreshold) {
      select_full<true>(p, row, off, len, own, sm, cut.t);
    } else {
      select_full<false>(p, row, off, len, own, sm, cut.t);
    }
  }
  if (tid == 0) p.state[row] = static_cast<int32_t>(flag);
}

// The top-kTopK of the n scores at s in select_local's order: store(e, i, fetch(i)) for every
// slot e of this thread, or store(e, -1, none) past a short row's end.
template <class Fetch, class None, class Store>
DCP8_DEVICE void local_top(const float* s, int n, LocalSmem<kLocalPer>& lds, Fetch fetch, None none, Store store) {
  if (n <= kTopK) {
#pragma unroll
    for (int j = 0; j < kPerRank; ++j) {
      const int e = j * kThreads + static_cast<int>(threadIdx.x);
      const bool in = e < n;
      store(static_cast<uint32_t>(e), in ? e : -1, in ? fetch(e) : none);
    }
    return;
  }
  select_local<kLocalPer>(s, n, lds, fetch, store);
}

// Chunk c of a row of nch chunks -> its candidates in the scratch, then its flag.
DCP8_DEVICE void
select_chunk(const Params& p, const LocalParams& q, int row, int c, int nch, uint32_t flag, LocalSmem<kLocalPer>& lds) {
  constexpr int kChunk = kLocalPer * kThreads;
  const int begin = c * kChunk;
  const int end = c == nch - 1 ? q.lens[row] : begin + kChunk;
  const int64_t at = (static_cast<int64_t>(row) * q.max_chunks + c) * kTopK;
  float* os = q.chunk_scores + at;
  int32_t* op = q.chunk_positions + at;
  const float* s = q.logits + row * q.stride + begin;
  local_top(
      s,
      end - begin,
      lds,
      [&](int i) { return s[i]; },
      __uint_as_float(kNegInfBits),
      [&](uint32_t e, int i, float v) {
        os[e] = v;
        op[e] = i < 0 ? -1 : (begin + i) * kWorld + p.rank;
      });
  // the signaling wave must not release before the other waves finish their stores
#ifdef DCP8_JOINT_SELECT
  asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
  __syncthreads();
  if (threadIdx.x == 0)
    __hip_atomic_store(&q.chunk_flags[row * kMaxChunks + c], flag, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}

DCP8_DEVICE void wait_chunks(const LocalParams& q, int row, int nch, uint32_t flag) {
  const int tid = threadIdx.x;
  if (tid < nch) {
    const uint32_t* fp = &q.chunk_flags[row * kMaxChunks + tid];
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    while (__hip_atomic_load(fp, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != flag) {
      if ((__builtin_amdgcn_s_memrealtime() - t0) > kWaitTimeoutTicks) __builtin_trap();
    }
  }
  __syncthreads();
}

struct Candidate {
  float score;
  int32_t position;
};

// The row's candidates this thread owns, as the separate local step would have stored them.
DCP8_DEVICE OwnCandidates
select_own(const Params& p, const LocalParams& q, int row, int nch, uint32_t flag, LocalSmem<kLocalPer>& lds) {
  const bool chunked = nch > 1;
  if (chunked) wait_chunks(q, row, nch, flag);
  const int64_t base = static_cast<int64_t>(row) * q.max_chunks * kTopK;
  const float* s = chunked ? q.chunk_scores + base : q.logits + row * q.stride;
  OwnCandidates own;
  local_top(
      s,
      chunked ? nch * kTopK : q.lens[row],
      lds,
      [&](int i) { return Candidate{s[i], chunked ? q.chunk_positions[base + i] : i * kWorld + p.rank}; },
      Candidate{__uint_as_float(kNegInfBits), -1},
      [&](uint32_t e, int, Candidate c) {
#pragma unroll
        for (int j = 0; j < kPerRank; ++j) {
          if (e == static_cast<uint32_t>(j * kThreads) + threadIdx.x) {
            own.score[j] = c.score;
            own.position[j] = c.position;
          }
        }
      });
  return own;
}

// Block `block` of the `grid` that share the batch's rows and chunks.
DCP8_DEVICE void gather_block(const Params& p, const LocalParams& q, int block, int grid, LocalSmem<kLocalPer>& lds) {
  const auto chunks_of = [&](int row) { return local_chunk_count<kLocalPer>(q.lens[row], q.min_chunks, q.max_chunks); };
  if (q.max_chunks > 1) {
    for (int task = block; task < p.rows * q.max_chunks; task += grid) {
      const int row = task % p.rows, c = task / p.rows;
      const int nch = chunks_of(row);
      if (nch > 1 && c < nch) select_chunk(p, q, row, c, nch, next_flag(p.state[row]), lds);
    }
  }
  for (int row = block; row < p.rows; row += grid) {
    const uint32_t flag = next_flag(p.state[row]);
    const OwnCandidates own = select_own(p, q, row, chunks_of(row), flag, lds);
    gather_row(p, row, flag, own, lds.sm);
    if (row + grid < p.rows) __syncthreads();
  }
}

// ---- host

struct Launch {
  Params params;
  LocalParams local;
  int64_t tasks;  // rows x chunks
};

// Blocks for a launch's rows and chunks, at most one a compute unit: every block must be resident.
inline int64_t resident_grid(int64_t tasks) {
  return std::min(tasks, stream_compute_units());
}

// logits: [rows, any width], of which row i holds this rank's local_lens[i] scores, local position j being global
// position j * kWorld + rank. global_lens: [>= rows]. page_table: [>= rows, pages], pages of `span` positions.
// chunk_scores, chunk_positions: [rows, max_chunks, kTopK] scratch; chunk_flags: [kMaxRows * kMaxChunks].
// out: [rows, kTopK], out_len: [rows]. data, flags: the ranks' peer buffers. state: [kMaxRows + 1].
inline Launch launch_of(
    const at::Tensor& logits, const at::Tensor& local_lens, const at::Tensor& chunk_scores,
    const at::Tensor& chunk_positions, const at::Tensor& chunk_flags, int64_t min_chunks, const at::Tensor& global_lens,
    const at::Tensor& page_table, const at::Tensor& out, const at::Tensor& out_len, const at::Tensor& data,
    const at::Tensor& flags, const at::Tensor& state, int64_t span, int64_t rank) {
  const int64_t rows = out.size(0), max_chunks = chunk_scores.size(1);
  TORCH_CHECK(rows >= 1 && rows <= kMaxRows, "rows ", rows, " out of [1, ", kMaxRows, "]");
  TORCH_CHECK(max_chunks >= 1 && max_chunks <= kMaxChunks, "max_chunks ", max_chunks, " out of [1, ", kMaxChunks, "]");
  TORCH_CHECK(rank >= 0 && rank < kWorld, "rank ", rank);
  expect(logits, at::kFloat, {-1, -1}, "logits", 1);
  expect(local_lens, at::kInt, {rows}, "local_lens");
  expect(chunk_scores, at::kFloat, {rows, max_chunks, kTopK}, "chunk_scores");
  expect(chunk_positions, at::kInt, {rows, max_chunks, kTopK}, "chunk_positions");
  expect(chunk_flags, at::kInt, {kMaxRows * kMaxChunks}, "chunk_flags");
  expect(global_lens, at::kInt, {-1}, "global_lens");
  expect(page_table, at::kInt, {-1, -1}, "page_table", 1);
  expect(out, at::kInt, {rows, kTopK}, "out");
  expect(out_len, at::kInt, {rows}, "out_len");
  expect(state, at::kInt, {kMaxRows + 1}, "state");
  // select_own keeps a one-chunk row's candidates in registers, which needs the row resident
  using Keys = RowKeys<kLocalPer>;
  TORCH_CHECK(min_chunks >= 2 && (min_chunks - 1) * kLocalPer <= Keys::kReg + Keys::kLds, "min_chunks ", min_chunks);
  TORCH_CHECK(
      max_chunks > 1 || logits.size(1) <= (min_chunks - 1) * kLocalPer * kThreads, "logits of width ", logits.size(1),
      " need chunks");
  TORCH_CHECK(
      logits.size(0) >= rows && global_lens.size(0) >= rows && page_table.size(0) >= rows,
      "one row of logits, lengths and pages per row of out");

  Launch l{};
  l.params.global_lens = static_cast<const int32_t*>(global_lens.data_ptr());
  l.params.page_table = static_cast<const int32_t*>(page_table.data_ptr());
  l.params.page_table_stride = page_table.stride(0);
  l.params.out = static_cast<int32_t*>(out.data_ptr());
  l.params.out_len = static_cast<int32_t*>(out_len.data_ptr());
  read_addresses(data, l.params.data, "data");
  read_addresses(flags, l.params.flags, "flags");
  l.params.state = static_cast<int32_t*>(state.data_ptr());
  l.params.rows = static_cast<int32_t>(rows);
  l.params.rank = static_cast<int32_t>(rank);
  l.params.span = static_cast<int32_t>(span);
  l.local.logits = static_cast<const float*>(logits.data_ptr());
  l.local.stride = logits.stride(0);
  l.local.lens = static_cast<const int32_t*>(local_lens.data_ptr());
  l.local.chunk_scores = static_cast<float*>(chunk_scores.data_ptr());
  l.local.chunk_positions = static_cast<int32_t*>(chunk_positions.data_ptr());
  l.local.chunk_flags = static_cast<uint32_t*>(chunk_flags.data_ptr());
  l.local.min_chunks = static_cast<int32_t>(min_chunks);
  l.local.max_chunks = static_cast<int32_t>(max_chunks);
  l.tasks = rows * max_chunks;
  return l;
}

}  // namespace topk
}  // namespace dcp8
