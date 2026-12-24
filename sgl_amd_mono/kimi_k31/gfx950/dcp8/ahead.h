// SPDX-License-Identifier: Apache-2.0
// The top 2048 of topk.h without its list of the rank's 2048 candidates: the local step goes straight to the keys ahead
// of the cut.
//
// A rank wins about 2048 / 8 keys, so of its candidates only those at or above the cut edge (kCutTarget to kCutCap of
// them) decide the row. topk.h finds them in two steps, the 2048 first; here one histogram of the row finds the edge:
// kFineBins equal steps of the score from the row's largest to its smallest (of the score, not of its key's bits: in some
// layers the edge is a negative score under a positive largest one). The keys at or above the edge are all a row keeps
// and all it sends: no list, no search on it, no score read again.
//
// The winners are topk.h's, in another order: by their thread in the row, not in the list of 2048. Where the histogram has
// no such edge, a withheld key could win, or the ties at the threshold are not all taken, the row takes topk.h's whole
// path under the next flag. Every rank decides that from the words all of them published, so all ranks do.
//
// NOT RUN ON A GPU, and not compiled since its histogram steps in the score (b040629).
#pragma once

#include "topk.h"

namespace dcp8 {
namespace topk {

inline constexpr int kFinePer = 4;
inline constexpr int kFineBins = kFinePer * kThreads;
static_assert(sizeof(Smem::hist) == kFineBins * sizeof(uint32_t), "the two radix histograms hold the fine one");
// Rows up to this many positions take topk.h's path: past it each rank has kTopK keys or more. The same on every rank.
inline constexpr int kShortRow = kWorld * kTopK;

inline constexpr int kPerPeer = kCutCap / kPeerThreads;

// Thread t's keys of one rank's published ones: every rank's sit on kPeerThreads threads, four adjacent keys each.
struct PublishedKeys {
  uint32_t key[kPerPeer];
  uint32_t valid;

  template <class F>
  DCP8_DEVICE void for_each(F&& f) {
#pragma unroll
    for (int j = 0; j < kPerPeer; ++j) {
      if ((valid >> j) & 1u) f(key[j], j);
    }
  }
};

// The score of a key of RowKeys.
DCP8_DEVICE float score_of(uint32_t k) {
  return __uint_as_float((k & 0x80000000u) ? k ^ 0x80000000u : ~k);
}

// The row's keys at or above its cut edge -> this rank's half of the exchange with the header, and in LDS: lds.list the
// keys, lds.out their indices in the row, both in thread order.
template <class Keys>
DCP8_DEVICE void publish_ahead(Keys& keys, uint32_t* pub, LocalSmem<kLocalPer>& lds) {
  const int tid = row_thread();
  Smem& sm = lds.sm;
  uint32_t* fine = &sm.hist[0][0];
  const uint32_t high = wave_max(keys.hi), low = wave_min(keys.lo);
  if ((tid & 63) == 63) {
    sm.wave_max[tid >> 6] = high;
    sm.wave_min[tid >> 6] = low;
  }
#pragma unroll
  for (int j = 0; j < kFinePer; ++j)
    fine[j * kThreads + tid] = 0;
  if (tid == 0) {
    sm.pick[0] = 0;
    sm.pick[1] = kCutCap + 1;
  }
  lds_barrier();
  const uint32_t top = first_lane(waves_max(sm.wave_max));
  const float best = score_of(top), scale = kFineBins / (best - score_of(first_lane(waves_min(sm.wave_min))));
  // Steps below the best score: rounded, but never less for a smaller key, so a bin holds neighbouring keys and equal
  // scores share one. NaN, and every key of a row of one score or an infinite one, compares false: no edge, or withheld.
  const auto depth = [&](uint32_t k) { return (best - score_of(k)) * scale; };
  keys.for_each([&](uint32_t k, int) {
    const float d = depth(k);
    if (d < static_cast<float>(kFineBins)) atomicAdd(&fine[static_cast<uint32_t>(d)], 1u);
  });
  lds_barrier();
  uint32_t in_bin[kFinePer], mine = 0, above;
#pragma unroll
  for (int j = 0; j < kFinePer; ++j) {
    in_bin[j] = fine[tid * kFinePer + j];
    mine += in_bin[j];
  }
  const uint32_t upto = block_inclusive_scan(mine, sm, &above);
  if (above < static_cast<uint32_t>(kCutTarget) && upto >= static_cast<uint32_t>(kCutTarget)) {
    int j = 0;
    uint32_t n = above + in_bin[0];
    while (n < static_cast<uint32_t>(kCutTarget))
      n += in_bin[++j];
    sm.pick[0] = tid * kFinePer + j;
    sm.pick[1] = n;
  }
  lds_barrier();
  const uint32_t count = first_lane(sm.pick[1]);
  const float reach = static_cast<float>(first_lane(sm.pick[0]) + 1u);
  uint32_t edge = 0;

  if (count <= static_cast<uint32_t>(kCutCap)) {
    uint32_t ahead = 0, least = 0xFFFFFFFFu, at;
    keys.for_each([&](uint32_t k, int) {
      const bool in = depth(k) < reach;
      ahead += in;
      least = in ? min(least, k) : least;
    });
    least = wave_min(least);
    if ((tid & 63) == 63) sm.wave_min[tid >> 6] = least;
    block_inclusive_scan(ahead, sm, &at);
    // the smallest key kept: every one withheld is below it
    edge = first_lane(waves_min(sm.wave_min));
    uint32_t* cut = pub + kTopK;
    keys.for_each([&](uint32_t k, int i) {
      if (k >= edge) {
        cut[at] = k;
        lds.list[at] = k;
        lds.out[at] = static_cast<uint32_t>(i);
        ++at;
      }
    });
  }
  if (tid == 0) {
    uint32_t* hdr = pub + kTopK + kCutCap;
    hdr[kHdrCount] = count;
    hdr[kHdrEdge] = edge;
    hdr[kHdrMin] = edge;
    hdr[kHdrMax] = top;
  }
}

// The global select over what every rank published, and this rank's slots; false, with nothing written, where the row
// needs topk.h's path. position(i): the global position of index i of the row.
template <class Position>
DCP8_DEVICE bool select_ahead(const Params& p, int row, int64_t off, LocalSmem<kLocalPer>& lds, Position position) {
  __shared__ uint32_t hdr[kWorld][kHeaderWords];
  const int tid = row_thread();
  Smem& sm = lds.sm;
  const int peer = tid / kPeerThreads, start = tid % kPeerThreads * kPerPeer;
  PublishedKeys keys;
  if (peer != p.rank) {
    const uint4 v = *reinterpret_cast<const uint4*>(p.data[peer] + off + kTopK + start);
    keys.key[0] = v.x;
    keys.key[1] = v.y;
    keys.key[2] = v.z;
    keys.key[3] = v.w;
  } else {
#pragma unroll
    for (int j = 0; j < kPerPeer; ++j)
      keys.key[j] = lds.list[start + j];
  }
  if (tid < kWorld * kHeaderWords) {
    const int r = tid / kHeaderWords;
    hdr[r][tid % kHeaderWords] = p.data[r][off + kTopK + kCutCap + tid % kHeaderWords];
  }
  for (int b = tid; b < kBins; b += kThreads)
    sm.hist[0][b] = 0;
  __syncthreads();

  KeyRange all{0xFFFFFFFFu, 0u, 0u};
  bool found = true;
#pragma unroll
  for (int r = 0; r < kWorld; ++r) {
    found &= hdr[r][kHdrCount] <= static_cast<uint32_t>(kCutCap);
    all.cnt += hdr[r][kHdrCount];
    all.lo = min(all.lo, hdr[r][kHdrMin]);
    all.hi = max(all.hi, hdr[r][kHdrMax]);
  }
  if (!found) return false;
  static_assert(kWorld * kCutTarget > kTopK, "the published keys hold a whole top");
  const uint32_t count = hdr[peer][kHdrCount];
  keys.valid = 0;
#pragma unroll
  for (int j = 0; j < kPerPeer; ++j)
    keys.valid |= static_cast<uint32_t>(start + j) < count ? 1u << j : 0u;

  const Threshold t = descend_threshold(keys, all, sm);
  const uint32_t t_floor = threshold_floor(t);
#pragma unroll
  for (int r = 0; r < kWorld; ++r)
    if (hdr[r][kHdrEdge] > t_floor) return false;  // a key this rank withheld could win
  return emit_own(
      p,
      row,
      keys,
      t,
      sm,
      /*whole_ties=*/true,
      [&](int) { return peer == p.rank; },
      [&](int j) { return position(static_cast<int>(lds.out[start + j])); });
}

// Row `row` of nch chunks by way of the keys ahead of the cut; false where topk.h's path has to do it under the next flag.
DCP8_DEVICE bool
gather_row_ahead(const Params& p, const LocalParams& q, int row, int nch, uint32_t flag, LocalSmem<kLocalPer>& lds) {
  const bool chunked = nch > 1;
  if (chunked) wait_chunks(q, row, nch, flag);
  const int64_t base = static_cast<int64_t>(row) * q.max_chunks * kTopK;
  const int64_t off = static_cast<int64_t>(flag & 1u) * kHalfWords + static_cast<int64_t>(row) * kRowWords;
  {
    RowKeys<kLocalPer> keys;
    keys.spill = lds.spill;
    keys.s = chunked ? q.chunk_scores + base : q.logits + row * q.stride;
    // (the last chunk's list ends in -inf where the chunk has fewer than kTopK scores)
    keys.n = chunked ? (nch - 1) * kTopK + min(q.lens[row] - (nch - 1) * (kLocalPer * kThreads), kTopK) : q.lens[row];
    keys.load();
    publish_ahead(keys, p.data[p.rank] + off, lds);
  }
  exchange_barrier(p, row, flag);
  const bool done = select_ahead(
      p, row, off, lds, [&](int i) { return chunked ? q.chunk_positions[base + i] : i * kWorld + p.rank; });
  if (threadIdx.x == 0) {
    if (done) {
      p.state[row] = static_cast<int32_t>(flag);
    } else {
      atomicAdd(&p.state[kMaxRows], 1);
    }
  }
  if (!done) __syncthreads();
  return done;
}

// gather_block with every row past kShortRow sent the short way first.
DCP8_DEVICE void
gather_block_ahead(const Params& p, const LocalParams& q, int block, int grid, LocalSmem<kLocalPer>& lds) {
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
    const int nch = chunks_of(row);
    const bool longer = p.global_lens[row] > kShortRow;
    if (!longer || !gather_row_ahead(p, q, row, nch, flag, lds)) {
      const OwnCandidates own = select_own(p, q, row, nch, flag, lds);
      gather_row(p, row, longer ? next_flag(static_cast<int32_t>(flag)) : flag, own, lds.sm);
    }
    if (row + grid < p.rows) __syncthreads();
  }
}

}  // namespace topk
}  // namespace dcp8
