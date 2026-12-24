// SPDX-License-Identifier: Apache-2.0
// Small all-reduces and all-gathers of a decode step over 8 GPUs (wave64).
//
// sum_kernel is aiter's lamportAllReduceTwoShotWaveSplit (https://github.com/ROCm/aiter at 014f81208, MIT License,
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc.: csrc/include/custom_all_reduce.cuh) with a deadline in its waits.
//
// Data are their own signal. A rank stores 16-byte packs into its peers' inboxes (uncached memory) and polls
// its own. An inbox starts as all ones; real data never holds the half-word 0xffff (canonical), so a pack has arrived
// once none of its half-words is 0xffff, in whatever pieces it lands.
// Rounds: a block counts its launches, and round c uses buffer c % 3 and re-arms the buffer of round c - 1. No rank ends
// round c without every peer's data of round c, so ranks are at most one round apart: buffer c - 1 has been read, and
// nobody writes it again before round c + 2, which needs this rank's round c + 1, sent after the re-arm. A block covers
// the same kWave positions in every launch and re-arms all of them, so launches of different sizes share an inbox.
// A block waits only for the blocks of its own index on the other ranks, so a launch may have more blocks than fit.
//
// The launches on one inbox must come in one order, the same on every rank: one stream.
#pragma once

#include "device.h"

namespace coll {

using dcp8::kWorld;

inline constexpr int kWave = 64;
inline constexpr int kThreads = kWorld * kWave;
inline constexpr int kRounds = 3;
inline constexpr int kHalves = 8;  // bf16 in a pack
inline constexpr int kPolls = 4096;  // between two looks at the clock: a few ms

using pack = uint32_t __attribute__((__vector_size__(16)));

// What a launch does besides: nothing. The kernel test has another one, with delays and planted faults.
struct Serve {
  struct Args {};
  static constexpr bool kCanonical = true;       // rewrite 0xffff before a store
  static constexpr int kRearm = 2;               // the buffer re-armed is round + kRearm; 0: none
  static constexpr bool kFirstWordOnly = false;  // a pack counts as arrived with its first word
  static __device__ __forceinline__ void pause(const Args&, int) {}
  static __device__ __forceinline__ void put(const Args&, pack* dst, pack v) { __builtin_nontemporal_store(v, dst); }
};

template <class Test>
struct Push {
  const pack* __restrict__ x;
  pack* __restrict__ y;
  pack* inbox[kWorld];
  uint32_t* __restrict__ rounds;  // [blocks of the largest launch], rank-local
  uint64_t deadline;              // ticks of the 100 MHz clock
  int64_t part_max;               // positions a rank has in an inbox
  int32_t part;                   // packs a rank sends to a peer
  int32_t row;                    // packs of a rank's slice in a row (gathers)
  int32_t rank;
  typename Test::Args test;
};

// Bit 15 of every half-word of w that is 0xffff.
DCP8_DEVICE uint32_t unset(uint32_t w) {
  const uint32_t x = ~w;
  const uint32_t t = ((x & 0x7fff7fffu) + 0x7fff7fffu) | x;  // bit 15 := the half-word of x is not 0; no carry leaves it
  return (t & 0x80008000u) ^ 0x80008000u;
}

template <class Test>
DCP8_DEVICE pack canonical(pack v) {
  if constexpr (Test::kCanonical) {
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] ^= unset(v[j]);  // 0xffff -> 0x7fff, both NaN
  }
  return v;
}

// kPolls polls of the wave's slots: whether every lane's pack arrived. The wave leaves together, as a pack that is there
// stays until the next round: one count for all lanes and no lane masks. With a count in each lane a wide sum took 1 us
// longer, with the clock in the loop another 1.
template <class Test>
DCP8_DEVICE bool arrive(const pack* slot, pack& v) {
  for (int i = 0; i < kPolls; ++i) {
    asm volatile("" ::: "memory");  // or the load leaves the loop
    v = __builtin_nontemporal_load(slot);
    uint32_t wait = unset(v[0]);
    if constexpr (!Test::kFirstWordOnly) wait |= unset(v[1]) | unset(v[2]) | unset(v[3]);
    if (__builtin_amdgcn_ballot_w64(wait != 0) == 0) return true;
  }
  return false;
}

template <class Test>
DCP8_DEVICE pack poll(const pack* slot, uint64_t deadline) {
  pack v;
  if (__builtin_expect(arrive<Test>(slot, v), 1)) return v;
  const uint64_t start = __builtin_amdgcn_s_memrealtime();
  while (!arrive<Test>(slot, v))
    if (__builtin_amdgcn_s_memrealtime() - start > deadline) __builtin_trap();
  return v;
}

DCP8_DEVICE float half(uint32_t w, int i) {
  return __uint_as_float(i == 0 ? w << 16 : w & 0xffff0000u);
}

DCP8_DEVICE uint32_t bits(float f) {
  return __builtin_bit_cast(uint16_t, static_cast<__bf16>(f));
}

// The bf16 sum over the ranks of `kWorld * part` packs, in fp32 in rank order and rounded once: the same bits on every
// rank. Wave w exchanges with rank (rank + w) % kWorld only: first the packs of that rank's part of the message, then
// this rank's finished part for its own.
template <class Test>
__global__ __launch_bounds__(kThreads) void sum_kernel(const Push<Test> p) {
  __shared__ uint32_t s_round;
  __shared__ pack s_data[kWorld][kWave];  // by source rank
  if (threadIdx.x == 0) s_round = p.rounds[blockIdx.x];
  __syncthreads();
  const uint32_t round = s_round;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave), lane = threadIdx.x % kWave;
  const int peer = (p.rank + wave) % kWorld;
  const int pos = blockIdx.x * kWave + lane;
  const bool active = pos < p.part;
  const int64_t buffer = kWorld * p.part_max, second = kRounds * buffer;
  pack* const own = p.inbox[p.rank];
  pack* const theirs = p.inbox[peer];
  const int64_t send = round * buffer + p.rank * p.part_max + pos;
  const int64_t recv = round * buffer + peer * p.part_max + pos;
  Test::pause(p.test, 0);

  if (active) {
    pack v = canonical<Test>(p.x[static_cast<int64_t>(peer) * p.part + pos]);
    if (wave != 0) {
      Test::put(p.test, theirs + send, v);
      v = poll<Test>(own + recv, p.deadline);
    }
    s_data[peer][lane] = v;
  }
  __syncthreads();

  if (active) {
    float acc[kHalves];
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      const pack v = s_data[r][lane];
#pragma unroll
      for (int j = 0; j < kHalves; ++j) {
        const float f = half(v[j / 2], j % 2);
        acc[j] = r == 0 ? f : acc[j] + f;
      }
    }
    pack sum;
#pragma unroll
    for (int j = 0; j < 4; ++j) sum[j] = bits(acc[2 * j]) | bits(acc[2 * j + 1]) << 16;
    sum = canonical<Test>(sum);
    if (wave != 0) {
      Test::put(p.test, theirs + second + send, sum);
      sum = poll<Test>(own + second + recv, p.deadline);
    }
    p.y[static_cast<int64_t>(peer) * p.part + pos] = sum;
  }

  Test::pause(p.test, 1);
  if (wave != 0 && Test::kRearm != 0) {
    const pack ones = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    const int64_t at = (round + Test::kRearm) % kRounds * buffer + peer * p.part_max + pos;
    __builtin_nontemporal_store(ones, own + at);
    __builtin_nontemporal_store(ones, own + second + at);
  }
  if (threadIdx.x == 0) p.rounds[blockIdx.x] = (round + 1) % kRounds;
}

// Where position pos of rank r's slice goes in the gathered rows.
template <class P>
DCP8_DEVICE int64_t gathered(const P& p, int r, int pos) {
  return static_cast<int64_t>(pos / p.row) * (kWorld - 1) * p.row + static_cast<int64_t>(r) * p.row + pos;
}

// y [rows, kWorld * cols] := the ranks' x [rows, cols], side by side.
template <class Test>
__global__ __launch_bounds__(kThreads) void gather_kernel(const Push<Test> p) {
  __shared__ uint32_t s_round;
  if (threadIdx.x == 0) s_round = p.rounds[blockIdx.x];
  __syncthreads();
  const uint32_t round = s_round;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave), lane = threadIdx.x % kWave;
  const int peer = (p.rank + wave) % kWorld;
  const int pos = blockIdx.x * kWave + lane;
  const int64_t buffer = kWorld * p.part_max;
  pack* const own = p.inbox[p.rank];
  Test::pause(p.test, 0);
  if (pos < p.part) {
    pack v = canonical<Test>(p.x[pos]);
    if (wave != 0) {
      Test::put(p.test, p.inbox[peer] + round * buffer + p.rank * p.part_max + pos, v);
      v = poll<Test>(own + round * buffer + peer * p.part_max + pos, p.deadline);
    }
    p.y[gathered(p, peer, pos)] = v;
  }
  Test::pause(p.test, 1);
  if (wave != 0 && Test::kRearm != 0) {
    const pack ones = {0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu};
    __builtin_nontemporal_store(ones, own + (round + Test::kRearm) % kRounds * buffer + peer * p.part_max + pos);
  }
  if (threadIdx.x == 0) p.rounds[blockIdx.x] = (round + 1) % kRounds;
}

// ---- host

inline int64_t packs(const at::Tensor& t) {
  return t.numel() / kHalves;
}

template <class Test>
Push<Test> push_params(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& inboxes, const at::Tensor& rounds, int64_t part_max,
    int64_t part, int64_t rank, int64_t deadline) {
  TORCH_CHECK(rank >= 0 && rank < kWorld, "rank ", rank);
  TORCH_CHECK(part > 0 && part <= part_max, part, " packs a rank, the inbox holds ", part_max);
  TORCH_CHECK(part_max % kWave == 0 && rounds.numel() * kWave >= part_max, "a counter for every ", kWave, " positions");
  TORCH_CHECK(deadline > 0, "deadline ", deadline);
  dcp8::expect(rounds, at::kInt, {-1}, "rounds");
  Push<Test> p{};
  p.x = static_cast<const pack*>(x.data_ptr());
  p.y = static_cast<pack*>(y.data_ptr());
  dcp8::read_addresses(inboxes, p.inbox, "inboxes");
  p.rounds = static_cast<uint32_t*>(rounds.data_ptr());
  p.deadline = static_cast<uint64_t>(deadline);
  p.part_max = part_max;
  p.part = static_cast<int32_t>(part);
  p.rank = static_cast<int32_t>(rank);
  return p;
}

inline void expect_operands(const at::Tensor& x, const at::Tensor& y) {
  for (const at::Tensor* t : {&x, &y}) {
    TORCH_CHECK(t->is_cuda() && t->scalar_type() == at::kBFloat16 && t->is_contiguous(), "dense bf16 tensors on the GPU");
    dcp8::expect_aligned(*t, "an operand");
  }
  TORCH_CHECK(x.data_ptr() != y.data_ptr(), "the result needs memory of its own");
}

template <class Test>
void sum(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& inboxes, const at::Tensor& rounds, int64_t part_max,
    int64_t rank, int64_t deadline, typename Test::Args test = {}) {
  expect_operands(x, y);
  TORCH_CHECK(x.sizes() == y.sizes() && x.numel() % (kWorld * kHalves) == 0, "shape ", x.sizes());
  Push<Test> p = push_params<Test>(x, y, inboxes, rounds, part_max, packs(x) / kWorld, rank, deadline);
  p.test = test;
  dcp8::launch(sum_kernel<Test>, (p.part + kWave - 1) / kWave, kThreads, p);
}

inline void expect_gather(const at::Tensor& x, const at::Tensor& y) {
  expect_operands(x, y);
  TORCH_CHECK(
      x.dim() == 2 && y.dim() == 2 && y.size(0) == x.size(0) && y.size(1) == kWorld * x.size(1) &&
          x.size(1) % kHalves == 0,
      "a gather of ", x.sizes(), " into ", y.sizes());
}

template <class Test>
void gather(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& inboxes, const at::Tensor& rounds, int64_t part_max,
    int64_t rank, int64_t deadline, typename Test::Args test = {}) {
  expect_gather(x, y);
  Push<Test> p = push_params<Test>(x, y, inboxes, rounds, part_max, packs(x), rank, deadline);
  p.row = static_cast<int32_t>(x.size(1) / kHalves);
  p.test = test;
  dcp8::launch(gather_kernel<Test>, (p.part + kWave - 1) / kWave, kThreads, p);
}

}  // namespace coll
