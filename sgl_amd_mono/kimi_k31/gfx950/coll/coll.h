// SPDX-License-Identifier: Apache-2.0
// Small all-reduces and all-gathers of a decode step over 8 GPUs (wave64).
//
// sum_kernel is aiter's lamportAllReduceTwoShotWaveSplit (https://github.com/ROCm/aiter at 014f81208, MIT License,
// Copyright (C) 2024-2026, Advanced Micro Devices, Inc.: csrc/include/custom_all_reduce.cuh) with a deadline in its waits.
//
// sum, push: data are their own signal. A rank stores 16-byte packs into its peers' inboxes (uncached memory) and polls
// its own. An inbox starts as all ones; real data never holds the half-word 0xffff (canonical), so a pack has arrived
// once none of its half-words is 0xffff, in whatever pieces it lands.
// Rounds: a block counts its launches, and round c uses buffer c % 3 and re-arms the buffer of round c - 1. No rank ends
// round c without every peer's data of round c, so ranks are at most one round apart: buffer c - 1 has been read, and
// nobody writes it again before round c + 2, which needs this rank's round c + 1, sent after the re-arm. A block covers
// the same kWave positions in every launch and re-arms all of them, so launches of different sizes share an inbox.
// A block waits only for the blocks of its own index on the other ranks, so a launch may have more blocks than fit.
//
// pull: a rank copies its slice to its export buffer, waits until the stores are acknowledged, raises a flag at every
// peer, and reads theirs behind their flags. The grid is fixed, so all blocks count alike and the launch has one parity.
// Behind a flag a stale line would pass for data, so the copies go at system scope. The other two poll for the data
// themselves, with loads that would never end if a cache could serve them.
//
// The launches on one inbox or export must come in one order, the same on every rank: one stream.
#pragma once

#include "device.h"

namespace coll {

using dcp8::kWorld;

inline constexpr int kWave = 64;
inline constexpr int kThreads = kWorld * kWave;
inline constexpr int kRounds = 3;
inline constexpr int kHalves = 8;  // bf16 in a pack
inline constexpr int kPullBlocks = 256;
inline constexpr int kPullAhead = 4;  // packs a lane has in flight
inline constexpr int kCheckPolls = 64;

using pack = uint32_t __attribute__((__vector_size__(16)));

// What a launch does besides: nothing. The kernel test has another one, with delays and planted faults.
struct Serve {
  struct Args {};
  static constexpr bool kCanonical = true;       // rewrite 0xffff before a store
  static constexpr int kRearm = 2;               // the buffer re-armed is round + kRearm; 0: none
  static constexpr bool kFirstWordOnly = false;  // a pack counts as arrived with its first word
  static constexpr bool kFlagFirst = false;      // pull: the flag goes ahead of the data
  static constexpr int kParities = 2;            // pull: copies of the export buffer
  static __device__ __forceinline__ void pause(const Args&, int) {}
  static __device__ __forceinline__ void put(const Args&, pack* dst, pack v) { __builtin_nontemporal_store(v, dst); }
  static __device__ __forceinline__ bool flag_lost(const Args&) { return false; }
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

template <class Test>
struct Pull {
  const pack* __restrict__ x;
  pack* __restrict__ y;
  pack* exports[kWorld];  // [kParities][part_max]
  uint32_t* flags[kWorld];  // [kWorld source ranks][kPullBlocks]
  int32_t* __restrict__ epochs;  // [kPullBlocks], rank-local
  uint64_t deadline;
  int64_t part_max;
  int32_t part;
  int32_t row;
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

DCP8_DEVICE void trap_after(uint32_t polls, uint64_t& start, uint64_t deadline) {
  if (polls % kCheckPolls != 0) return;
  const uint64_t now = __builtin_amdgcn_s_memrealtime();
  if (start == 0) {
    start = now;
  } else if (now - start > deadline) {
    __builtin_trap();
  }
}

template <class Test>
DCP8_DEVICE pack poll(const pack* slot, uint64_t deadline) {
  uint64_t start = 0;
  uint32_t polls = 0;
  for (;;) {
    asm volatile("" ::: "memory");  // or the load leaves the loop
    const pack v = __builtin_nontemporal_load(slot);
    uint32_t wait = unset(v[0]);
    if constexpr (!Test::kFirstWordOnly) wait |= unset(v[1]) | unset(v[2]) | unset(v[3]);
    if (wait == 0) return v;
    trap_after(++polls, start, deadline);
  }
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
__global__ __launch_bounds__(kThreads) void push_kernel(const Push<Test> p) {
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

template <class T>
DCP8_DEVICE void store_sys(T* dst, T v) {
  __hip_atomic_store(dst, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

template <class T>
DCP8_DEVICE T load_sys(const T* src) {
  return __hip_atomic_load(src, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

DCP8_DEVICE void store_sys(pack* dst, pack v) {
  asm volatile("global_store_dwordx4 %0, %1, off sc0 sc1" : : "v"(dst), "v"(v) : "memory");
}

DCP8_DEVICE pack load_sys(const pack* src) {
  pack v;
  asm volatile("global_load_dwordx4 %0, %1, off sc0 sc1" : "=v"(v) : "v"(src) : "memory");
  return v;
}

// Waits until this wave's loads and stores are done, those in asm too, which the compiler does not see.
DCP8_DEVICE void wait_memory() {
  asm volatile("" ::: "memory");
  __builtin_amdgcn_s_waitcnt(0x0f70);  // vmcnt(0), other counters untouched
  asm volatile("" ::: "memory");
}

// The same gather, for slices that would cost more to store seven times than to read once from each peer.
template <class Test>
__global__ __launch_bounds__(kThreads) void pull_kernel(const Pull<Test> p) {
  const int bid = blockIdx.x;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave), lane = threadIdx.x % kWave;
  const int peer = (p.rank + wave) % kWorld;
  constexpr int kStride = kPullBlocks * kWave;
  const uint32_t flag = dcp8::next_flag(p.epochs[bid]);
  const int64_t half_of = flag % Test::kParities * p.part_max;
  pack* const mine = p.exports[p.rank] + half_of;
  const auto raise = [&] {
    if (lane == 0 && !Test::flag_lost(p.test)) store_sys(p.flags[peer] + p.rank * kPullBlocks + bid, flag);
  };
  if constexpr (Test::kFlagFirst) raise();
  Test::pause(p.test, 0);
  for (int at = bid * kWave + lane + wave * kStride; at < p.part; at += kWorld * kStride)
    store_sys(mine + at, p.x[at]);
  wait_memory();
  __syncthreads();
  if constexpr (!Test::kFlagFirst) raise();

  if (lane == 0 && wave != 0) {
    uint64_t start = 0;
    uint32_t polls = 0;
    while (static_cast<int32_t>(load_sys(p.flags[p.rank] + peer * kPullBlocks + bid) - flag) < 0)
      trap_after(++polls, start, p.deadline);
  }
  asm volatile("" ::: "memory");
  Test::pause(p.test, 1);
  const pack* const theirs = wave == 0 ? p.x : p.exports[peer] + half_of;
  for (int at = bid * kWave + lane; at < p.part; at += kPullAhead * kStride) {
    pack v[kPullAhead];
#pragma unroll
    for (int i = 0; i < kPullAhead; ++i) v[i] = load_sys(theirs + min(at + i * kStride, p.part - 1));
    wait_memory();
#pragma unroll
    for (int i = 0; i < kPullAhead; ++i)
      if (at + i * kStride < p.part) p.y[gathered(p, peer, at + i * kStride)] = v[i];
  }
  if (threadIdx.x == 0) p.epochs[bid] = static_cast<int32_t>(flag);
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
void push(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& inboxes, const at::Tensor& rounds, int64_t part_max,
    int64_t rank, int64_t deadline, typename Test::Args test = {}) {
  expect_gather(x, y);
  Push<Test> p = push_params<Test>(x, y, inboxes, rounds, part_max, packs(x), rank, deadline);
  p.row = static_cast<int32_t>(x.size(1) / kHalves);
  p.test = test;
  dcp8::launch(push_kernel<Test>, (p.part + kWave - 1) / kWave, kThreads, p);
}

template <class Test>
void pull(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& exports, const at::Tensor& flags,
    const at::Tensor& epochs, int64_t part_max, int64_t rank, int64_t deadline, typename Test::Args test = {}) {
  expect_gather(x, y);
  TORCH_CHECK(rank >= 0 && rank < kWorld, "rank ", rank);
  TORCH_CHECK(packs(x) > 0 && packs(x) <= part_max, packs(x), " packs, the export buffer holds ", part_max);
  TORCH_CHECK(deadline > 0, "deadline ", deadline);
  dcp8::expect(epochs, at::kInt, {kPullBlocks}, "epochs");
  Pull<Test> p{};
  p.x = static_cast<const pack*>(x.data_ptr());
  p.y = static_cast<pack*>(y.data_ptr());
  dcp8::read_addresses(exports, p.exports, "exports");
  dcp8::read_addresses(flags, p.flags, "flags");
  p.epochs = static_cast<int32_t*>(epochs.data_ptr());
  p.deadline = static_cast<uint64_t>(deadline);
  p.part_max = part_max;
  p.part = static_cast<int32_t>(packs(x));
  p.row = static_cast<int32_t>(x.size(1) / kHalves);
  p.rank = static_cast<int32_t>(rank);
  p.test = test;
  dcp8::launch(pull_kernel<Test>, kPullBlocks, kThreads, p);
}

}  // namespace coll
