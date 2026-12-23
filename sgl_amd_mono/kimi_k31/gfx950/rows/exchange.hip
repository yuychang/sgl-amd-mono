// SPDX-License-Identifier: Apache-2.0
// The exchange in front of o_proj on a prefill batch's row shards, in one launch (gfx950): every rank holds all rows
// of its own heads' outputs, and leaves with its own rows of every rank's.
//   1. The first blocks copy the rows the other ranks own into this rank's uncached peer memory, a task of 16 rows of
//      one owner at a time. When a task's stores are acknowledged they raise its flag at the owner.
//   2. The last blocks wait for a task's flag and read its rows from the rank that holds them. The rows this rank holds
//      itself are read from the input.
// A copying block never waits, and the waiting blocks have the highest indices: they are dispatched last, so no copy
// waits for a compute unit behind them.
// The peer memory is read and written at system scope only: a plain load may hit an old copy in the compute unit's L1.
#include <algorithm>
#include <cstdint>

#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

#ifndef C10_HIP_KERNEL_LAUNCH_CHECK
#define C10_HIP_KERNEL_LAUNCH_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()
#endif

namespace {

constexpr int kWorld = 8;
constexpr int kColumns = 1536;                 // a rank's heads, bf16
constexpr int kRowVecs = kColumns * 2 / 16;    // 16-byte vectors a row
constexpr int kTaskRows = 16;
constexpr int kThreads = 512;
constexpr int kLaneVecs = kTaskRows * kRowVecs / kThreads;  // of a task, one lane's
constexpr int kMaxTokens = 16384;
constexpr int kMaxTasks = kMaxTokens / kWorld / kTaskRows;  // of one owner
static_assert(kLaneVecs * kThreads == kTaskRows * kRowVecs);

using Vec = uint32_t __attribute__((ext_vector_type(4)));

// A rank's peer memory: a half of `rows` for each parity of the epoch. A rank one launch ahead writes the other half,
// and it cannot be two ahead because its own launch waits for every rank.
struct Peer {
  uint32_t flags[kWorld][kMaxTasks];  // [holder][task]: the last epoch whose rows of mine the holder has ready
  Vec rows[2][kMaxTokens][kRowVecs];  // the holder's heads, rows in token order
};

struct Params {
  const Vec* core;     // [tokens, kRowVecs]
  Vec* out;            // [own rows, kWorld, kRowVecs]
  Peer* peer[kWorld];  // as this process maps them
  int tokens;
  int rank;
  int copy_blocks;
  uint32_t epoch;
  uint64_t deadline;  // of a wait, in 100 MHz ticks

  __device__ int shard_rows() const { return (tokens + kWorld - 1) / kWorld; }
  // of the rows `owner` keeps, those that are tokens
  __device__ int owned(int owner) const {
    const int left = tokens - owner * shard_rows();
    return left < 0 ? 0 : left < shard_rows() ? left : shard_rows();
  }
};

// `offset` in bytes from `base`, which is one value for the block.
__device__ __forceinline__ void store_sys(Vec* base, uint32_t offset, Vec v) {
  asm volatile("global_store_dwordx4 %0, %1, %2 sc0 sc1" : : "v"(offset), "v"(v), "s"(base) : "memory");
}

__device__ __forceinline__ Vec load_sys(const Vec* base, uint32_t offset) {
  Vec v;
  asm volatile("global_load_dwordx4 %0, %1, %2 sc0 sc1" : "=v"(v) : "v"(offset), "s"(base) : "memory");
  return v;
}

__device__ __forceinline__ Vec load(const Vec* base, uint32_t offset) {
  Vec v;
  asm volatile("global_load_dwordx4 %0, %1, %2" : "=v"(v) : "v"(offset), "s"(base) : "memory");
  return v;
}

// Until the wave's own loads and stores are done, which the compiler does not see in the asm above (vmcnt 0, the
// other counters untouched).
__device__ __forceinline__ void wait_memory() {
  asm volatile("" ::: "memory");
  __builtin_amdgcn_s_waitcnt(0x0f70);
  asm volatile("" ::: "memory");
}

__device__ void copy_task(const Params& p, int owner, int task) {
  const int vecs = min(kTaskRows, p.owned(owner) - task * kTaskRows) * kRowVecs;
  if (vecs <= 0) return;
  const uint32_t first = static_cast<uint32_t>(owner * p.shard_rows() + task * kTaskRows) * kRowVecs;
  Peer& mine = *p.peer[p.rank];
  Vec* held = &mine.rows[p.epoch & 1][0][0];
  Vec v[kLaneVecs];
#pragma unroll
  for (int i = 0; i < kLaneVecs; ++i) {
    const int at = i * kThreads + threadIdx.x;
    if (at < vecs) v[i] = load(p.core, (first + at) * sizeof(Vec));
  }
  wait_memory();
#pragma unroll
  for (int i = 0; i < kLaneVecs; ++i) {
    const int at = i * kThreads + threadIdx.x;
    if (at < vecs) store_sys(held, (first + at) * sizeof(Vec), v[i]);
  }
  wait_memory();
  __syncthreads();
  if (threadIdx.x == 0) {
    __hip_atomic_store(&p.peer[owner]->flags[p.rank][task], p.epoch, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  }
}

// One lane decides for the block; the others wait at the barrier behind it. A rank that never comes stops the launch:
// every rank waits for every other, so each stops by itself.
__device__ void wait_for(const uint32_t* flag, uint32_t epoch, uint64_t deadline) {
  if (threadIdx.x == 0) {
    const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
    while (static_cast<int32_t>(__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) - epoch) < 0) {
      // not __builtin_trap(): the compiler moves that one behind the loop over the tasks
      if (__builtin_amdgcn_s_memrealtime() - t0 > deadline) asm volatile("s_trap 2");
      __builtin_amdgcn_s_sleep(1);
    }
  }
  __syncthreads();
}

__device__ void read_task(const Params& p, int holder, int task) {
  const int vecs = min(kTaskRows, p.owned(p.rank) - task * kTaskRows) * kRowVecs;
  if (vecs <= 0) return;
  const uint32_t first = static_cast<uint32_t>(p.rank * p.shard_rows() + task * kTaskRows) * kRowVecs;
  const bool here = holder == p.rank;
  if (!here) wait_for(&p.peer[p.rank]->flags[holder][task], p.epoch, p.deadline);
  const Vec* held = &p.peer[holder]->rows[p.epoch & 1][0][0];
  Vec v[kLaneVecs];
#pragma unroll
  for (int i = 0; i < kLaneVecs; ++i) {
    const int at = i * kThreads + threadIdx.x;
    if (at < vecs) v[i] = here ? load(p.core, (first + at) * sizeof(Vec)) : load_sys(held, (first + at) * sizeof(Vec));
  }
  wait_memory();
#pragma unroll
  for (int i = 0; i < kLaneVecs; ++i) {
    const int at = i * kThreads + threadIdx.x;
    if (at < vecs) p.out[((task * kTaskRows + at / kRowVecs) * kWorld + holder) * kRowVecs + at % kRowVecs] = v[i];
  }
}

__global__ __launch_bounds__(kThreads) void exchange_kernel(const Params p) {
  const int tasks = (p.shard_rows() + kTaskRows - 1) / kTaskRows * kWorld;
  const int block = blockIdx.x;
  if (block < p.copy_blocks) {
    for (int t = block; t < tasks; t += p.copy_blocks) {
      if (t % kWorld != p.rank) copy_task(p, t % kWorld, t / kWorld);
    }
  } else {
    const int step = gridDim.x - p.copy_blocks;
    for (int t = block - p.copy_blocks; t < tasks; t += step) read_task(p, t % kWorld, t / kWorld);
  }
}

// ---- host

int64_t peer_bytes() { return sizeof(Peer); }

void expect(const at::Tensor& t, at::ScalarType dtype, at::IntArrayRef shape, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.scalar_type() == dtype && t.is_contiguous(), name, " must be a dense GPU tensor of ", dtype);
  TORCH_CHECK(t.sizes() == shape, name, " has shape ", t.sizes(), ", not ", shape);
  TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % sizeof(Vec) == 0, name, " is not 16-byte aligned");
}

// core: [tokens, 1536] bf16, this rank's heads of every row. out: [own rows, 12288] bf16, every rank's heads of the rows
// this rank keeps. peers: the ranks' peer memories (peer_bytes() each, zeroed at first), int64 on the CPU.
// epoch: 1, 2, ... in every rank's launches alike. deadline_s: how long a rank waits for another before it stops.
void run(
    const at::Tensor& core, const at::Tensor& out, const at::Tensor& peers, int64_t epoch, int64_t rank,
    int64_t copy_blocks, int64_t read_blocks, double deadline_s) {
  const int64_t tokens = core.size(0);
  TORCH_CHECK(tokens > 0 && tokens <= kMaxTokens, "too many rows: ", tokens);
  TORCH_CHECK(rank >= 0 && rank < kWorld, "rank ", rank);
  TORCH_CHECK(copy_blocks > 0 && read_blocks > 0, copy_blocks, " and ", read_blocks, " blocks");
  TORCH_CHECK(
      peers.device().is_cpu() && peers.scalar_type() == at::kLong && peers.numel() == kWorld && peers.is_contiguous(),
      "peers must be ", kWorld, " int64 addresses on the CPU");
  Params p{};
  p.tokens = static_cast<int>(tokens);
  p.rank = static_cast<int>(rank);
  const int64_t shard = (tokens + kWorld - 1) / kWorld;
  const int64_t own = std::clamp<int64_t>(tokens - rank * shard, 0, shard);
  expect(core, at::kBFloat16, {tokens, kColumns}, "core");
  expect(out, at::kBFloat16, {own, kWorld * kColumns}, "out");
  p.core = static_cast<const Vec*>(core.data_ptr());
  p.out = static_cast<Vec*>(out.data_ptr());
  for (int r = 0; r < kWorld; ++r) p.peer[r] = reinterpret_cast<Peer*>(peers.data_ptr<int64_t>()[r]);
  p.copy_blocks = static_cast<int>(copy_blocks);
  p.epoch = static_cast<uint32_t>(epoch);
  p.deadline = static_cast<uint64_t>(deadline_s * 1e8);
  hipLaunchKernelGGL(
      exchange_kernel, dim3(static_cast<uint32_t>(copy_blocks + read_blocks)), dim3(kThreads), 0,
      at::hip::getCurrentHIPStreamMasqueradingAsCUDA(), p);
  C10_HIP_KERNEL_LAUNCH_CHECK();
}

}  // namespace

TORCH_LIBRARY_FRAGMENT(TORCH_EXTENSION_NAME, m) {
  m.def("peer_bytes", peer_bytes);
  m.def("exchange", run);
}
