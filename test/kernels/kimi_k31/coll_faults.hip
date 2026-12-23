// SPDX-License-Identifier: Apache-2.0
// The kernels of coll.h with random delays, and with the faults the format has to survive or the test has to see.
#include <torch/library.h>

#include "coll.h"

namespace {

enum Fault : int {
  kNone = 0,
  kRawData = 1,       // 0xffff goes out as it is
  kNoRearm = 2,       // the buffer of the last round is never reset
  kWrongRearm = 4,    // the next round's buffer is reset instead
  kLostStore = 8,     // one lane stores nothing, once armed
  kLateStore = 16,    // that lane stores 2 ms late
  kTornStore = 32,    // a pack goes out as two stores with a pause between them
  kFirstWord = 64,    // a pack counts as arrived with its first word
  kEarlyFlag = 128,   // pull: the flag goes ahead of the data
  kOneParity = 256,   // pull: one export buffer for all launches
  kLostFlag = 512,    // pull: one flag is never raised, once armed
};

// words: [0] armed, then a pause in clock ticks for each (block, place)
constexpr int kPauses = 4096;

template <int kFault>
struct Test {
  struct Args {
    const int32_t* words;
  };
  static constexpr bool kCanonical = !(kFault & kRawData);
  static constexpr int kRearm = kFault & kNoRearm ? 0 : kFault & kWrongRearm ? 1 : 2;
  static constexpr bool kFirstWordOnly = (kFault & kFirstWord) != 0;
  static constexpr bool kFlagFirst = (kFault & kEarlyFlag) != 0;
  static constexpr int kParities = kFault & kOneParity ? 1 : 2;

  static __device__ __forceinline__ void spin(uint64_t ticks) {
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    while (__builtin_amdgcn_s_memrealtime() - start < ticks) {
    }
  }
  static __device__ __forceinline__ bool chosen(const Args& a) {
    return blockIdx.x == 0 && threadIdx.x == 3 * coll::kWave + 5 && a.words[0] != 0;
  }
  static __device__ __forceinline__ void pause(const Args& a, int place) {
    spin(static_cast<uint64_t>(a.words[1 + (2 * blockIdx.x + place) % kPauses]));
  }
  static __device__ __forceinline__ void put(const Args& a, coll::pack* dst, coll::pack v) {
    if constexpr ((kFault & kLostStore) != 0) {
      if (chosen(a)) return;
    }
    if constexpr ((kFault & kLateStore) != 0) {
      if (chosen(a)) spin(200000);
    }
    if constexpr ((kFault & kTornStore) != 0) {
      uint64_t* words = reinterpret_cast<uint64_t*>(dst);
      __builtin_nontemporal_store(static_cast<uint64_t>(v[0]) | static_cast<uint64_t>(v[1]) << 32, words);
      spin(100);
      __builtin_nontemporal_store(static_cast<uint64_t>(v[2]) | static_cast<uint64_t>(v[3]) << 32, words + 1);
    } else {
      __builtin_nontemporal_store(v, dst);
    }
  }
  static __device__ __forceinline__ bool flag_lost(const Args& a) {
    return (kFault & kLostFlag) && blockIdx.x == 0 && threadIdx.x / coll::kWave == 3 && a.words[0] != 0;
  }
};

template <class F>
void with_words(const at::Tensor& words, F run) {
  dcp8::expect(words, at::kInt, {1 + kPauses}, "words");
  run(static_cast<const int32_t*>(words.data_ptr()));
}

void sum(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& inboxes, const at::Tensor& rounds, int64_t part_max,
    int64_t rank, int64_t deadline, const at::Tensor& words, int64_t fault) {
  with_words(words, [&](const int32_t* w) {
    switch (fault) {
#define CASE(F) \
  case F: return coll::sum<Test<F>>(x, y, inboxes, rounds, part_max, rank, deadline, {w})
      CASE(kNone);
      CASE(kRawData);
      CASE(kNoRearm);
      CASE(kWrongRearm);
      CASE(kLostStore);
      CASE(kLateStore);
      CASE(kTornStore);
      CASE(kTornStore | kFirstWord);
#undef CASE
      default: TORCH_CHECK(false, "no such fault: ", fault);
    }
  });
}

void push(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& inboxes, const at::Tensor& rounds, int64_t part_max,
    int64_t rank, int64_t deadline, const at::Tensor& words, int64_t fault) {
  with_words(words, [&](const int32_t* w) {
    switch (fault) {
      case kNone: return coll::push<Test<kNone>>(x, y, inboxes, rounds, part_max, rank, deadline, {w});
      case kNoRearm: return coll::push<Test<kNoRearm>>(x, y, inboxes, rounds, part_max, rank, deadline, {w});
      default: TORCH_CHECK(false, "no such fault: ", fault);
    }
  });
}

void pull(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& exports, const at::Tensor& flags,
    const at::Tensor& epochs, int64_t part_max, int64_t rank, int64_t deadline, const at::Tensor& words,
    int64_t fault) {
  with_words(words, [&](const int32_t* w) {
    switch (fault) {
#define CASE(F) \
  case F: return coll::pull<Test<F>>(x, y, exports, flags, epochs, part_max, rank, deadline, {w})
      CASE(kNone);
      CASE(kEarlyFlag);
      CASE(kOneParity);
      CASE(kLostFlag);
#undef CASE
      default: TORCH_CHECK(false, "no such fault: ", fault);
    }
  });
}

// This rank stands still for ticks[i] of the 100 MHz clock.
__global__ void stall_kernel(const int32_t* ticks, int i) {
  Test<kNone>::spin(static_cast<uint64_t>(ticks[i]));
}

void stall(const at::Tensor& ticks, int64_t i) {
  dcp8::expect(ticks, at::kInt, {-1}, "ticks");
  TORCH_CHECK(i >= 0 && i < ticks.numel(), "entry ", i);
  dcp8::launch(stall_kernel, 1, 1, static_cast<const int32_t*>(ticks.data_ptr()), static_cast<int>(i));
}

}  // namespace

DCP8_LIBRARY(TORCH_EXTENSION_NAME, m) {
  m.def("sum", sum);
  m.def("push", push);
  m.def("pull", pull);
  m.def("stall", stall);
}
