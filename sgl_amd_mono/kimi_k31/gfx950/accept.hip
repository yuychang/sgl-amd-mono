#include <torch/library.h>
#include <ATen/ATen.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#include <hip/hip_runtime.h>

namespace k31 {

struct Vector {
  void* data;
  int64_t stride;
  bool wide;

  __device__ int64_t read(int row, int col = 0) const {
    const int64_t offset = row * stride + col;
    return wide ? static_cast<int64_t*>(data)[offset] : static_cast<int32_t*>(data)[offset];
  }

  __device__ void write(int row, int64_t value) const {
    if (wide) static_cast<int64_t*>(data)[row] = value;
    else static_cast<int32_t*>(data)[row] = value;
  }
};

__global__ void k31_pack_accept(
    Vector correct, Vector trim, Vector prefix, Vector draft, Vector bonus, const float* values,
    const int32_t* indices, int64_t interval, int32_t* lengths, int32_t* trims, Vector next,
    int64_t* tokens, int64_t* last, int64_t* track) {
  const int row = blockIdx.x, lane = threadIdx.x;
  int64_t token;
  if (values != nullptr) {
    float best = values[row * 64 + lane];
    int choice = indices[row * 64 + lane];
    #pragma unroll
    for (int bit = 32; bit; bit >>= 1) {
      const float other = __shfl_xor(best, bit, 64);
      const int alt = __shfl_xor(choice, bit, 64);
      if (other > best || (other == best && alt < choice)) {
        best = other;
        choice = alt;
      }
    }
    token = choice;
    if (lane == 0) bonus.write(row, token);
  } else {
    token = bonus.read(row);
  }
  const int count = correct.read(row);
  if (lane < 6) tokens[6 * row + lane] = lane == count ? token : lane < count ? draft.read(row, lane) : 0;
  if (lane == 0) {
    const int64_t begin = prefix.read(row), end = begin + count + 1;
    lengths[row] = count + 1;
    trims[row] = trim.read(row);
    next.write(row, end);
    last[row] = count;
    track[row] = interval && end / interval != begin / interval ? end / interval * interval - begin - 1 : -1;
  }
}

void pack_accept(
    const at::Tensor& correct, const at::Tensor& trim, const at::Tensor& prefix, const at::Tensor& draft,
    const at::Tensor& bonus, const at::Tensor& values, const at::Tensor& indices, int64_t interval,
    const at::Tensor& lengths, const at::Tensor& trims, const at::Tensor& next, const at::Tensor& tokens,
    const at::Tensor& last, const at::Tensor& track) {
  const int64_t rows = correct.numel();
  TORCH_CHECK(rows > 0 && rows <= 18 && interval >= 0 && correct.is_cuda());
  auto check = [&](const at::Tensor& item, int64_t count) {
    TORCH_CHECK(item.device() == correct.device() && item.numel() == count && item.is_contiguous());
  };
  for (const auto* item : {&correct, &trim, &prefix, &bonus, &lengths, &trims, &next, &last, &track}) check(*item, rows);
  check(tokens, rows * 6);
  TORCH_CHECK(draft.device() == correct.device() && draft.dim() == 2 && draft.size(0) == rows && draft.size(1) == 5 && draft.stride(1) == 1);
  const bool reduce = values.numel() != 0;
  check(values, reduce ? rows * 64 : 0);
  check(indices, values.numel());
  auto vec = [](const at::Tensor& item) {
    TORCH_CHECK(item.scalar_type() == at::kInt || item.scalar_type() == at::kLong);
    return Vector{item.data_ptr(), item.stride(0), item.scalar_type() == at::kLong};
  };
  hipLaunchKernelGGL(k31_pack_accept, dim3(rows), dim3(64), 0, at::hip::getCurrentHIPStreamMasqueradingAsCUDA(),
                     vec(correct), vec(trim), vec(prefix), vec(draft), vec(bonus), reduce ? values.data_ptr<float>() : nullptr,
                     reduce ? indices.data_ptr<int32_t>() : nullptr, interval, lengths.data_ptr<int32_t>(),
                     trims.data_ptr<int32_t>(), vec(next), tokens.data_ptr<int64_t>(), last.data_ptr<int64_t>(), track.data_ptr<int64_t>());
  C10_HIP_CHECK(hipGetLastError());
}

}

#define K31_LIBRARY(NAME, MODULE) TORCH_LIBRARY_FRAGMENT(NAME, MODULE)
K31_LIBRARY(TORCH_EXTENSION_NAME, module) {
  module.def("pack_accept", k31::pack_accept);
}
