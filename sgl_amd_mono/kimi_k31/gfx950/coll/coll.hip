// SPDX-License-Identifier: Apache-2.0
#include <torch/library.h>

#include "coll.h"

namespace {

void sum(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& inboxes, const at::Tensor& rounds, int64_t part_max,
    int64_t rank, int64_t deadline) {
  coll::sum<coll::Serve>(x, y, inboxes, rounds, part_max, rank, deadline);
}

void gather(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& inboxes, const at::Tensor& rounds, int64_t part_max,
    int64_t rank, int64_t deadline) {
  coll::gather<coll::Serve>(x, y, inboxes, rounds, part_max, rank, deadline);
}

}  // namespace

DCP8_LIBRARY(TORCH_EXTENSION_NAME, m) {
  m.def("sum", sum);
  m.def("gather", gather);
}
