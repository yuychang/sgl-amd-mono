// SPDX-License-Identifier: Apache-2.0
#include <torch/library.h>

#include "coll.h"

namespace {

void sum(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& inboxes, const at::Tensor& rounds, int64_t part_max,
    int64_t rank, int64_t deadline) {
  coll::sum<coll::Serve>(x, y, inboxes, rounds, part_max, rank, deadline);
}

void push(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& inboxes, const at::Tensor& rounds, int64_t part_max,
    int64_t rank, int64_t deadline) {
  coll::push<coll::Serve>(x, y, inboxes, rounds, part_max, rank, deadline);
}

void pull(
    const at::Tensor& x, const at::Tensor& y, const at::Tensor& exports, const at::Tensor& flags,
    const at::Tensor& epochs, int64_t part_max, int64_t rank, int64_t deadline) {
  coll::pull<coll::Serve>(x, y, exports, flags, epochs, part_max, rank, deadline);
}

}  // namespace

DCP8_LIBRARY(TORCH_EXTENSION_NAME, m) {
  m.def("sum", sum);
  m.def("push", push);
  m.def("pull", pull);
}
