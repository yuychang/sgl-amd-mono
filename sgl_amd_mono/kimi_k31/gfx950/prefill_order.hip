#include <hip/hip_runtime.h>

namespace {
using Block = __bf16 __attribute__((ext_vector_type(8)));
using Acc = float __attribute__((ext_vector_type(8)));

__global__ void reduce_like_peer(const Block* parts, const unsigned* plan, Block* out, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    unsigned order = plan[index / 32];
    if (order == 0xffffffffu) {
        Acc result = __builtin_convertvector(parts[index], Acc);
        #pragma unroll
        for (int rank = 1; rank < 8; ++rank)
            result += __builtin_convertvector(parts[rank * count + index], Acc);
        out[index] = __builtin_convertvector(result, Block);
    } else {
        Block src[8];
        #pragma unroll
        for (int step = 0; step < 8; ++step)
            src[step] = parts[((order >> (3 * step)) & 7) * count + index];
        Block result = src[0];
        #pragma unroll
        for (int step = 1; step < 8; ++step) result += src[step];
        out[index] = result;
    }
}
}

extern "C" int same_order(const Block* parts, const unsigned* plan, Block* out, int rows, hipStream_t stream) {
    int count = rows * 448;
    reduce_like_peer<<<(count + 255) / 256, 256, 0, stream>>>(parts, plan, out, count);
    return hipGetLastError();
}
