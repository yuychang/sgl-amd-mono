#include <hip/hip_runtime.h>

namespace {
using Pack = __bf16 __attribute__((ext_vector_type(8)));
using Words = unsigned __attribute__((ext_vector_type(4)));

__global__ void order_scales(const Words* scales, const int* indices, const int* valid, int tokens, unsigned* out) {
    int tile = blockIdx.x * 2 + threadIdx.x / 128;
    int row = threadIdx.x % 16;
    int chunk = threadIdx.x / 16 % 8;
    if (tile * 32 >= valid[0] || chunk >= 7) return;
    int first = indices[tile * 32 + row] & 0xffffff;
    int second = indices[tile * 32 + row + 16] & 0xffffff;
    Words lower = first < tokens ? scales[first * 7 + chunk] : Words{};
    Words upper = second < tokens ? scales[second * 7 + chunk] : Words{};
    #pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        #pragma unroll
        for (int col = 0; col < 4; ++col) {
            unsigned even = __builtin_amdgcn_perm(upper[pair * 2], lower[pair * 2], 0x05010400u + (col / 2) * 0x02020202u);
            unsigned odd = __builtin_amdgcn_perm(upper[pair * 2 + 1], lower[pair * 2 + 1], 0x05010400u + (col / 2) * 0x02020202u);
            unsigned word = __builtin_amdgcn_perm(odd, even, (col % 2) ? 0x07060302u : 0x05040100u);
            out[tile * 896 + chunk * 128 + pair * 64 + col * 16 + row] = word;
        }
    }
}

template<int Waves>
__global__ __launch_bounds__(Waves * 64) void send_parts(
    Pack* const* peers, int rank, int local, int tokens, const Pack* values,
    const int* positions, const float* weights, int rows) {
    int row = blockIdx.x / 8;
    int owner = (blockIdx.x % 8) ^ (row % 8) ^ rank;
    int token = owner * local + row;
    Pack* dest = peers[owner] + (rank * local + row) * 448;
    if (token >= tokens) {
        for (int col = threadIdx.x; col < 448; col += Waves * 64) dest[col] = Pack{};
    } else {
        auto source = __builtin_amdgcn_make_buffer_rsrc(const_cast<Pack*>(values), 0, unsigned(rows) * 7168u, 0x20000);
        unsigned offsets[16];
        float factors[16];
        #pragma unroll
        for (int slot = 0; slot < 16; ++slot) {
            offsets[slot] = positions[token * 16 + slot] * 1024u;
            factors[slot] = weights[token * 16 + slot];
        }
        for (int col = threadIdx.x; col < 448; col += Waves * 64) {
            unsigned base = ((col / 64) * unsigned(rows) * 64 + col % 64) * 16;
            float sum[8] = {};
            #pragma unroll
            for (int slot = 0; slot < 16; ++slot) {
                Words raw = __builtin_bit_cast(Words, __builtin_amdgcn_raw_buffer_load_b128(source, base + offsets[slot], 0, 2));
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    sum[pair * 2] += factors[slot] * __builtin_bit_cast(float, raw[pair] << 16);
                    sum[pair * 2 + 1] += factors[slot] * __builtin_bit_cast(float, raw[pair] & 0xffff0000u);
                }
            }
            Pack result;
            #pragma unroll
            for (int item = 0; item < 8; ++item) result[item] = __bf16(sum[item]);
            dest[col] = result;
        }
    }
    __builtin_amdgcn_s_waitcnt(0x0f70);
}

__global__ void publish_inbox() {
    __threadfence_system();
}

__global__ void sum_parts(const Pack* inbox, Pack* output, int count) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    Pack parts[8];
    #pragma unroll
    for (int src = 0; src < 8; ++src) parts[src] = inbox[src * count + index];
    #pragma unroll
    for (int stride = 4; stride; stride >>= 1) {
        #pragma unroll
        for (int src = 0; src < stride; ++src) parts[src] += parts[src + stride];
    }
    output[index] = parts[0];
}
}

extern "C" int reorder(const Words* scales, const int* indices, const int* valid, int tokens, int rows,
                       unsigned* out, hipStream_t stream) {
    order_scales<<<(rows + 63) / 64, 256, 0, stream>>>(scales, indices, valid, tokens, out);
    return hipGetLastError();
}

extern "C" int send_parts_to_owners(Pack* const* peers, int rank, int tokens, const Pack* values,
                                    const int* positions, const float* weights, int rows, int waves, hipStream_t stream) {
    int local = (tokens + 7) / 8;
    if (waves == 4)
        send_parts<4><<<local * 8, 256, 0, stream>>>(peers, rank, local, tokens, values, positions, weights, rows);
    else if (waves == 7)
        send_parts<7><<<local * 8, 448, 0, stream>>>(peers, rank, local, tokens, values, positions, weights, rows);
    else
        return hipErrorInvalidValue;
    auto status = hipGetLastError();
    if (status != hipSuccess) return status;
    publish_inbox<<<1, 64, 0, stream>>>();
    return hipGetLastError();
}

extern "C" int collect(const Pack* inbox, Pack* output, int local, hipStream_t stream) {
    int count = local * 448;
    sum_parts<<<(count + 255) / 256, 256, 0, stream>>>(inbox, output, count);
    return hipGetLastError();
}
