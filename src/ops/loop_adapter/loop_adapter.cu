#include "infernix/ops/loop_adapter.h"
#include "core/device.h"
#include <cuda_bf16.h>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;
constexpr int kThreads = 256;

__device__ __forceinline__ float block_sum(float v, float* scratch) {
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, o); }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads(); // scratch may still be read by a previous call
    if (lane == 0) { scratch[warp] = v; }
    __syncthreads();
    float total = 0.0F;
    if (warp == 0) {
        total = lane < (blockDim.x >> 5) ? scratch[lane] : 0.0F;
        for (int o = 16; o > 0; o >>= 1) { total += __shfl_xor_sync(0xffffffffu, total, o); }
        if (lane == 0) { scratch[0] = total; }
    }
    __syncthreads();
    return scratch[0];
}

// One block per (column t = blockIdx.x, stream s = blockIdx.y); H values per row, strided by blockDim.
__global__ void entry_prep_kernel(const bf16* __restrict__ anchor, const bf16* __restrict__ s_prev,
                                  const float* __restrict__ norm_s, const float* __restrict__ norm_a, int H, int S,
                                  long long col_stride, long long cat_stride, bf16* __restrict__ cat,
                                  float* __restrict__ stats) {
    __shared__ float scratch[32];
    const int t = blockIdx.x, s = blockIdx.y;
    const bf16* a  = anchor + t * col_stride + static_cast<long long>(s) * H;
    const bf16* sp = s_prev + t * col_stride + static_cast<long long>(s) * H;
    float sa = 0.0F, ss = 0.0F;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float av = __bfloat162float(a[d]), sv = __bfloat162float(sp[d]);
        sa += av * av;
        ss += sv * sv;
    }
    sa = block_sum(sa, scratch);
    ss = block_sum(ss, scratch);
    const float inv_a = rsqrtf(sa / H + kLoopEps), inv_s = rsqrtf(ss / H + kLoopEps);
    const float rms_a = sqrtf(sa / H + kLoopEps);
    const long long W = static_cast<long long>(S) * H;
    bf16* cat_col     = cat + t * cat_stride;
    float sn          = 0.0F;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const int i    = s * H + d;
        const float ns = __bfloat162float(sp[d]) * inv_s * (1.0F + norm_s[i]);
        const float na = __bfloat162float(a[d]) * inv_a * (1.0F + norm_a[i]);
        sn += ns * ns;
        cat_col[i]     = __float2bfloat16_rn(ns);
        cat_col[W + i] = __float2bfloat16_rn(na);
    }
    sn = block_sum(sn, scratch);
    if (threadIdx.x == 0) {
        float* st = stats + (static_cast<long long>(t) * S + s) * 4;
        st[0]     = inv_s;
        st[1]     = rms_a;
        st[2]     = sqrtf(sn / H + kLoopEps);
        st[3]     = 0.0F;
    }
}

__global__ void entry_finish_kernel(const bf16* __restrict__ anchor, const bf16* __restrict__ s_prev,
                                    const float* __restrict__ norm_s, const float* __restrict__ stats,
                                    const float* __restrict__ delta, const float* __restrict__ gs,
                                    const float* __restrict__ gm, int H, int S, long long col_stride,
                                    long long delta_stride, long long out_stride, bf16* __restrict__ out) {
    __shared__ float scratch[32];
    const int t = blockIdx.x, s = blockIdx.y;
    const float* dl = delta + t * delta_stride + static_cast<long long>(s) * H;
    float sd        = 0.0F;
    for (int d = threadIdx.x; d < H; d += blockDim.x) { sd += dl[d] * dl[d]; }
    sd                = block_sum(sd, scratch);
    const float rms_d = sqrtf(sd / H + kLoopEps);
    const float* st   = stats + (static_cast<long long>(t) * S + s) * 4;
    const float inv_s = st[0], rms_a = st[1], rms_ns = st[2];
    const float s_scale = rms_a / rms_ns, d_scale = rms_a / rms_d;
    const bf16* a  = anchor + t * col_stride + static_cast<long long>(s) * H;
    const bf16* sp = s_prev + t * col_stride + static_cast<long long>(s) * H;
    bf16* o        = out + t * out_stride + static_cast<long long>(s) * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const int i     = s * H + d;
        const float af  = __bfloat162float(a[d]);
        const float ns  = __bfloat162float(sp[d]) * inv_s * (1.0F + norm_s[i]);
        const float hat = ns * s_scale;
        const float v   = af + gs[i] * (hat - af) + gm[i] * (dl[d] * d_scale);
        o[d]            = __float2bfloat16_rn(v);
    }
}

__global__ void mixer_prep_kernel(const bf16* __restrict__ m, const float* __restrict__ norm, int H, int S,
                                  long long col_stride, long long u_stride, bf16* __restrict__ u) {
    __shared__ float scratch[32];
    const int t = blockIdx.x, s = blockIdx.y;
    const bf16* mr = m + t * col_stride + static_cast<long long>(s) * H;
    float sm       = 0.0F;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float v = __bfloat162float(mr[d]);
        sm += v * v;
    }
    sm              = block_sum(sm, scratch);
    const float inv = rsqrtf(sm / H + kLoopEps);
    bf16* ur        = u + t * u_stride + static_cast<long long>(s) * H;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        ur[d] = __float2bfloat16_rn(__bfloat162float(mr[d]) * inv * (1.0F + norm[s * H + d]));
    }
}

__global__ void mixer_finish_kernel(bf16* __restrict__ x, const float* __restrict__ delta,
                                    const float* __restrict__ opdk, const float* __restrict__ gamma, int H, int S,
                                    long long col_stride, long long delta_stride) {
    __shared__ float scratch[32];
    const int t = blockIdx.x, s = blockIdx.y;
    bf16* xr        = x + t * col_stride + static_cast<long long>(s) * H;
    const float* dl = delta + t * delta_stride + static_cast<long long>(s) * H;
    float sx = 0.0F, sd = 0.0F;
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const float xv = __bfloat162float(xr[d]);
        sx += xv * xv;
        sd += dl[d] * dl[d];
    }
    sx                  = block_sum(sx, scratch);
    sd                  = block_sum(sd, scratch);
    const float d_scale = sqrtf(sx / H + kLoopEps) / sqrtf(sd / H + kLoopEps);
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        const int i    = s * H + d;
        const float xv = __bfloat162float(xr[d]);
        xr[d]          = __float2bfloat16_rn(opdk[i] * xv + gamma[i] * (dl[d] * d_scale));
    }
}

// out[t, n] = sum_j Bt[n, j] * U[t, j]. Block: 128 rows x 16 columns; U's 16 columns staged in shared memory as FP32.
constexpr int kExpandRows = 128, kExpandCols = 16, kExpandMaxRank = 256;
__global__ void expand_kernel(const bf16* __restrict__ bt, int N, int R, const bf16* __restrict__ u,
                              long long u_stride, int T, float* __restrict__ out, long long out_stride) {
    __shared__ float us[kExpandCols][kExpandMaxRank];
    const int n  = blockIdx.x * kExpandRows + threadIdx.x;
    const int t0 = blockIdx.y * kExpandCols;
    for (int idx = threadIdx.x; idx < kExpandCols * R; idx += blockDim.x) {
        const int c = idx / R, j = idx % R;
        us[c][j]    = (t0 + c < T) ? __bfloat162float(u[(t0 + c) * u_stride + j]) : 0.0F;
    }
    __syncthreads();
    if (n >= N) { return; }
    float acc[kExpandCols];
#pragma unroll
    for (int c = 0; c < kExpandCols; ++c) { acc[c] = 0.0F; }
    const bf16* row = bt + static_cast<long long>(n) * R;
    for (int j = 0; j < R; j += 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(row + j);
        const bf16* b8  = reinterpret_cast<const bf16*>(&raw);
        float bf[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) { bf[k] = __bfloat162float(b8[k]); }
#pragma unroll
        for (int c = 0; c < kExpandCols; ++c) {
#pragma unroll
            for (int k = 0; k < 8; ++k) { acc[c] = fmaf(bf[k], us[c][j + k], acc[c]); }
        }
    }
#pragma unroll
    for (int c = 0; c < kExpandCols; ++c) {
        if (t0 + c < T) { out[(t0 + c) * out_stride + n] = acc[c]; }
    }
}

// u[t, r] = sum_k A[r, k] * x[t, k]: one warp per row r, lanes stride K with 16-byte loads, up to kShrinkCols columns
// per block; FP32 accumulation, one rounding to BF16.
constexpr int kShrinkWarps = 4, kShrinkCols = 8;
__global__ void shrink_kernel(const bf16* __restrict__ a, int R, int K, const bf16* __restrict__ x,
                              long long x_stride, int T, bf16* __restrict__ u, long long u_stride) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r    = blockIdx.x * kShrinkWarps + warp;
    const int t0   = blockIdx.y * kShrinkCols;
    if (r >= R) { return; }
    const int cols = min(kShrinkCols, T - t0);
    float acc[kShrinkCols];
#pragma unroll
    for (int c = 0; c < kShrinkCols; ++c) { acc[c] = 0.0F; }
    const bf16* row = a + static_cast<long long>(r) * K;
    for (int k = lane * 8; k < K; k += 32 * 8) {
        const uint4 araw = *reinterpret_cast<const uint4*>(row + k);
        const bf16* a8   = reinterpret_cast<const bf16*>(&araw);
        float af[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { af[i] = __bfloat162float(a8[i]); }
#pragma unroll
        for (int c = 0; c < kShrinkCols; ++c) {
            if (c < cols) {
                const uint4 xraw = *reinterpret_cast<const uint4*>(x + (t0 + c) * x_stride + k);
                const bf16* x8   = reinterpret_cast<const bf16*>(&xraw);
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[c] = fmaf(af[i], __bfloat162float(x8[i]), acc[c]); }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < kShrinkCols; ++c) {
        float v = acc[c];
        for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, o); }
        if (lane == 0 && c < cols) { u[(t0 + c) * u_stride + r] = __float2bfloat16_rn(v); }
    }
}

void check_residual(const Tensor& t, std::int32_t streams, const char* what) {
    if (t.dtype != DType::BF16 || streams <= 0 || t.ne[0] % streams != 0 || t.nb[0] != 2) {
        throw std::invalid_argument(std::string("loop adapter: bad ") + what);
    }
}

} // namespace

void loop_entry_prep(const Tensor& anchor, const Tensor& s_prev, const float* norm_s, const float* norm_a,
                     std::int32_t streams, Tensor& cat, float* stats, cudaStream_t stream) {
    check_residual(anchor, streams, "anchor");
    check_residual(s_prev, streams, "state");
    const int T = anchor.ne[1], H = anchor.ne[0] / streams;
    if (T == 0) { return; }
    if (cat.ne[0] != 2 * anchor.ne[0] || cat.ne[1] < T || s_prev.ne[1] < T) {
        throw std::invalid_argument("loop adapter: entry workspace does not match");
    }
    entry_prep_kernel<<<dim3(T, streams), kThreads, 0, stream>>>(
        static_cast<const bf16*>(anchor.data), static_cast<const bf16*>(s_prev.data), norm_s, norm_a, H, streams,
        anchor.nb[1] / 2, cat.nb[1] / 2, static_cast<bf16*>(cat.data), stats);
    CUDA_CHECK(cudaGetLastError());
}

void loop_entry_finish(const Tensor& anchor, const Tensor& s_prev, const float* norm_s, const float* stats,
                       const float* delta, const float* gs, const float* gm, std::int32_t streams, Tensor& out,
                       cudaStream_t stream) {
    check_residual(anchor, streams, "anchor");
    check_residual(out, streams, "entry output");
    const int T = anchor.ne[1], H = anchor.ne[0] / streams;
    if (T == 0) { return; }
    if (anchor.nb[1] != s_prev.nb[1]) { throw std::invalid_argument("loop adapter: anchor and state strides differ"); }
    entry_finish_kernel<<<dim3(T, streams), kThreads, 0, stream>>>(
        static_cast<const bf16*>(anchor.data), static_cast<const bf16*>(s_prev.data), norm_s, stats, delta, gs, gm, H,
        streams, anchor.nb[1] / 2, anchor.ne[0], out.nb[1] / 2, static_cast<bf16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

void loop_mixer_prep(const Tensor& m, const float* norm, std::int32_t streams, Tensor& u, cudaStream_t stream) {
    check_residual(m, streams, "mixer source");
    const int T = m.ne[1], H = m.ne[0] / streams;
    if (T == 0) { return; }
    if (u.ne[0] != m.ne[0] || u.ne[1] < T) { throw std::invalid_argument("loop adapter: mixer workspace does not match"); }
    mixer_prep_kernel<<<dim3(T, streams), kThreads, 0, stream>>>(static_cast<const bf16*>(m.data), norm, H, streams,
                                                                 m.nb[1] / 2, u.nb[1] / 2, static_cast<bf16*>(u.data));
    CUDA_CHECK(cudaGetLastError());
}

void loop_mixer_finish(Tensor& x, const float* delta, const float* one_plus_dkappa, const float* gamma,
                       std::int32_t streams, cudaStream_t stream) {
    check_residual(x, streams, "mixer residual");
    const int T = x.ne[1], H = x.ne[0] / streams;
    if (T == 0) { return; }
    mixer_finish_kernel<<<dim3(T, streams), kThreads, 0, stream>>>(static_cast<bf16*>(x.data), delta, one_plus_dkappa,
                                                                   gamma, H, streams, x.nb[1] / 2, x.ne[0]);
    CUDA_CHECK(cudaGetLastError());
}

void lowrank_shrink(const void* a, std::int32_t rows, std::int32_t k, const Tensor& x, Tensor& u, cudaStream_t stream) {
    const int T = x.ne[1];
    if (T == 0) { return; }
    if (x.dtype != DType::BF16 || u.dtype != DType::BF16 || x.ne[0] != k || k % 256 != 0 || u.ne[0] != rows ||
        u.ne[1] < T || (x.nb[1] % 16) != 0) {
        throw std::invalid_argument("loop adapter: bad low-rank shrink shape");
    }
    shrink_kernel<<<dim3((rows + kShrinkWarps - 1) / kShrinkWarps, (T + kShrinkCols - 1) / kShrinkCols),
                    kShrinkWarps * 32, 0, stream>>>(static_cast<const bf16*>(a), rows, k,
                                                     static_cast<const bf16*>(x.data), x.nb[1] / 2, T,
                                                     static_cast<bf16*>(u.data), u.nb[1] / 2);
    CUDA_CHECK(cudaGetLastError());
}

void lowrank_expand(const void* bt, std::int32_t n, std::int32_t r, const Tensor& u, float* out, cudaStream_t stream) {
    const int T = u.ne[1];
    if (T == 0) { return; }
    if (u.dtype != DType::BF16 || u.ne[0] != r || r % 8 != 0 || r > kExpandMaxRank) {
        throw std::invalid_argument("loop adapter: bad low-rank expand shape");
    }
    expand_kernel<<<dim3((n + kExpandRows - 1) / kExpandRows, (T + kExpandCols - 1) / kExpandCols), kExpandRows, 0,
                    stream>>>(static_cast<const bf16*>(bt), n, r, static_cast<const bf16*>(u.data), u.nb[1] / 2, T,
                              out, n);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
