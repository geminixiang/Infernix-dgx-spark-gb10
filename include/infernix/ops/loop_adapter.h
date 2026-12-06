#pragma once
// Looped-transformer adapter ops (recurrent depth over a hyper-connection residual), after the
// "looped_qwen4_exp_v1" sidecar of sliderforthewin/Looped-Qwen4-35B-A3B (sushi-compat export, delta_rms_match).
//
// The residual is BF16 [S*H, T]: column t holds S streams of H values, stream s at offset s*H. Every op works
// per (column, stream) row of H values in FP32 and follows looped_qwen_next/mlx_sidecar.py exactly:
//   rmsnorm1p(x, w) = x * rsqrt(mean(x^2) + eps) * (1 + w)          (w zero-centred, FP32 [S, H])
//   rms(x)          = sqrt(mean(x^2) + eps)
// Workspace entry (extra pass p, anchor a = residual entering core_start, s = previous pass's core exit):
//   ns = rmsnorm1p(s, norm_s), na = rmsnorm1p(a, norm_a), s_hat = ns * rms(a) / rms(ns)
//   delta = B (A [ns; na])                                           (A [R, 2SH], B [SH, R], BF16)
//   out = a + gs_tanh * (s_hat - a) + gm * delta * rms(a) / rms(delta)
// Cross-pass mixer (before mixer layer l on extra pass p, m = previous pass's core exit, x = residual):
//   delta = B (A rmsnorm1p(m, norm)), out = one_plus_dkappa * x + gamma * delta * rms(x) / rms(delta)
// The A products run through lowrank_shrink (U = A x, BF16 U); the B products through lowrank_expand (FP32).
#include "core/tensor.h"
#include <cuda_runtime.h>
#include <cstdint>
namespace infernix::ops {

inline constexpr float kLoopEps = 1e-6F;

// cat = [rmsnorm1p(s, norm_s); rmsnorm1p(a, norm_a)] as BF16 [2*S*H, T]; stats FP32 [T, S, 4] = {rsqrt(mean(s^2)+eps),
// rms(a), rms(ns), 0}.
void loop_entry_prep(const Tensor& anchor, const Tensor& s_prev, const float* norm_s, const float* norm_a,
                     std::int32_t streams, Tensor& cat, float* stats, cudaStream_t stream);

// out = a + gs * (s_hat - a) + gm * delta * rms(a) / rms(delta); delta FP32 [S*H, T]; out BF16 [S*H, T] (may not
// alias anchor or s_prev).
void loop_entry_finish(const Tensor& anchor, const Tensor& s_prev, const float* norm_s, const float* stats,
                       const float* delta, const float* gs, const float* gm, std::int32_t streams, Tensor& out,
                       cudaStream_t stream);

// u = rmsnorm1p(m, norm) as BF16 [S*H, T].
void loop_mixer_prep(const Tensor& m, const float* norm, std::int32_t streams, Tensor& u, cudaStream_t stream);

// x = one_plus_dkappa * x + gamma * delta * rms(x) / rms(delta), in place (x BF16 [S*H, T], delta FP32 [S*H, T]).
void loop_mixer_finish(Tensor& x, const float* delta, const float* one_plus_dkappa, const float* gamma,
                       std::int32_t streams, cudaStream_t stream);

// u BF16 [rows, T] = A x with A BF16 [rows, k] row-major (k fastest, a multiple of 256), x BF16 [k, T].
void lowrank_shrink(const void* a, std::int32_t rows, std::int32_t k, const Tensor& x, Tensor& u, cudaStream_t stream);

// out FP32 [N, T] = Bt U with Bt BF16 [N, R] row-major (R fastest), U BF16 [R, T]; R a multiple of 8, at most 256.
void lowrank_expand(const void* bt, std::int32_t n, std::int32_t r, const Tensor& u, float* out, cudaStream_t stream);

} // namespace infernix::ops
