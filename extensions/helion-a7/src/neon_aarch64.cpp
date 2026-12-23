// SPDX-License-Identifier: MPL-2.0
//
// nam-a2-engine / extensions/helion-a7 —— NAM A2 的 AArch64 NEON 实现
//
// 从 Helion 的 libhelion/src/nam_a2_neon_aarch64.cpp 迁入（MPL-2.0，
// Copyright (c) 2026 PP Kun (PPKunOfficial)）。ARMv7 使用 neon_armv7.cpp 的
// 手写 A32 汇编；本文件只负责 AArch64 的可移植 NEON 路径。
#include "nam_a2_helion.hpp"

#include <algorithm>

#include "nam_a2_helion_detail.hpp"

#if defined(__aarch64__) && NAM_A2_HELION_NEON

#include <arm_neon.h>

#if defined(__ARM_FEATURE_FMA)
#define HELION_A64_FMA(a, b, c) vfmaq_f32((a), (b), (c))
#else
#define HELION_A64_FMA(a, b, c) vmlaq_f32((a), (b), (c))
#endif

namespace nam_a2::helion {

using namespace detail;

namespace {

template <std::uint32_t C>
[[gnu::always_inline]] inline void head_full_4(float* out, const float* head, const float* weights,
                                               float bias) noexcept {
    const float32x4_t zero = vdupq_n_f32(0.0F);
    float32x4_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
    float32x4_t b0 = zero, b1 = zero, b2 = zero, b3 = zero;
    const float* h = head;
    for (std::uint32_t k = 0; k < kHeadKernel; ++k, h += C) {
        const float32x4_t w0 = vld1q_f32(weights + k * C);
        const float32x4_t w1 = vld1q_f32(weights + k * C + 4U);
        a0 = HELION_A64_FMA(a0, vld1q_f32(h + 0U * C), w0);
        b0 = HELION_A64_FMA(b0, vld1q_f32(h + 0U * C + 4U), w1);
        a1 = HELION_A64_FMA(a1, vld1q_f32(h + 1U * C), w0);
        b1 = HELION_A64_FMA(b1, vld1q_f32(h + 1U * C + 4U), w1);
        a2 = HELION_A64_FMA(a2, vld1q_f32(h + 2U * C), w0);
        b2 = HELION_A64_FMA(b2, vld1q_f32(h + 2U * C + 4U), w1);
        a3 = HELION_A64_FMA(a3, vld1q_f32(h + 3U * C), w0);
        b3 = HELION_A64_FMA(b3, vld1q_f32(h + 3U * C + 4U), w1);
    }
    const auto reduce = [](float32x4_t lo, float32x4_t hi) {
        const float32x4_t y = vaddq_f32(lo, hi);
        return vadd_f32(vget_low_f32(y), vget_high_f32(y));
    };
    const float32x2_t y01 = vpadd_f32(reduce(a0, b0), reduce(a1, b1));
    const float32x2_t y23 = vpadd_f32(reduce(a2, b2), reduce(a3, b3));
    vst1q_f32(out, vaddq_f32(vdupq_n_f32(bias), vcombine_f32(y01, y23)));
}

template <std::uint32_t C>
[[gnu::always_inline]] inline void
head_lite_4(float* out, const float* head, const float* weights, float bias, float scale,
            std::uint32_t channel_stride, std::size_t f) noexcept {
    float32x4_t y = vdupq_n_f32(bias);
    for (std::uint32_t k = 0; k < kHeadKernel; ++k) {
        const float* hw = weights + k * 4U;
        for (std::uint32_t c = 0; c < C; ++c) {
            const float32x4_t h = vld1q_f32(head + c * channel_stride + f + k);
            y = vmlaq_n_f32(y, h, hw[c]);
        }
    }
    vst1q_f32(out, vmulq_n_f32(y, scale));
}

} // namespace

// 1 -> C 的输入重分布（layer 0 的环形历史），4 帧一批；余数由调用方的标量尾处理。
template <std::uint32_t C>
std::size_t Model<C>::rechannel_neon(std::uint32_t li, const float* in,
                                          std::size_t n) noexcept {
    const Layer& L = layers_[li];
    float* dst = L.ring + L.wp;
    const auto rs = static_cast<std::size_t>(L.rs);
    std::size_t f = 0;
    for (; f + 4U <= n; f += 4U) {
        const float32x4_t x = vld1q_f32(in + f);
        for (std::uint32_t c = 0; c < C; ++c)
            vst1q_f32(dst + static_cast<std::size_t>(c) * rs + f, vmulq_n_f32(x, weights_[c]));
    }
    return f;
}

template <std::uint32_t C> void Model<C>::head_neon(float* out, std::size_t n) noexcept {
    if constexpr (kPlanarHead) {
        const std::uint32_t hs = head_stride();
        std::size_t f = 0;
        for (; f + 4U <= n; f += 4U)
            head_lite_4<C>(out + f, head_, head_w_, head_bias_, head_scale_, hs, f);
        if (f < n) head_scalar(out, f, n);
    } else {
        // Full：每个 tap 的两组权重复用于 4 帧，保持每帧的累加与归约顺序。
        const float* const head = rt::assume_aligned<kA2Align>(head_);
        const float* const weights = rt::assume_aligned<kA2Align>(head_w_);
        const float bias = head_bias_;
        std::size_t f = 0;
        for (; f + 4U <= n; f += 4U)
            head_full_4<C>(out + f, head + f * C, weights, bias);
        if (f < n) head_scalar(out, f, n);
    }
}

template <std::uint32_t C>
template <std::uint32_t K>
void Model<C>::layer_neon_k(std::uint32_t li, const float* in, std::size_t begin,
                                 std::size_t end, float* head_base, std::uint32_t head_frame_stride,
                                 std::uint32_t head_channel_stride, bool head_overwrite,
                                 float* out_dst, std::uint32_t out_stride,
                                 const float** tapbuf) noexcept {
    const Layer& L = layers_[li];
    const std::uint32_t rs = L.rs;
    const float* __restrict__ w = rt::assume_aligned<kA2Align>(weights_ + L.w_off);
    using Packed = A2Weights<C>;
    const float* cb = w + K * Packed::kTap;
    const float* mx = cb + Packed::kBias;
    const float* rb = mx + Packed::kBias;
    const float* rw = rb + Packed::kBias;

    constexpr bool kFull = C == kFullChannels;
    const float** tap = tapbuf;
    fill_taps(tap, L.ring, L.wp, L.cols, L.dilation, K);

    const bool has_next = li + 1U < kLayers;
    const Layer* N = has_next ? &layers_[li + 1U] : nullptr;
    const bool write_out = out_dst != nullptr || has_next;
    float* __restrict__ dst = out_dst != nullptr ? out_dst : (has_next ? N->ring + N->wp : nullptr);
    const std::uint32_t nrs = out_dst != nullptr ? out_stride : (has_next ? N->rs : 0U);

    for (std::size_t f = begin; f + 4U <= end; f += 4U) {
        float32x4_t acc[C];
        for (std::uint32_t i = 0; i < C; ++i)
            acc[i] = vdupq_n_f32(cb[i]);

        for (std::uint32_t k = 0; k < K; ++k) {
            for (std::uint32_t j = 0; j < C; ++j) {
                const float32x4_t x = vld1q_f32(tap[k] + static_cast<std::size_t>(j) * rs + f);
                for (std::uint32_t i = 0; i < C; ++i)
                    acc[i] = vmlaq_n_f32(acc[i], x, w[k * Packed::kTap + j * C + i]);
            }
        }

        const float32x4_t xin = vld1q_f32(in + f);
        for (std::uint32_t i = 0; i < C; ++i) {
            acc[i] = vaddq_f32(acc[i], vmulq_n_f32(xin, mx[i]));
            acc[i] = vmaxq_f32(acc[i], vmulq_n_f32(acc[i], 0.01F));
        }

        if constexpr (kFull) {
            // head 是 [frame][C] 交错；先把每个通道的 4 帧落到临时数组，
            // 再按 frame/channel 写入，避免在热循环里做 8x4 转置。
            alignas(16) float tmp[C][4];
            for (std::uint32_t i = 0; i < C; ++i)
                vst1q_f32(tmp[i], acc[i]);
            for (std::uint32_t j = 0; j < 4U; ++j) {
                for (std::uint32_t i = 0; i < C; ++i) {
                    const std::size_t off = (f + j) * head_frame_stride +
                                            static_cast<std::size_t>(i) * head_channel_stride;
                    if (head_overwrite)
                        head_base[off] = tmp[i][j];
                    else
                        head_base[off] += tmp[i][j];
                }
            }
        } else {
            // Lite：head 为 [C][frame]，4 帧连续。
            for (std::uint32_t i = 0; i < C; ++i) {
                float* h = head_base + f * head_frame_stride +
                           static_cast<std::size_t>(i) * head_channel_stride;
                if (head_overwrite)
                    vst1q_f32(h, acc[i]);
                else
                    vst1q_f32(h, vaddq_f32(vld1q_f32(h), acc[i]));
            }
        }

        if (write_out) {
            for (std::uint32_t i = 0; i < C; ++i) {
                float32x4_t r = vdupq_n_f32(rb[i]);
                for (std::uint32_t j = 0; j < C; ++j)
                    r = vmlaq_n_f32(r, acc[j], rw[Packed::residual_index(j, i)]);
                r = vaddq_f32(r, vld1q_f32(tap[K - 1U] + static_cast<std::size_t>(i) * rs + f));
                vst1q_f32(dst + static_cast<std::size_t>(i) * nrs + f, r);
            }
        }
    }
}

template <std::uint32_t C>
void Model<C>::layer_neon(std::uint32_t li, const float* in, std::size_t begin,
                               std::size_t end, float* head_base, std::uint32_t head_frame_stride,
                               std::uint32_t head_channel_stride, bool head_overwrite,
                               float* out_dst, std::uint32_t out_stride,
                               const float** tapbuf) noexcept {
    if (layers_[li].kernel == 6U)
        layer_neon_k<6>(li, in, begin, end, head_base, head_frame_stride, head_channel_stride,
                        head_overwrite, out_dst, out_stride, tapbuf);
    else
        layer_neon_k<15>(li, in, begin, end, head_base, head_frame_stride, head_channel_stride,
                         head_overwrite, out_dst, out_stride, tapbuf);
}

// 显式实例化：nam_a2.cpp 只看到声明，AArch64 内核的实体在这里。
template std::size_t Model<kFullChannels>::rechannel_neon(std::uint32_t li,
                                                                   const float* in,
                                                                   std::size_t n) noexcept;
template std::size_t Model<kLiteChannels>::rechannel_neon(std::uint32_t li,
                                                                   const float* in,
                                                                   std::size_t n) noexcept;
template void Model<kFullChannels>::head_neon(float* out, std::size_t n) noexcept;
template void Model<kLiteChannels>::head_neon(float* out, std::size_t n) noexcept;
template void Model<kFullChannels>::layer_neon(
    std::uint32_t li, const float* in, std::size_t begin, std::size_t end, float* head_base,
    std::uint32_t head_frame_stride, std::uint32_t head_channel_stride, bool head_overwrite,
    float* out_dst, std::uint32_t out_stride, const float** tapbuf) noexcept;
template void Model<kLiteChannels>::layer_neon(
    std::uint32_t li, const float* in, std::size_t begin, std::size_t end, float* head_base,
    std::uint32_t head_frame_stride, std::uint32_t head_channel_stride, bool head_overwrite,
    float* out_dst, std::uint32_t out_stride, const float** tapbuf) noexcept;

} // namespace nam_a2::helion

#endif // defined(__aarch64__) && NAM_A2_HELION_NEON
