// SPDX-License-Identifier: MPL-2.0
//
// nam-a2-engine / extensions/helion-a7 —— NAM A2 推理实现（可移植部分）
//
// 从 Helion 的 libhelion/src/nam_a2.cpp 迁入并去除 Arena / minilib / 测量
// 钩子依赖。这里只有与指令集无关的代码：布局、.namb 载入、reset/prewarm、
// 标量卷积与 head，以及 FullInt16 的非 NEON stub；NEON intrinsic 与 ARM
// 汇编集中在 neon_armv7.cpp / neon_aarch64.cpp。标量实现同时是 NEON 后端
// 的 golden 参考。
#include "nam_a2_helion.hpp"

#include <algorithm>
#include <limits>

#include "nam_a2_helion_detail.hpp"
#include "namb_reader.h"

namespace nam_a2::helion {

using namespace detail;

// ---------------------------------------------------------------- 生命周期

template <std::uint32_t C>
std::size_t Model<C>::arena_bytes(std::uint32_t max_frames) noexcept {
    if (max_frames == 0U) max_frames = 1U;
    if (max_frames > kMaxFrames) max_frames = kMaxFrames;

    std::size_t ring_total = 0;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        const std::uint32_t lookback = (kKernel[l] - 1U) * kDilation[l];
        const std::uint32_t cols = ring_cols(lookback, max_frames);
        const std::uint32_t rs = ring_stride(cols, max_frames);
        ring_total += static_cast<std::size_t>(C) * rs;
    }

    return aligned_bytes<float>(A2Weights<C>::kPackedWeights) +
           aligned_bytes<float>(ring_total) +
           aligned_bytes<float>(static_cast<std::size_t>(C) * (kHeadKernel - 1U + max_frames));
}

template <std::uint32_t C>
bool Model<C>::init(std::span<std::byte> arena, std::uint32_t max_frames) noexcept {
    Workspace ws(arena);
    return init_workspace(ws, max_frames);
}

template <std::uint32_t C>
void Model<C>::clear_storage() noexcept {
    weights_ = nullptr;
    head_ = nullptr;
    ring_base_ = nullptr;
    ring_total_ = 0;
    head_w_ = nullptr;
    head_bias_ = 0.0F;
    head_scale_ = 1.0F;
    loaded_ = false;
    for (Layer& L : layers_)
        L.ring = nullptr;
}

template <std::uint32_t C>
bool Model<C>::init_workspace(Workspace& ws, std::uint32_t max_frames) noexcept {
    if (max_frames == 0U) max_frames = 1U;
    if (max_frames > kMaxFrames) max_frames = kMaxFrames;
    max_frames_ = max_frames;
    // 先把旧存储指针清空：重初始化失败时不能留下 loaded_=true + 空指针。
    clear_storage();

    using Packed = A2Weights<C>;
    weights_ = ws.alloc_aligned<float>(Packed::kPackedWeights);
    if (weights_ == nullptr) {
        clear_storage();
        return false;
    }

    std::size_t ring_total = 0;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        Layer& L = layers_[l];
        L.kernel = kKernel[l];
        L.dilation = kDilation[l];
        L.lookback = (L.kernel - 1U) * L.dilation;
        L.cols = ring_cols(L.lookback, max_frames_);
        L.rs = ring_stride(L.cols, max_frames_);
        L.wp = 0;
        ring_total += static_cast<std::size_t>(C) * L.rs;
    }

    ring_base_ = ws.alloc_aligned<float>(ring_total);
    if (ring_base_ == nullptr) {
        clear_storage();
        return false;
    }
    ring_total_ = ring_total;
    float* p = ring_base_;
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        layers_[l].ring = p;
        p += static_cast<std::size_t>(C) * layers_[l].rs;
    }

    head_ = ws.alloc_aligned<float>(static_cast<std::size_t>(C) * head_stride());
    if (head_ == nullptr) {
        clear_storage();
        return false;
    }

    std::uint32_t off = C;
    for (Layer& L : layers_) {
        L.w_off = Packed::aligned_offset(off);
        off = L.w_off + Packed::layer_size(L.kernel);
    }
    head_w_ = weights_ + Packed::head_offset();
    loaded_ = false;
    sample_rate_ = 48000;
    reset_state();
    return true;
}

// ---------------------------------------------------------------- 模型加载

template <std::uint32_t C>
bool Model<C>::load_namb(const void* data, std::size_t size) noexcept {
    namb_model_t m{};
    if (namb_parse(data, size, &m) != NAMB_OK) return false;
    if (namb_verify_crc(data, size) != NAMB_OK) return false;
    const namb_status_t shape =
        C == kFullChannels ? namb_check_a2full(&m) : namb_check_a2lite(&m);
    if (shape != NAMB_OK) return false;
    if (!(m.sample_rate >= 47999.0 && m.sample_rate <= 48001.0)) return false;
    const auto rate = static_cast<std::uint32_t>(rt::lround(m.sample_rate));
    if (!load_weights(m.weights, m.weight_count, true)) return false;
    sample_rate_ = rate;
    return true;
}

template <std::uint32_t C>
bool Model<C>::load_weights(const float* weights, std::size_t count, bool do_prewarm) noexcept {
    if (weights_ == nullptr || weights == nullptr || count != kWeightCount) return false;

    using Packed = A2Weights<C>;
    // .namb 的扁平权重按 C++ set_weights_ 的 out-major 顺序读取。
    const float* src = weights;
    for (std::uint32_t i = 0; i < C; ++i)
        weights_[i] = *src++;

    for (const Layer& L : layers_) {
        float* w = weights_ + L.w_off;
        float* cb = w + L.kernel * Packed::kTap;
        float* mx = cb + Packed::kBias;
        float* rb = mx + Packed::kBias;
        float* rw = rb + Packed::kBias;
        if constexpr (Packed::kLite)
            std::fill_n(w, Packed::layer_size(L.kernel), 0.0F); // 初始化向量载入所含的 padding。
        for (std::uint32_t i = 0; i < C; ++i)
            for (std::uint32_t j = 0; j < C; ++j)
                for (std::uint32_t k = 0; k < L.kernel; ++k)
                    w[k * Packed::kTap + j * C + i] = *src++;

        for (std::uint32_t i = 0; i < C; ++i)
            cb[i] = *src++;
        for (std::uint32_t i = 0; i < C; ++i)
            mx[i] = *src++;
        for (std::uint32_t i = 0; i < C; ++i)
            for (std::uint32_t j = 0; j < C; ++j)
                rw[Packed::residual_index(j, i)] = *src++;
        for (std::uint32_t i = 0; i < C; ++i)
            rb[i] = *src++;
    }

    const float scale = src[kHeadKernel * C + 1U];
    for (std::uint32_t j = 0; j < C; ++j) {
        for (std::uint32_t k = 0; k < kHeadKernel; ++k) {
            const float value = *src++;
            head_w_[k * Packed::kHeadTap + j] = Packed::kLite ? value : value * scale;
        }
    }
    if constexpr (Packed::kLite) {
        for (std::uint32_t k = 0; k < kHeadKernel; ++k)
            head_w_[k * Packed::kHeadTap + C] = 0.0F;
        head_bias_ = *src;
        head_scale_ = scale; // Lite 保留末尾缩放，与独立 float32 参考一致。
    } else {
        head_bias_ = *src * scale;
        head_scale_ = 1.0F;
    }

    reset_state();
    loaded_ = true;
    if (do_prewarm) prewarm();
    return true;
}

template <std::uint32_t C> void Model<C>::reset_state() noexcept {
    if (ring_base_ != nullptr) rt::memset(ring_base_, 0, ring_total_ * sizeof(float));
    constexpr auto phase = (kA2AlignFrames - kPrewarmSamples % kA2AlignFrames) % kA2AlignFrames;
    for (std::uint32_t l = 0; l < kLayers; ++l)
        layers_[l].wp = phase;
    if (head_ != nullptr)
        rt::memset(head_, 0,
                  static_cast<std::size_t>(C) * (kHeadKernel - 1U + max_frames_) * sizeof(float));
}

template <std::uint32_t C> void Model<C>::clear_state() noexcept { reset_state(); }

template <std::uint32_t C> void Model<C>::reset() noexcept {
    reset_state();
    if (loaded_) prewarm();
}

template <std::uint32_t C> void Model<C>::prewarm() noexcept {
    if (!loaded_ || weights_ == nullptr || ring_base_ == nullptr || head_ == nullptr) return;
    float zeros[kMaxFrames]{};
    float out[kMaxFrames];
    std::uint32_t done = 0;
    while (done < kPrewarmSamples) {
        std::uint32_t n = kPrewarmSamples - done;
        if (n > max_frames_) n = max_frames_;
        // 绕过层流水线：prewarm 在控制线程跑，不能依赖工作线程，也不能引入
        // 一个 block 的延迟；直接走完整的单线程首尾路径。
        process_impl(zeros, out, n);
        done += n;
    }
}

// ---------------------------------------------------------------- 推理

template <std::uint32_t C>
void Model<C>::sync_ring_mirror(const Layer& dst, std::size_t n) noexcept {
    const std::uint32_t wp = dst.wp;
    const std::uint32_t cols = dst.cols;
    // 写入连续的 [wp, wp+n)。同步本次写入的镜像前缀，再把越界帧折回主区。
    // 两段可同时生效：wp+n-cols <= wp-lookback < wp，折回不会覆盖刚写的前缀。
    if (wp < max_frames_) {
        const std::size_t bytes = std::min<std::size_t>(n, max_frames_ - wp) * sizeof(float);
        for (std::uint32_t c = 0; c < C; ++c) {
            float* row = dst.ring + static_cast<std::size_t>(c) * dst.rs;
            rt::memcpy(row + cols + wp, row + wp, bytes);
        }
    }
    if (wp + n > cols) {
        const std::size_t bytes = (wp + n - cols) * sizeof(float);
        for (std::uint32_t c = 0; c < C; ++c) {
            float* row = dst.ring + static_cast<std::size_t>(c) * dst.rs;
            rt::memcpy(row, row + cols, bytes);
        }
    }
}

template <std::uint32_t C>
void Model<C>::process(const float* in, float* out, std::size_t n) noexcept {
    // 先截断再处理任何空指针/未加载路径：invalid 时最多写 max_frames 个零。
    if (n > max_frames_) n = max_frames_;
    if (out == nullptr) return;
    if (!loaded_ || in == nullptr || n == 0U) {
        for (std::size_t i = 0; i < n; ++i)
            out[i] = 0.0F;
        return;
    }
    process_impl(in, out, n);
}

template <std::uint32_t C>
void Model<C>::process_impl(const float* in, float* out, std::size_t n) noexcept {
    // 1 -> C rechannel，写入 layer 0 的环形历史。
    const Layer& l0 = layers_[0];
    const std::uint32_t rs = l0.rs;
    float* __restrict__ dst = l0.ring + l0.wp;
    std::size_t f = 0;
#if NAM_A2_HELION_NEON
    f = rechannel_neon(0, in, n);
#endif
    for (; f < n; ++f) {
        const float x = in[f];
        for (std::uint32_t c = 0; c < C; ++c)
            dst[static_cast<std::size_t>(c) * rs + f] = weights_[c] * x;
    }
    sync_ring_mirror(l0, n);

#if NAM_A2_HELION_NEON
    const std::size_t vector_frames = n & ~std::size_t{3};
#else
    constexpr std::size_t vector_frames = 0U;
#endif
    // Normal 路径的 head 布局：Full = [frame][C] 交错，Lite = [C][frame] 平面。
    const std::uint32_t hs = head_stride();
    const std::uint32_t hfs = kPlanarHead ? 1U : C;
    const std::uint32_t hcs = kPlanarHead ? hs : 1U;
    float* const head_base = head_ + (kHeadKernel - 1U) * (kPlanarHead ? 1U : C);
    for (std::uint32_t l = 0; l < kLayers; ++l) {
#if NAM_A2_HELION_NEON
        if (vector_frames != 0U)
            layer_neon(l, in, 0, vector_frames, head_base, hfs, hcs, l == 0U, nullptr, 0U, taps_);
#endif
        if (vector_frames < n)
            layer_scalar(l, in, vector_frames, n, head_base, hfs, hcs, l == 0U, nullptr, 0U);
        if (l + 1U < kLayers) sync_ring_mirror(layers_[l + 1U], n);
        Layer& L = layers_[l];
        L.wp += static_cast<std::uint32_t>(n);
        if (L.wp >= L.cols) L.wp -= L.cols;
    }

#if NAM_A2_HELION_NEON
    if (vector_frames != 0U) head_neon(out, vector_frames);
#endif
    if (vector_frames < n) head_scalar(out, vector_frames, n);

    // 保留最近 K-1 帧，供下一个 block 使用。
    if constexpr (kPlanarHead) {
        for (std::uint32_t c = 0; c < C; ++c)
            rt::memmove(head_ + static_cast<std::size_t>(c) * hs,
                        head_ + static_cast<std::size_t>(c) * hs + n,
                        (kHeadKernel - 1U) * sizeof(float));
    } else {
        rt::memmove(head_, head_ + n * C, (kHeadKernel - 1U) * C * sizeof(float));
    }
}

// ---------------------------------------------------------------- 层流水线
//
// prefix（音频线程）与 tail（工作线程）作用在同一模型的不同层范围：
//   * prefix 写 layers_[0..S-1] 的环 + boundary/head_partial；
//   * tail   写 layers_[S..22] 的环 + head_，两边不重叠。
// head_partial 的布局与 tail 的 head_ 不同：prefix 用紧凑 [frame][C]
// （Lite 用平面 [C][frame]），tail 把它拷进 head_ 的当前 block 区域。

template <std::uint32_t C>
void Model<C>::process_prefix(const float* in, std::size_t n, float* boundary,
                              float* head_partial, std::uint32_t split) noexcept {
    if (n > max_frames_) n = max_frames_;
    if (!loaded_ || in == nullptr || boundary == nullptr || head_partial == nullptr) return;
    if (n == 0U) return;
    if (split == 0U) split = 1U;
    if (split >= kLayers) split = kLayers - 1U;

    const Layer& l0 = layers_[0];
    const std::uint32_t rs = l0.rs;
    float* __restrict__ dst = l0.ring + l0.wp;
    std::size_t f = 0;
#if NAM_A2_HELION_NEON
    f = rechannel_neon(0, in, n);
#endif
    for (; f < n; ++f) {
        const float x = in[f];
        for (std::uint32_t c = 0; c < C; ++c)
            dst[static_cast<std::size_t>(c) * rs + f] = weights_[c] * x;
    }
    sync_ring_mirror(l0, n);

#if NAM_A2_HELION_NEON
    const std::size_t vector_frames = n & ~std::size_t{3};
#else
    constexpr std::size_t vector_frames = 0U;
#endif
    const std::uint32_t hs = head_stride();
    // prefix 的 head_partial：Full = [frame][C] 紧凑，Lite = [C][frame] 平面。
    const std::uint32_t hfs = kPlanarHead ? 1U : C;
    const std::uint32_t hcs = kPlanarHead ? hs : 1U;

    for (std::uint32_t l = 0; l < split; ++l) {
        const bool last = (l + 1U == split);
        float* const od = last ? boundary : nullptr;
        const std::uint32_t os = last ? static_cast<std::uint32_t>(n) : 0U;
#if NAM_A2_HELION_NEON
        if (vector_frames != 0U)
            layer_neon(l, in, 0, vector_frames, head_partial, hfs, hcs, l == 0U, od, os, taps_);
#endif
        if (vector_frames < n)
            layer_scalar(l, in, vector_frames, n, head_partial, hfs, hcs, l == 0U, od, os);
        // 下一层仍在 prefix 内才需要镜像；layers_[split] 由 tail 用 boundary 写入。
        if (l + 1U < split) sync_ring_mirror(layers_[l + 1U], n);
        Layer& L = layers_[l];
        L.wp += static_cast<std::uint32_t>(n);
        if (L.wp >= L.cols) L.wp -= L.cols;
    }
}

template <std::uint32_t C>
void Model<C>::process_tail(const float* in, std::size_t n, const float* boundary,
                            const float* head_partial, float* out,
                            std::uint32_t split) noexcept {
    if (n > max_frames_) n = max_frames_;
    if (out == nullptr) return;
    if (!loaded_ || in == nullptr || boundary == nullptr || head_partial == nullptr || n == 0U) {
        for (std::size_t i = 0; i < n; ++i)
            out[i] = 0.0F;
        return;
    }
    if (split == 0U) split = 1U;
    if (split >= kLayers) split = kLayers - 1U;

    // 把 prefix 的最后一层输出装进本层的历史环（tail 独占该环）。
    Layer& ls = layers_[split];
    float* d = ls.ring + ls.wp;
    for (std::uint32_t c = 0; c < C; ++c)
        rt::memcpy(d + static_cast<std::size_t>(c) * ls.rs,
                   boundary + static_cast<std::size_t>(c) * n, n * sizeof(float));
    sync_ring_mirror(ls, n);

    const std::uint32_t hs = head_stride();
    if constexpr (!kPlanarHead) {
        // Full：head_partial 与 head_ 的当前 block 区域同为 [frame][C]。
        rt::memcpy(head_ + (kHeadKernel - 1U) * C, head_partial, n * C * sizeof(float));
    } else {
        for (std::uint32_t c = 0; c < C; ++c)
            rt::memcpy(head_ + static_cast<std::size_t>(c) * hs + (kHeadKernel - 1U),
                       head_partial + static_cast<std::size_t>(c) * hs, n * sizeof(float));
    }

#if NAM_A2_HELION_NEON
    const std::size_t vector_frames = n & ~std::size_t{3};
#else
    constexpr std::size_t vector_frames = 0U;
#endif
    const std::uint32_t hfs = kPlanarHead ? 1U : C;
    const std::uint32_t hcs = kPlanarHead ? hs : 1U;
    float* const head_base = head_ + (kHeadKernel - 1U) * (kPlanarHead ? 1U : C);

    for (std::uint32_t l = split; l < kLayers; ++l) {
#if NAM_A2_HELION_NEON
        if (vector_frames != 0U)
            layer_neon(l, in, 0, vector_frames, head_base, hfs, hcs, false, nullptr, 0U,
                       taps_tail_);
#endif
        // tail 的 head 已在上面用 head_partial 初始化，所有层都是累加。
        if (vector_frames < n)
            layer_scalar(l, in, vector_frames, n, head_base, hfs, hcs, false, nullptr, 0U);
        if (l + 1U < kLayers) sync_ring_mirror(layers_[l + 1U], n);
        Layer& L = layers_[l];
        L.wp += static_cast<std::uint32_t>(n);
        if (L.wp >= L.cols) L.wp -= L.cols;
    }

#if NAM_A2_HELION_NEON
    if (vector_frames != 0U) head_neon(out, vector_frames);
#endif
    if (vector_frames < n) head_scalar(out, vector_frames, n);

    if constexpr (kPlanarHead) {
        for (std::uint32_t c = 0; c < C; ++c)
            rt::memmove(head_ + static_cast<std::size_t>(c) * hs,
                        head_ + static_cast<std::size_t>(c) * hs + n,
                        (kHeadKernel - 1U) * sizeof(float));
    } else {
        rt::memmove(head_, head_ + n * C, (kHeadKernel - 1U) * C * sizeof(float));
    }
}

template <std::uint32_t C>
void Model<C>::process_split(const float* in, float* out, std::size_t n, float* boundary,
                             float* head_partial, std::uint32_t split) noexcept {
    if (n > max_frames_) n = max_frames_;
    if (out == nullptr) return;
    if (!loaded_ || in == nullptr || n == 0U) {
        for (std::size_t i = 0; i < n; ++i)
            out[i] = 0.0F;
        return;
    }
    process_prefix(in, n, boundary, head_partial, split);
    process_tail(in, n, boundary, head_partial, out, split);
}

template <std::uint32_t C>
void Model<C>::head_scalar(float* out, std::size_t begin, std::size_t n) noexcept {
    using Packed = A2Weights<C>;
    const std::uint32_t hs = head_stride();
    for (std::size_t f = begin; f < n; ++f) {
        float y = head_bias_;
        for (std::uint32_t k = 0; k < kHeadKernel; ++k) {
            const float* hw = head_w_ + k * Packed::kHeadTap;
            if constexpr (kPlanarHead) {
                for (std::uint32_t c = 0; c < C; ++c)
                    y += hw[c] * head_[static_cast<std::size_t>(c) * hs + f + k];
            } else {
                const float* h = head_ + (f + k) * C;
                for (std::uint32_t c = 0; c < C; ++c)
                    y += hw[c] * h[c];
            }
        }
        if constexpr (Packed::kLite) out[f] = y * head_scale_;
        else out[f] = y;
    }
}

template <std::uint32_t C>
void Model<C>::layer_scalar(std::uint32_t li, const float* in, std::size_t begin,
                            std::size_t end, float* head_base,
                            std::uint32_t head_frame_stride,
                            std::uint32_t head_channel_stride, bool head_overwrite,
                            float* out_dst, std::uint32_t out_stride) noexcept {
    const Layer& L = layers_[li];
    const std::uint32_t rs = L.rs;
    const std::uint32_t K = L.kernel;
    const float* __restrict__ w = rt::assume_aligned<kA2Align>(weights_ + L.w_off);
    using Packed = A2Weights<C>;
    const float* cb = w + K * Packed::kTap;
    const float* mx = cb + Packed::kBias;
    const float* rb = mx + Packed::kBias;
    const float* rw = rb + Packed::kBias;

    const float* tap[kMaxKernel];
    fill_taps(tap, L.ring, L.wp, L.cols, L.dilation, K);

    const bool has_next = li + 1U < kLayers;
    const Layer* N = has_next ? &layers_[li + 1U] : nullptr;
    const bool write_out = out_dst != nullptr || has_next;
    float* __restrict__ dst =
        out_dst != nullptr ? out_dst : (has_next ? N->ring + N->wp : nullptr);
    const std::uint32_t nrs =
        out_dst != nullptr ? out_stride : (has_next ? N->rs : 0U);

    for (std::size_t f = begin; f < end; ++f) {
        float a[C];
        for (std::uint32_t i = 0; i < C; ++i)
            a[i] = cb[i];

        for (std::uint32_t k = 0; k < K; ++k) {
            for (std::uint32_t j = 0; j < C; ++j) {
                const float x = tap[k][static_cast<std::size_t>(j) * rs + f];
                for (std::uint32_t i = 0; i < C; ++i)
                    a[i] += w[k * Packed::kTap + j * C + i] * x;
            }
        }
        for (std::uint32_t i = 0; i < C; ++i)
            a[i] += mx[i] * in[f];
        for (std::uint32_t i = 0; i < C; ++i) {
            const float t = a[i] * 0.01F;
            a[i] = a[i] > t ? a[i] : t;
            const std::size_t hoff = static_cast<std::size_t>(f) * head_frame_stride +
                                     static_cast<std::size_t>(i) * head_channel_stride;
            if (head_overwrite) head_base[hoff] = a[i];
            else head_base[hoff] += a[i];
        }

        if (write_out) {
            const float* xin = tap[K - 1U];
            for (std::uint32_t i = 0; i < C; ++i) {
                float r = rb[i];
                for (std::uint32_t j = 0; j < C; ++j)
                    r += rw[Packed::residual_index(j, i)] * a[j];
                r += xin[static_cast<std::size_t>(i) * rs + f];
                dst[static_cast<std::size_t>(i) * nrs + f] = r;
            }
        }
    }
}

#if !defined(__arm__) || !NAM_A2_HELION_NEON
// 非 ARMv7 NEON：可编译、可 link，但不可用；调用方按 available() 回落到 f32。
// NEON 实现与 INT16 后端放在 neon_armv7.cpp。
std::size_t FullInt16::arena_bytes(std::uint32_t max_frames) noexcept {
    (void)max_frames;
    return 0U;
}

bool FullInt16::allocate(std::span<std::byte> arena) noexcept {
    (void)arena;
    return false;
}

bool FullInt16::allocate_workspace(Workspace& ws) noexcept {
    (void)ws;
    ready_ = false;
    weights_ = nullptr;
    rings_ = nullptr;
    block_ = nullptr;
    block_tail_ = nullptr;
    return false;
}

bool FullInt16::prepare() noexcept { return false; }

void FullInt16::reset() noexcept {}

void FullInt16::process(const float* in, float* out, std::size_t n) noexcept {
    (void)in;
    if (n > fp32_.max_frames_) n = fp32_.max_frames_;
    if (out != nullptr && n != 0U) rt::memset(out, 0, n * sizeof(float));
}

void FullInt16::process_prefix(const float* in, std::size_t n, float* boundary_out,
                               float* head_partial_out, std::uint32_t split) noexcept {
    (void)in;
    (void)n;
    (void)boundary_out;
    (void)head_partial_out;
    (void)split;
}

void FullInt16::process_tail(const float* dry, std::size_t n, const float* boundary_in,
                             const float* head_partial_in, float* out,
                             std::uint32_t split) noexcept {
    (void)dry;
    (void)boundary_in;
    (void)head_partial_in;
    (void)split;
    if (n > fp32_.max_frames_) n = fp32_.max_frames_;
    if (out != nullptr && n != 0U) rt::memset(out, 0, n * sizeof(float));
}

void FullInt16::reset_parallel() noexcept {}
#endif

template class Model<kFullChannels>;
template class Model<kLiteChannels>;

} // namespace nam_a2::helion
