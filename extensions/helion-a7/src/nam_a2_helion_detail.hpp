// SPDX-License-Identifier: MPL-2.0
//
// nam-a2-engine / extensions/helion-a7 —— NAM A2 后端共享的内部布局工具
//
// 从 Helion 的 nam_a2_detail.hpp 迁入并去掉 Helion Arena / minilib 依赖：
// 这里只放与指令集无关的布局计算——环形缓冲几何、基于 span 的 32B 对齐
// 分配、权重打包偏移——以及 freestanding 友好的内存/数学原语。
// 只有本扩展的 .cpp 会包含它，不进公共头。
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "nam_a2_helion.hpp"

namespace nam_a2::helion {

namespace rt {

inline void* memcpy(void* dst, const void* src, std::size_t n) noexcept {
    return __builtin_memcpy(dst, src, n);
}

inline void* memmove(void* dst, const void* src, std::size_t n) noexcept {
    return __builtin_memmove(dst, src, n);
}

inline void* memset(void* dst, int value, std::size_t n) noexcept {
    return __builtin_memset(dst, value, n);
}

template <std::size_t Align, typename T>
[[nodiscard]] inline T* assume_aligned(T* p) noexcept {
    return static_cast<T*>(__builtin_assume_aligned(p, Align));
}

template <std::size_t Align, typename T>
[[nodiscard]] inline const T* assume_aligned(const T* p) noexcept {
    return static_cast<const T*>(__builtin_assume_aligned(p, Align));
}

inline float fabs(float x) noexcept { return __builtin_fabsf(x); }

inline bool isfinite(float x) noexcept {
    std::uint32_t bits = 0;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7F800000U) != 0x7F800000U;
}

// C++ 的 lround（四舍五入、.5 远离零）。调用点只在 |x| <= 32767（INT16
// 权重定标）和 48 kHz 采样率转换附近，double 的整数部分与小数为精确差；
// 这里不依赖 libm / std::lround，保持 freestanding 闭合。
inline long lround(double x) noexcept {
    const long truncated = static_cast<long>(x); // 向零截断
    const double fraction = x - static_cast<double>(truncated);
    if (fraction >= 0.5) return truncated + 1;
    if (fraction <= -0.5) return truncated - 1;
    return truncated;
}

// 在 [ptr, ptr + space) 内找 alignment 对齐、可容纳 size 字节的起点。
inline void* align(std::size_t alignment, std::size_t size, void*& ptr,
                   std::size_t& space) noexcept {
    if (alignment == 0U || (alignment & (alignment - 1U)) != 0U) return nullptr;
    const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t aligned =
        (addr + (alignment - 1U)) & ~static_cast<std::uintptr_t>(alignment - 1U);
    const std::size_t diff = static_cast<std::size_t>(aligned - addr);
    if (diff > space || size > space - diff) return nullptr;
    ptr = reinterpret_cast<void*>(aligned);
    space -= diff;
    return ptr;
}

} // namespace rt

namespace detail {

constexpr std::size_t kA2Align = 32U;
constexpr std::uint32_t kA2AlignFrames = kA2Align / sizeof(float);

constexpr std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return (v + (a - 1U)) & ~(a - 1U);
}

constexpr std::uint32_t ring_cols(std::uint32_t lookback, std::uint32_t max_frames) noexcept {
    return static_cast<std::uint32_t>(align_up(lookback + max_frames, kA2AlignFrames));
}

constexpr std::uint32_t ring_stride(std::uint32_t cols, std::uint32_t max_frames) noexcept {
    const auto rs = static_cast<std::uint32_t>(align_up(cols + max_frames, kA2AlignFrames));
    // 避免相邻行刚好相隔 4096 B、落进相同的 L1D set。
    return (rs & 1023U) == 0U ? rs + kA2AlignFrames : rs;
}

template <class T> constexpr std::size_t aligned_bytes(std::size_t count) noexcept {
    return count * sizeof(T) + kA2Align - 1U;
}

// 与 Helion Arena 的顺序 bump 行为一致：每次分配预留 count*sizeof+31 字节，
// 在预留块内把起点 32B 对齐。span 起点不要求对齐。
class Workspace {
  public:
    constexpr Workspace() noexcept = default;
    explicit constexpr Workspace(std::span<std::byte> mem) noexcept : mem_(mem) {}

    template <class T> [[nodiscard]] T* alloc_aligned(std::size_t count) noexcept {
        const std::size_t reserve = aligned_bytes<T>(count);
        if (cur_ > mem_.size() || reserve > mem_.size() - cur_) return nullptr;
        void* ptr = mem_.data() + cur_;
        std::size_t space = reserve;
        cur_ += reserve;
        return static_cast<T*>(rt::align(kA2Align, count * sizeof(T), ptr, space));
    }

    [[nodiscard]] constexpr std::size_t used() const noexcept { return cur_; }
    [[nodiscard]] constexpr std::size_t capacity() const noexcept { return mem_.size(); }

  private:
    std::span<std::byte> mem_;
    std::size_t cur_{0};
};

template <std::uint32_t C> struct A2Weights {
    static constexpr bool kLite = C == kLiteChannels;
    static constexpr std::uint32_t kTap = kLite ? 12U : C * C;
    static constexpr std::uint32_t kBias = kLite ? 4U : C;
    static constexpr std::uint32_t kResidual = kLite ? 12U : C * C;
    static constexpr std::uint32_t kHeadTap = kLite ? 4U : C;
    static_assert(kTap % 4U == 0U && kBias % 4U == 0U && kResidual % 4U == 0U);
    static_assert(kLite || (C % kA2AlignFrames == 0U && kBias % kA2AlignFrames == 0U));

    // 每层：[conv] [conv_bias] [mixin] [resid_bias] [resid]。
    static constexpr std::uint32_t layer_size(std::uint32_t k) noexcept {
        return k * kTap + 3U * kBias + kResidual;
    }
    static constexpr std::uint32_t aligned_offset(std::uint32_t off) noexcept {
        return static_cast<std::uint32_t>(align_up(off, kA2AlignFrames));
    }
    static constexpr std::uint32_t head_offset() noexcept {
        std::uint32_t off = C; // rechannel
        for (std::uint32_t k : kKernel)
            off = aligned_offset(off) + layer_size(k);
        return aligned_offset(off);
    }
    static constexpr std::uint32_t kPackedWeights = head_offset() + kHeadKernel * kHeadTap;

    static constexpr std::uint32_t residual_index(std::uint32_t j, std::uint32_t i) noexcept {
        if constexpr (C == kFullChannels)
            return (i / 4U) * (C * 4U) + j * 4U + i % 4U; // [half][in][out_lane]
        else
            return j * C + i;
    }
};

inline void fill_taps(const float** tap, const float* ring, std::uint32_t wp, std::uint32_t cols,
                      std::uint32_t dilation, std::uint32_t k) noexcept {
    for (std::uint32_t i = 0, d = (k - 1U) * dilation; i + 1U < k; ++i, d -= dilation)
        tap[i] = ring + (wp >= d ? wp - d : wp + cols - d);
    tap[k - 1U] = ring + wp;
}

} // namespace detail

} // namespace nam_a2::helion
