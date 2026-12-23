// SPDX-License-Identifier: MPL-2.0
//
// nam-a2-engine / extensions/helion-a7 —— NAM A2 的 ARMv7 NEON 实现（Cortex-A7）
//
// 从 Helion 的 libhelion/src/nam_a2_neon.cpp 迁入（MPL-2.0，
// Copyright (c) 2026 PP Kun (PPKunOfficial)），保留手写 A32 汇编、双缓冲
// 权重/输入预取、Lite 8 帧权重复用与 INT16 混合精度后端；移除 Helion
// minilib / Arena / 测量采样依赖。
//
//   - Full：4 帧 × 8 输出单遍累加，输入与权重双缓冲，大 dilation 预取
//   - Lite：8 帧复用 3×3 权重（4 帧尾核），lane vmla，低 d 寄存器不搬权重
//   - FullInt16：逐层定标 + vmlal.s16，削顶统计按 block 由 tail 合并
// 非 ARMv7 NEON（或 -DNAM_A2_HELION_SCALAR=1）构建本文件编译成空目标文件。
#include "nam_a2_helion.hpp"

#include <algorithm>
#include <bit>
#include <limits>

#include "nam_a2_helion_detail.hpp"

#if defined(__arm__) && NAM_A2_HELION_NEON

#include <arm_neon.h>
#if defined(__ARM_FEATURE_FMA)
#define HELION_HEAD_FMA(a, b, c) vfmaq_f32((a), (b), (c))
#else
#define HELION_HEAD_FMA(a, b, c) vmlaq_f32((a), (b), (c))
#endif

namespace nam_a2::helion {

using namespace detail;

namespace {

#if NAM_A2_HELION_NEON
// Full：每次将一个输入通道的 4 帧和两组权重用于 8 个独立累加器。
// 交错载入 j+1 的 x/权重，最后一通道和 mixin 不读下一组。
#define HELION_FULL_MAC(W0, W1, X0, X1, NEXT_X, NEXT_W) \
    "vmla.f32 %q[a0], " W0 ", " X0 "[0]\n\t" NEXT_X \
    "vmla.f32 %q[b0], " W1 ", " X0 "[0]\n\t" \
    "vmla.f32 %q[a1], " W0 ", " X0 "[1]\n\t" NEXT_W \
    "vmla.f32 %q[b1], " W1 ", " X0 "[1]\n\t" \
    "vmla.f32 %q[a2], " W0 ", " X1 "[0]\n\t" \
    "vmla.f32 %q[b2], " W1 ", " X1 "[0]\n\t" \
    "vmla.f32 %q[a3], " W0 ", " X1 "[1]\n\t" \
    "vmla.f32 %q[b3], " W1 ", " X1 "[1]\n\t"
#define HELION_FULL_X0 "vld1.32 {d0, d1}, [%[x]], %[rs]\n\t"
#define HELION_FULL_W0 "vld1.32 {d2-d5}, [%[w]:256]!\n\t"
#define HELION_FULL_X1 "vld1.32 {d6, d7}, [%[x]], %[rs]\n\t"
#define HELION_FULL_W1 "vld1.32 {d8-d11}, [%[w]:256]!\n\t"
// 四路交错：先发 4 条 vmul 再发 4 条 vmax，避免同一寄存器上的
// vmul→vmax 串行依赖在 Cortex-A7 上每次吃满 5~6 cycle 停顿。
#define HELION_FULL_RELU4(A, B, C, D) \
    "vmul.f32 q1, %q[" #A "], q0\n\t" \
    "vmul.f32 q2, %q[" #B "], q0\n\t" \
    "vmul.f32 q3, %q[" #C "], q0\n\t" \
    "vmul.f32 q4, %q[" #D "], q0\n\t" \
    "vmax.f32 %q[" #A "], %q[" #A "], q1\n\t" \
    "vmax.f32 %q[" #B "], %q[" #B "], q2\n\t" \
    "vmax.f32 %q[" #C "], %q[" #C "], q3\n\t" \
    "vmax.f32 %q[" #D "], %q[" #D "], q4\n\t"

struct FullFrames {
    float32x4_t a0, a1, a2, a3;
    float32x4_t b0, b1, b2, b3;
};

[[gnu::always_inline]] inline FullFrames
full_conv4(const float* const* tap, std::uint32_t k, std::size_t fbytes, std::size_t rsbytes,
           const float* w, const float* cb, const float* in, bool prefetch) noexcept {
    register float32x4_t a0 asm("q8"), a1 asm("q9"), a2 asm("q10"), a3 asm("q11");
    register float32x4_t b0 asm("q12"), b1 asm("q13"), b2 asm("q14"), b3 asm("q15");
    const float* x;
    // tap[k] 是最后一个 tap 的哨兵：预取始终在已分配的 ring 内。
    __asm__ volatile(
        "vld1.32 {d0-d3}, [%[cb]:256]!\n\t"
        "vmov %q[a0], q0\n\t" "vmov %q[a1], q0\n\t"
        "vmov %q[a2], q0\n\t" "vmov %q[a3], q0\n\t"
        "vmov %q[b0], q1\n\t" "vmov %q[b1], q1\n\t"
        "vmov %q[b2], q1\n\t" "vmov %q[b3], q1\n\t"
        "1:\n\t"
        "cmp %[pf], #0\n\t"
        "beq 2f\n\t"
        "ldr %[x], [%[tap], #4]\n\t"
        "pld [%[x], %[f]]\n\t"
        "2:\n\t"
        "ldr %[x], [%[tap]], #4\n\t"
        "add %[x], %[x], %[f]\n\t"
        HELION_FULL_X0 HELION_FULL_W0
        HELION_FULL_MAC("q1", "q2", "d0", "d1", HELION_FULL_X1, HELION_FULL_W1)
        HELION_FULL_MAC("q4", "q5", "d6", "d7", HELION_FULL_X0, HELION_FULL_W0)
        HELION_FULL_MAC("q1", "q2", "d0", "d1", HELION_FULL_X1, HELION_FULL_W1)
        HELION_FULL_MAC("q4", "q5", "d6", "d7", HELION_FULL_X0, HELION_FULL_W0)
        HELION_FULL_MAC("q1", "q2", "d0", "d1", HELION_FULL_X1, HELION_FULL_W1)
        HELION_FULL_MAC("q4", "q5", "d6", "d7", HELION_FULL_X0, HELION_FULL_W0)
        HELION_FULL_MAC("q1", "q2", "d0", "d1", HELION_FULL_X1, HELION_FULL_W1)
        HELION_FULL_MAC("q4", "q5", "d6", "d7", "", "")
        "subs %[k], %[k], #1\n\t"
        "bne 1b\n\t"
        "vld1.32 {d0, d1}, [%[in]]\n\t"
        "vld1.32 {d2-d5}, [%[cb]:256]\n\t" // cb 已指向相邻的 mixin。
        HELION_FULL_MAC("q1", "q2", "d0", "d1", "", "")
        "vdup.32 q0, %[slope]\n\t"
        HELION_FULL_RELU4(a0, a1, a2, a3)
        HELION_FULL_RELU4(b0, b1, b2, b3)
        : [a0] "=&w"(a0), [a1] "=&w"(a1), [a2] "=&w"(a2), [a3] "=&w"(a3),
          [b0] "=&w"(b0), [b1] "=&w"(b1), [b2] "=&w"(b2), [b3] "=&w"(b3),
          [tap] "+&r"(tap), [k] "+&r"(k), [w] "+&r"(w), [cb] "+&r"(cb), [x] "=&r"(x)
        : [f] "r"(fbytes), [rs] "r"(rsbytes), [in] "r"(in),
          [pf] "r"(static_cast<std::uint32_t>(prefetch)), [slope] "r"(std::bit_cast<std::uint32_t>(0.01F))
        : "q0", "q1", "q2", "q3", "q4", "q5", "cc", "memory");
    return {a0, a1, a2, a3, b0, b1, b2, b3};
}

#if defined(__arm__)
#define HELION_INT16_MAC(W0, W1, X, NEXT_X, NEXT_W) \
    "vmlal.s16 %q[a0], " W0 ", " X "[0]\n\t" NEXT_X \
    "vmlal.s16 %q[b0], " W1 ", " X "[0]\n\t" \
    "vmlal.s16 %q[a1], " W0 ", " X "[1]\n\t" NEXT_W \
    "vmlal.s16 %q[b1], " W1 ", " X "[1]\n\t" \
    "vmlal.s16 %q[a2], " W0 ", " X "[2]\n\t" \
    "vmlal.s16 %q[b2], " W1 ", " X "[2]\n\t" \
    "vmlal.s16 %q[a3], " W0 ", " X "[3]\n\t" \
    "vmlal.s16 %q[b3], " W1 ", " X "[3]\n\t"
#define HELION_INT16_X0 "vld1.16 {d0}, [%[x]], %[rs]\n\t"
#define HELION_INT16_X1 "vld1.16 {d4}, [%[x]], %[rs]\n\t"
#define HELION_INT16_W0 "vld1.16 {d2,d3}, [%[w]:128]!\n\t"
#define HELION_INT16_W1 "vld1.16 {d6,d7}, [%[w]:128]!\n\t"
#define HELION_INT16_MAC01 HELION_INT16_MAC("d2", "d3", "d0", HELION_INT16_X1, HELION_INT16_W1)
#define HELION_INT16_MAC10 HELION_INT16_MAC("d6", "d7", "d4", HELION_INT16_X0, HELION_INT16_W0)
#define HELION_INT16_ZERO(A) "veor %q[" #A "], %q[" #A "], %q[" #A "]\n\t"
#define HELION_INT16_FLOAT(A, S, B, M, X, L) \
    "vcvt.f32.s32 %q[" #A "], %q[" #A "]\n\t" \
    "vmul.f32 %q[" #A "], %q[" #A "], " S "\n\t" \
    "vadd.f32 %q[" #A "], %q[" #A "], " B "\n\t" \
    "vmla.f32 %q[" #A "], " M ", " X "[" L "]\n\t"

[[gnu::always_inline]] inline FullFrames
full_conv_int16(const std::int16_t* const* tap, std::uint32_t k, std::size_t fbytes,
                std::size_t rsbytes, const std::int16_t* w, const float* cb,
                const float* scale, const float* in) noexcept {
    register float32x4_t a0 asm("q8"), a1 asm("q9"), a2 asm("q10"), a3 asm("q11");
    register float32x4_t b0 asm("q12"), b1 asm("q13"), b2 asm("q14"), b3 asm("q15");
    const std::int16_t* x;
    __asm__ volatile(
        HELION_INT16_ZERO(a0) HELION_INT16_ZERO(a1) HELION_INT16_ZERO(a2) HELION_INT16_ZERO(a3)
        HELION_INT16_ZERO(b0) HELION_INT16_ZERO(b1) HELION_INT16_ZERO(b2) HELION_INT16_ZERO(b3)
        "1:\n\t"
        "ldr %[x], [%[tap]], #4\n\t"
        "add %[x], %[x], %[f]\n\t"
        HELION_INT16_X0 HELION_INT16_W0
        HELION_INT16_MAC01 HELION_INT16_MAC10 HELION_INT16_MAC01 HELION_INT16_MAC10
        HELION_INT16_MAC01 HELION_INT16_MAC10 HELION_INT16_MAC01
        HELION_INT16_MAC("d6", "d7", "d4", "", "")
        "subs %[k], %[k], #1\n\t"
        "bne 1b\n\t"
        "vld1.32 {d0-d3}, [%[cb]:256]!\n\t"
        "vld1.32 {d4-d7}, [%[scale]:256]\n\t"
        "vld1.32 {d8-d11}, [%[cb]:256]\n\t"
        "vld1.32 {d12,d13}, [%[in]]\n\t"
        HELION_INT16_FLOAT(a0, "q2", "q0", "q4", "d12", "0")
        HELION_INT16_FLOAT(b0, "q3", "q1", "q5", "d12", "0")
        HELION_INT16_FLOAT(a1, "q2", "q0", "q4", "d12", "1")
        HELION_INT16_FLOAT(b1, "q3", "q1", "q5", "d12", "1")
        HELION_INT16_FLOAT(a2, "q2", "q0", "q4", "d13", "0")
        HELION_INT16_FLOAT(b2, "q3", "q1", "q5", "d13", "0")
        HELION_INT16_FLOAT(a3, "q2", "q0", "q4", "d13", "1")
        HELION_INT16_FLOAT(b3, "q3", "q1", "q5", "d13", "1")
        "vdup.32 q0, %[slope]\n\t"
        HELION_FULL_RELU4(a0, a1, a2, a3)
        HELION_FULL_RELU4(b0, b1, b2, b3)
        : [a0] "=&w"(a0), [a1] "=&w"(a1), [a2] "=&w"(a2), [a3] "=&w"(a3),
          [b0] "=&w"(b0), [b1] "=&w"(b1), [b2] "=&w"(b2), [b3] "=&w"(b3),
          [tap] "+&r"(tap), [k] "+&r"(k), [w] "+&r"(w), [cb] "+&r"(cb), [x] "=&r"(x)
        : [f] "r"(fbytes), [rs] "r"(rsbytes), [scale] "r"(scale), [in] "r"(in),
          [slope] "r"(std::bit_cast<std::uint32_t>(0.01F))
        : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "cc", "memory");
    return {a0, a1, a2, a3, b0, b1, b2, b3};
}

#undef HELION_INT16_FLOAT
#undef HELION_INT16_ZERO
#undef HELION_INT16_MAC10
#undef HELION_INT16_MAC01
#undef HELION_INT16_W1
#undef HELION_INT16_W0
#undef HELION_INT16_X1
#undef HELION_INT16_X0
#undef HELION_INT16_MAC

inline int16x4_t quantize4(float32x4_t samples, float32x4_t gain,
                           int32x4_t& peak_acc) noexcept {
    const float32x4_t scaled = vmulq_f32(samples, gain);
    const uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(scaled), vdupq_n_u32(0x80000000U));
    const auto half = vreinterpretq_f32_u32(vorrq_u32(sign, vdupq_n_u32(0x3f000000U)));
    const int32x4_t rounded = vcvtq_s32_f32(vaddq_f32(scaled, half));
    // 削顶检测：vcvt 只会饱和到 int32，vqmovn 才削到 int16，所以在这里取量化前幅值。
    peak_acc = vmaxq_s32(peak_acc, vabsq_s32(rounded));
    return vqmovn_s32(rounded);
}
#endif

#undef HELION_FULL_RELU4
#undef HELION_FULL_W1
#undef HELION_FULL_X1
#undef HELION_FULL_W0
#undef HELION_FULL_X0
#undef HELION_FULL_MAC

// Lite：一个 tap 的 9 个系数都驻留低 d 寄存器，三个输入行各载入一次。
#define HELION_LITE_MAC(A, X, W) "vmla.f32 %q[" #A "], " X ", " W "\n\t"
#define HELION_LITE_M0(X) \
    HELION_LITE_MAC(a0, X, "d0[0]") HELION_LITE_MAC(a1, X, "d0[1]") HELION_LITE_MAC(a2, X, "d1[0]")
#define HELION_LITE_M1(X) \
    HELION_LITE_MAC(a0, X, "d1[1]") HELION_LITE_MAC(a1, X, "d2[0]") HELION_LITE_MAC(a2, X, "d2[1]")
#define HELION_LITE_M2(X) \
    HELION_LITE_MAC(a0, X, "d3[0]") HELION_LITE_MAC(a1, X, "d3[1]") HELION_LITE_MAC(a2, X, "d4[0]")
#define HELION_LITE_W \
    "vld1.32 {d0-d3}, [%[w]:128]!\n\t" \
    "vld1.32 {d4, d5}, [%[w]:128]!\n\t"
#define HELION_LITE_CONV_LOAD(DLO, DHI, POST) \
    ".if %c[wide]\n\t" "vld1.32 {" DHI "}, [%[x]]" POST "\n\t" \
    ".else\n\t" "vld1.32 {" DLO "}, [%[x]]" POST "\n\t" ".endif\n\t"
#define HELION_LITE_X0 HELION_LITE_CONV_LOAD("d6, d7", "d6-d9", ", %[rs]")
#define HELION_LITE_X1 HELION_LITE_CONV_LOAD("d10, d11", "d10-d13", ", %[rs]")
#define HELION_LITE_X2 HELION_LITE_CONV_LOAD("d14, d15", "d14-d17", "")
#define HELION_LITE_CONV_MAC(C, XLO, XHI, W) \
    HELION_LITE_MAC(a##C, XLO, W) \
    ".if %c[wide]\n\t" HELION_LITE_MAC(b##C, XHI, W) ".endif\n\t"
#define HELION_LITE_CONV_J0(C, W) HELION_LITE_CONV_MAC(C, "q3", "q4", W)
#define HELION_LITE_CONV_J12 \
    HELION_LITE_CONV_MAC(0, "q5", "q6", "d1[1]") HELION_LITE_CONV_MAC(1, "q5", "q6", "d2[0]") \
    HELION_LITE_CONV_MAC(2, "q5", "q6", "d2[1]") HELION_LITE_CONV_MAC(0, "q7", "q8", "d3[0]") \
    HELION_LITE_CONV_MAC(1, "q7", "q8", "d3[1]") HELION_LITE_CONV_MAC(2, "q7", "q8", "d4[0]")

struct LiteFrames {
    float32x4_t a0, a1, a2;
};

struct LiteTile {
    LiteFrames lo, hi;
};

// 8 帧共用同一组权重；不足 8 帧时由同一指令模板实例化 4 帧尾核。
template <bool Wide>
[[gnu::always_inline]] inline auto
lite_conv(const float* const* tap, std::uint32_t k, std::size_t fbytes, std::size_t rsbytes,
          const float* w, const float* cb) noexcept {
    register float32x4_t a0 asm("q9"), b0 asm("q10"), a1 asm("q11"), b1 asm("q12");
    register float32x4_t a2 asm("q13"), b2 asm("q14");
    const float* x;
    std::uint32_t remaining = k - 1U; // k6/k15 均至少有一个流水 tap。
    __asm__ volatile(
        "vld1.32 {d0, d1}, [%[cb]:128]\n\t"
        "vdup.32 %q[a0], d0[0]\n\t"
        "vdup.32 %q[a1], d0[1]\n\t"
        "vdup.32 %q[a2], d1[0]\n\t"
        ".if %c[wide]\n\t"
        "vmov %q[b0], %q[a0]\n\t" "vmov %q[b1], %q[a1]\n\t" "vmov %q[b2], %q[a2]\n\t"
        ".endif\n\t"
        "ldr %[x], [%[tap]], #4\n\t"
        "add %[x], %[x], %[f]\n\t"
        HELION_LITE_X0
        "1:\n\t"
        HELION_LITE_W HELION_LITE_X1
        HELION_LITE_CONV_J0(0, "d0[0]")
        HELION_LITE_X2
        HELION_LITE_CONV_J0(1, "d0[1]")
        "ldr %[x], [%[tap]], #4\n\t"
        HELION_LITE_CONV_J0(2, "d1[0]")
        "add %[x], %[x], %[f]\n\t"
        HELION_LITE_X0 // 下一 tap 的 j=0，与当前 j=1/2 的 MAC 交错。
        HELION_LITE_CONV_J12
        "subs %[k], %[k], #1\n\t"
        "bne 1b\n\t"
        // 最后一组 x0 已就绪；不再读取下一 tap。
        HELION_LITE_W HELION_LITE_X1
        HELION_LITE_CONV_J0(0, "d0[0]")
        HELION_LITE_X2
        HELION_LITE_CONV_J0(1, "d0[1]") HELION_LITE_CONV_J0(2, "d1[0]")
        HELION_LITE_CONV_J12
        : [a0] "=&w"(a0), [a1] "=&w"(a1), [a2] "=&w"(a2),
          [b0] "=&w"(b0), [b1] "=&w"(b1), [b2] "=&w"(b2),
          [tap] "+&r"(tap), [k] "+&r"(remaining), [w] "+&r"(w), [x] "=&r"(x)
        : [f] "r"(fbytes), [rs] "r"(rsbytes), [cb] "r"(cb), [wide] "i"(Wide)
        : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "cc", "memory");
    if constexpr (Wide)
        return LiteTile{{a0, a1, a2}, {b0, b1, b2}};
    else
        return LiteFrames{a0, a1, a2};
}

#define HELION_LITE_RELU(A, B) \
    "vmul.f32 q3, %q[" #A "], q0\n\t" "vmul.f32 q4, %q[" #B "], q0\n\t" \
    "vmax.f32 %q[" #A "], %q[" #A "], q3\n\t" "vmax.f32 %q[" #B "], %q[" #B "], q4\n\t"
#define HELION_LITE_RES8(XLO, XHI, D0, D1, D2) \
    "vmla.f32 q3, " XLO ", " D0 "\n\t" "vmla.f32 q4, " XHI ", " D0 "\n\t" \
    "vmla.f32 q5, " XLO ", " D1 "\n\t" "vmla.f32 q6, " XHI ", " D1 "\n\t" \
    "vmla.f32 q7, " XLO ", " D2 "\n\t" "vmla.f32 q8, " XHI ", " D2 "\n\t"
#define HELION_LITE_RES8_STORE(R0, R1, D, XSTEP, DSTEP) \
    "vld1.32 {d0-d3}, [%[xin]]" XSTEP "\n\t" \
    "vadd.f32 " R0 ", " R0 ", q0\n\t" "vadd.f32 " R1 ", " R1 ", q1\n\t" \
    "vst1.32 {" D "}, [%[dst]]" DSTEP "\n\t"

[[gnu::always_inline]] inline void
lite_finish8(LiteTile tile, const float* in, float* head, std::size_t hsbytes, bool accumulate,
             float* dst, const float* xin, std::size_t nrsbytes, std::size_t rsbytes,
             const float* mx) noexcept {
    register float32x4_t a0 asm("q9") = tile.lo.a0, b0 asm("q10") = tile.hi.a0;
    register float32x4_t a1 asm("q11") = tile.lo.a1, b1 asm("q12") = tile.hi.a1;
    register float32x4_t a2 asm("q13") = tile.lo.a2, b2 asm("q14") = tile.hi.a2;
    __asm__ volatile(
        "vld1.32 {d0, d1}, [%[w]:128]!\n\t"
        "vld1.32 {d6-d9}, [%[in]]\n\t"
        HELION_LITE_MAC(a0, "q3", "d0[0]") HELION_LITE_MAC(b0, "q4", "d0[0]")
        HELION_LITE_MAC(a1, "q3", "d0[1]") HELION_LITE_MAC(b1, "q4", "d0[1]")
        HELION_LITE_MAC(a2, "q3", "d1[0]") HELION_LITE_MAC(b2, "q4", "d1[0]")
        "vdup.32 q0, %[slope]\n\t"
        HELION_LITE_RELU(a0, b0) HELION_LITE_RELU(a1, b1) HELION_LITE_RELU(a2, b2)
        "cmp %[acc], #0\n\t"
        "beq 1f\n\t"
        "vld1.32 {d6-d9}, [%[h]]\n\t"
        "vadd.f32 q3, %q[a0], q3\n\t" "vadd.f32 q4, %q[b0], q4\n\t"
        "vst1.32 {d6-d9}, [%[h]], %[hs]\n\t"
        "vld1.32 {d6-d9}, [%[h]]\n\t"
        "vadd.f32 q3, %q[a1], q3\n\t" "vadd.f32 q4, %q[b1], q4\n\t"
        "vst1.32 {d6-d9}, [%[h]], %[hs]\n\t"
        "vld1.32 {d6-d9}, [%[h]]\n\t"
        "vadd.f32 q3, %q[a2], q3\n\t" "vadd.f32 q4, %q[b2], q4\n\t"
        "vst1.32 {d6-d9}, [%[h]]\n\t"
        "b 2f\n\t"
        "1:\n\t"
        "vst1.32 {d18-d21}, [%[h]], %[hs]\n\t"
        "vst1.32 {d22-d25}, [%[h]], %[hs]\n\t"
        "vst1.32 {d26-d29}, [%[h]]\n\t"
        "2:\n\t"
        "cmp %[dst], #0\n\t"
        "beq 3f\n\t"
        "vld1.32 {d0, d1}, [%[w]:128]!\n\t"
        "vdup.32 q3, d0[0]\n\t" "vdup.32 q4, d0[0]\n\t"
        "vdup.32 q5, d0[1]\n\t" "vdup.32 q6, d0[1]\n\t"
        "vdup.32 q7, d1[0]\n\t" "vdup.32 q8, d1[0]\n\t"
        HELION_LITE_W
        HELION_LITE_RES8("%q[a0]", "%q[b0]", "d0[0]", "d0[1]", "d1[0]")
        HELION_LITE_RES8("%q[a1]", "%q[b1]", "d1[1]", "d2[0]", "d2[1]")
        HELION_LITE_RES8("%q[a2]", "%q[b2]", "d3[0]", "d3[1]", "d4[0]")
        HELION_LITE_RES8_STORE("q3", "q4", "d6-d9", ", %[rs]", ", %[nrs]")
        HELION_LITE_RES8_STORE("q5", "q6", "d10-d13", ", %[rs]", ", %[nrs]")
        HELION_LITE_RES8_STORE("q7", "q8", "d14-d17", "", "")
        "3:"
        : [a0] "+w"(a0), [b0] "+w"(b0), [a1] "+w"(a1), [b1] "+w"(b1),
          [a2] "+w"(a2), [b2] "+w"(b2), [w] "+&r"(mx), [h] "+&r"(head),
          [dst] "+&r"(dst), [xin] "+&r"(xin)
        : [in] "r"(in), [hs] "r"(hsbytes), [acc] "r"(static_cast<unsigned>(accumulate)),
          [rs] "r"(rsbytes), [nrs] "r"(nrsbytes), [slope] "r"(std::bit_cast<std::uint32_t>(0.01F))
        : "q0", "q1", "q2", "q3", "q4", "q5", "q6", "q7", "q8", "cc", "memory");
}

#undef HELION_LITE_RES8_STORE
#undef HELION_LITE_RES8
#undef HELION_LITE_RELU
#undef HELION_LITE_CONV_J12
#undef HELION_LITE_CONV_J0
#undef HELION_LITE_CONV_MAC
#undef HELION_LITE_X2
#undef HELION_LITE_X1
#undef HELION_LITE_X0
#undef HELION_LITE_CONV_LOAD

// Lite mixin：同一个输入向量 x，三条 lane vmla 代替 vmul+vadd。
inline void vmla3(float32x4_t& a0, float32x4_t& a1, float32x4_t& a2, float32x4_t x, float32x2_t wlo,
                  float32x2_t whi) noexcept {
    __asm__("vmla.f32 %q0, %q3, %P4[0]\n\t"
            "vmla.f32 %q1, %q3, %P4[1]\n\t"
            "vmla.f32 %q2, %q3, %P5[0]"
            : "+&w"(a0), "+&w"(a1), "+&w"(a2)
            : "w"(x), "x"(wlo), "x"(whi));
}

// Lite residual 与 conv 的单 tap 同布局。权重及 bias 不经 GPR 偏移表装载。
[[gnu::always_inline]] inline void
lite_resid4(float* dst, const float* xin, std::size_t nrsbytes, std::size_t rsbytes,
            const float* w, const float* rb, float32x4_t a0, float32x4_t a1,
            float32x4_t a2) noexcept {
    register float32x4_t r0 asm("q3"), r1 asm("q4"), r2 asm("q5");
    __asm__ volatile(
        "vld1.32 {d0, d1}, [%[rb]:128]\n\t"
        "vdup.32 %q[a0], d0[0]\n\t"
        "vdup.32 %q[a1], d0[1]\n\t"
        "vdup.32 %q[a2], d1[0]\n\t"
        HELION_LITE_W HELION_LITE_M0("%q[x0]") HELION_LITE_M1("%q[x1]") HELION_LITE_M2("%q[x2]")
        "vld1.32 {d0, d1}, [%[xin]], %[rs]\n\t"
        "vld1.32 {d2, d3}, [%[xin]], %[rs]\n\t"
        "vld1.32 {d4, d5}, [%[xin]]\n\t"
        "vadd.f32 %q[a0], %q[a0], q0\n\t"
        "vadd.f32 %q[a1], %q[a1], q1\n\t"
        "vadd.f32 %q[a2], %q[a2], q2\n\t"
        "vst1.32 {d6, d7}, [%[dst]], %[nrs]\n\t"
        "vst1.32 {d8, d9}, [%[dst]], %[nrs]\n\t"
        "vst1.32 {d10, d11}, [%[dst]]"
        : [a0] "=&w"(r0), [a1] "=&w"(r1), [a2] "=&w"(r2),
          [w] "+&r"(w), [xin] "+&r"(xin), [dst] "+&r"(dst)
        : [rb] "r"(rb), [rs] "r"(rsbytes), [nrs] "r"(nrsbytes),
          [x0] "w"(a0), [x1] "w"(a1), [x2] "w"(a2)
        : "q0", "q1", "q2", "memory");
}

#undef HELION_LITE_W
#undef HELION_LITE_M2
#undef HELION_LITE_M1
#undef HELION_LITE_M0
#undef HELION_LITE_MAC

// Full residual：8 个通道各带 4 帧，q1..q4 一次算一半输出，q0 轮流读权重和 xin。
#define HELION_RESID_MAC(A) \
    "vld1.32 {d0, d1}, [%[rw]:128]!\n\t" \
    "vmla.f32 q1, %q[" #A "], d0[0]\n\t" \
    "vmla.f32 q2, %q[" #A "], d0[1]\n\t" \
    "vmla.f32 q3, %q[" #A "], d1[0]\n\t" \
    "vmla.f32 q4, %q[" #A "], d1[1]\n\t"
#define HELION_RESID_STORE(Q, D) \
    "vld1.32 {d0, d1}, [%[xin]], %[rs]\n\t" \
    "vadd.f32 " Q ", " Q ", q0\n\t" \
    "vst1.32 {" D "}, [%[dst]], %[nrs]\n\t"

[[gnu::always_inline]] inline void
full_resid4(float* dst, const float* xin, std::size_t nrsbytes, std::size_t rsbytes,
            const float* rw, const float* rb, float32x4_t a0, float32x4_t a1, float32x4_t a2,
            float32x4_t a3, float32x4_t b0, float32x4_t b1, float32x4_t b2,
            float32x4_t b3) noexcept {
    std::uint32_t halves = 2U;
    __asm__ volatile(
        "1:\n\t"
        "vld1.32 {d0, d1}, [%[rb]:128]!\n\t"
        "vdup.32 q1, d0[0]\n\t"
        "vdup.32 q2, d0[1]\n\t"
        "vdup.32 q3, d1[0]\n\t"
        "vdup.32 q4, d1[1]\n\t"
        HELION_RESID_MAC(a0) HELION_RESID_MAC(a1) HELION_RESID_MAC(a2) HELION_RESID_MAC(a3)
        HELION_RESID_MAC(b0) HELION_RESID_MAC(b1) HELION_RESID_MAC(b2) HELION_RESID_MAC(b3)
        HELION_RESID_STORE("q1", "d2, d3") HELION_RESID_STORE("q2", "d4, d5")
        HELION_RESID_STORE("q3", "d6, d7") HELION_RESID_STORE("q4", "d8, d9")
        "subs %[halves], %[halves], #1\n\t"
        "bne 1b"
        : [rw] "+&r"(rw), [rb] "+&r"(rb), [xin] "+&r"(xin), [dst] "+&r"(dst),
          [halves] "+&r"(halves)
        : [rs] "r"(rsbytes), [nrs] "r"(nrsbytes),
          [a0] "w"(a0), [a1] "w"(a1), [a2] "w"(a2), [a3] "w"(a3),
          [b0] "w"(b0), [b1] "w"(b1), [b2] "w"(b2), [b3] "w"(b3)
        : "q0", "q1", "q2", "q3", "q4", "cc", "memory");
}

#undef HELION_RESID_STORE
#undef HELION_RESID_MAC

// [帧][通道] -> [通道][帧]；residual 现在可让每个 lane 并行处理一帧。
inline void transpose_frames(float32x4_t& a, float32x4_t& b, float32x4_t& c,
                             float32x4_t& d) noexcept {
    __asm__("vtrn.32 %q0, %q1\n\t"
            "vtrn.32 %q2, %q3\n\t"
            "vswp %f0, %e2\n\t"
            "vswp %f1, %e3"
            : "+&w"(a), "+&w"(b), "+&w"(c), "+&w"(d));
}

// 跨帧组而非跨通道拆链：每个输出仍按 bias, tap0:c0/c1/c2, … 的顺序累加。
// 3 组时先取 8 帧（! 前进 32 B），再取 4 帧并向后移 28 B，到达下一 tap。
#define HELION_LITE_HEAD_ROW(H, D, L) \
    "vld1.32 {d2-d5}, [%[" #H "]]!\n\t" \
    "vld1.32 {d6, d7}, [%[" #H "]], %[step]\n\t" \
    "vmla.f32 %q[y0], q1, " D "[" L "]\n\t" \
    "vmla.f32 %q[y1], q2, " D "[" L "]\n\t" \
    "vmla.f32 %q[y2], q3, " D "[" L "]\n\t"
#define HELION_LITE_HEAD_TAIL(H, D, L) \
    "vld1.32 {d2, d3}, [%[" #H "]], %[step]\n\t" \
    "vmla.f32 %q[y0], q1, " D "[" L "]\n\t"

template <unsigned Groups>
inline void lite_head_frames(float* out, const float* h0, std::size_t hs, const float* w,
                             float32x4_t bias, float32x4_t scale) noexcept {
    static_assert(Groups == 1U || Groups == 3U);
    const float* h1 = h0 + hs;
    const float* h2 = h1 + hs;
    const int step = Groups == 3U ? -28 : 4;
    std::uint32_t k = kHeadKernel;
    float32x4_t y0, y1, y2;
    __asm__ volatile(
        "vmov %q[y0], %q[bias]\n\t"
        ".if %c[groups] == 3\n\t"
        "vmov %q[y1], %q[bias]\n\t"
        "vmov %q[y2], %q[bias]\n\t"
        ".endif\n\t"
        "1:\n\t"
        "vld1.32 {d0, d1}, [%[w]:128]!\n\t"
        ".if %c[groups] == 3\n\t"
        HELION_LITE_HEAD_ROW(h0, "d0", "0") HELION_LITE_HEAD_ROW(h1, "d0", "1")
        HELION_LITE_HEAD_ROW(h2, "d1", "0")
        ".else\n\t"
        HELION_LITE_HEAD_TAIL(h0, "d0", "0") HELION_LITE_HEAD_TAIL(h1, "d0", "1")
        HELION_LITE_HEAD_TAIL(h2, "d1", "0")
        ".endif\n\t"
        "subs %[k], %[k], #1\n\t"
        "bne 1b"
        : [y0] "=&w"(y0), [y1] "=&w"(y1), [y2] "=&w"(y2), [w] "+&r"(w),
          [h0] "+&r"(h0), [h1] "+&r"(h1), [h2] "+&r"(h2), [k] "+&r"(k)
        : [bias] "w"(bias), [step] "r"(step), [groups] "i"(Groups)
        : "q0", "q1", "q2", "q3", "cc", "memory");
    vst1q_f32(out, vmulq_f32(y0, scale));
    if constexpr (Groups == 3U) {
        vst1q_f32(out + 4U, vmulq_f32(y1, scale));
        vst1q_f32(out + 8U, vmulq_f32(y2, scale));
    }
}

#undef HELION_LITE_HEAD_TAIL
#undef HELION_LITE_HEAD_ROW

inline void add_head(float* p, float32x4_t a) noexcept {
    vst1q_f32(p, vaddq_f32(vld1q_f32(p), a));
}

inline void store_full_head_half(float* h, float32x4_t a0, float32x4_t a1, float32x4_t a2,
                                 float32x4_t a3, bool accumulate) noexcept {
    if (accumulate) {
        add_head(h + 0U * 8U, a0);
        add_head(h + 1U * 8U, a1);
        add_head(h + 2U * 8U, a2);
        add_head(h + 3U * 8U, a3);
    } else {
        vst1q_f32(h + 0U * 8U, a0);
        vst1q_f32(h + 1U * 8U, a1);
        vst1q_f32(h + 2U * 8U, a2);
        vst1q_f32(h + 3U * 8U, a3);
    }
}

#endif

} // namespace

#if NAM_A2_HELION_NEON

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
        const float32x4_t bias = vdupq_n_f32(head_bias_);
        const float32x4_t scale = vdupq_n_f32(head_scale_);
        std::size_t f = 0;
        for (; f + 12U <= n; f += 12U)
            lite_head_frames<3>(out + f, head_ + f, hs, head_w_, bias, scale);
        for (; f + 4U <= n; f += 4U)
            lite_head_frames<1>(out + f, head_ + f, hs, head_w_, bias, scale);
    } else {
        // Full：每个 tap 的两组权重复用于 4 帧，保持每帧的累加与归约顺序。
        const float* const head = rt::assume_aligned<kA2Align>(head_);
        const float* const weights = rt::assume_aligned<kA2Align>(head_w_);
        const float32x4_t bias = vdupq_n_f32(head_bias_);
        const auto reduce = [](float32x4_t lo, float32x4_t hi) {
            const float32x4_t y = vaddq_f32(lo, hi);
            return vadd_f32(vget_low_f32(y), vget_high_f32(y));
        };
        for (std::size_t f = 0; f + 4U <= n; f += 4U) {
            const float32x4_t zero = vdupq_n_f32(0.0F);
            float32x4_t a0 = zero, a1 = zero, a2 = zero, a3 = zero;
            float32x4_t b0 = zero, b1 = zero, b2 = zero, b3 = zero;
            const float* h = head + f * C;
            for (std::uint32_t k = 0; k < kHeadKernel; ++k, h += C) {
                const float32x4_t w0 = vld1q_f32(weights + k * C);
                const float32x4_t w1 = vld1q_f32(weights + k * C + 4U);
                a0 = HELION_HEAD_FMA(a0, vld1q_f32(h + 0U * C), w0);
                b0 = HELION_HEAD_FMA(b0, vld1q_f32(h + 0U * C + 4U), w1);
                a1 = HELION_HEAD_FMA(a1, vld1q_f32(h + 1U * C), w0);
                b1 = HELION_HEAD_FMA(b1, vld1q_f32(h + 1U * C + 4U), w1);
                a2 = HELION_HEAD_FMA(a2, vld1q_f32(h + 2U * C), w0);
                b2 = HELION_HEAD_FMA(b2, vld1q_f32(h + 2U * C + 4U), w1);
                a3 = HELION_HEAD_FMA(a3, vld1q_f32(h + 3U * C), w0);
                b3 = HELION_HEAD_FMA(b3, vld1q_f32(h + 3U * C + 4U), w1);
            }
            const float32x2_t y01 = vpadd_f32(reduce(a0, b0), reduce(a1, b1));
            const float32x2_t y23 = vpadd_f32(reduce(a2, b2), reduce(a3, b3));
            vst1q_f32(out + f, vaddq_f32(bias, vcombine_f32(y01, y23)));
        }
    }
}

template <std::uint32_t C>
template <std::uint32_t K>
void Model<C>::layer_neon_k(std::uint32_t li, const float* in, std::size_t begin,
                                 std::size_t end, float* head_base,
                                 std::uint32_t head_frame_stride,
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
    if constexpr (kFull) tap[K] = tap[K - 1U];

    const bool has_next = li + 1U < kLayers;
    const Layer* N = has_next ? &layers_[li + 1U] : nullptr;
    const bool write_out = out_dst != nullptr || has_next;
    float* __restrict__ dst =
        out_dst != nullptr ? out_dst : (has_next ? N->ring + N->wp : nullptr);
    const std::uint32_t nrs =
        out_dst != nullptr ? out_stride : (has_next ? N->rs : 0U);
    const bool accumulate = !head_overwrite;

    float* __restrict__ head = head_base;
    if constexpr (kFull) {
        const bool prefetch = L.dilation >= 41U || rs >= 256U;
        const std::size_t rsbytes = rs * sizeof(float);
        for (std::size_t f0 = begin; f0 + 4U <= end; f0 += 4U) {
            auto [a0, a1, a2, a3, b0, b1, b2, b3] =
                full_conv4(tap, K, f0 * sizeof(float), rsbytes, w, cb, in + f0, prefetch);
            float* h = head + f0 * head_frame_stride;
            // Full 的 frame stride 恒为 C=8；h+4 是同一帧的高 4 个通道。
            store_full_head_half(h, a0, a1, a2, a3, accumulate);
            store_full_head_half(h + 4U, b0, b1, b2, b3, accumulate);

            if (write_out) {
                transpose_frames(a0, a1, a2, a3);
                transpose_frames(b0, b1, b2, b3);
                full_resid4(dst + f0, tap[K - 1U] + f0, nrs * sizeof(float), rsbytes, rw, rb,
                            a0, a1, a2, a3, b0, b1, b2, b3);
            }
        }
    } else {
        static_assert(C == kLiteChannels);
        const std::size_t rsbytes = rs * sizeof(float);
        const auto finish = [&](LiteFrames frames, std::size_t f0) __attribute__((always_inline)) {
            auto [a0, a1, a2] = frames;
            const float32x4_t c4 = vld1q_f32(in + f0);
            const float32x4_t mix = vld1q_f32(mx);
            vmla3(a0, a1, a2, c4, vget_low_f32(mix), vget_high_f32(mix));
            a0 = vmaxq_f32(a0, vmulq_n_f32(a0, 0.01F));
            a1 = vmaxq_f32(a1, vmulq_n_f32(a1, 0.01F));
            a2 = vmaxq_f32(a2, vmulq_n_f32(a2, 0.01F));
            // head 累加（planar：[C][frame]，4 帧连续）。
            float* h = head + f0 * head_frame_stride;
            if (accumulate) {
                add_head(h + 0U * head_channel_stride, a0);
                add_head(h + 1U * head_channel_stride, a1);
                add_head(h + 2U * head_channel_stride, a2);
            } else {
                vst1q_f32(h + 0U * head_channel_stride, a0);
                vst1q_f32(h + 1U * head_channel_stride, a1);
                vst1q_f32(h + 2U * head_channel_stride, a2);
            }

            if (write_out)
                lite_resid4(dst + f0, tap[K - 1U] + f0, nrs * sizeof(float), rsbytes, rw, rb,
                            a0, a1, a2);
        };
        std::size_t f0 = begin;
        for (; f0 + 8U <= end; f0 += 8U) {
            const auto tile = lite_conv<true>(tap, K, f0 * sizeof(float), rsbytes, w, cb);
            lite_finish8(tile, in + f0, head + f0 * head_frame_stride,
                         static_cast<std::size_t>(head_channel_stride) * sizeof(float),
                         accumulate, write_out ? dst + f0 : nullptr, tap[K - 1U] + f0,
                         nrs * sizeof(float), rsbytes, mx);
        }
        if (f0 < end)
            finish(lite_conv<false>(tap, K, f0 * sizeof(float), rsbytes, w, cb), f0);
    }
}

template <std::uint32_t C>
void Model<C>::layer_neon(std::uint32_t li, const float* in, std::size_t begin,
                               std::size_t end, float* head_base,
                               std::uint32_t head_frame_stride,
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
#endif

#if defined(__arm__) && NAM_A2_HELION_NEON
std::size_t FullInt16::block_stride() const noexcept {
    return align_up(fp32_.max_frames_, kA2AlignFrames);
}

std::size_t FullInt16::arena_bytes(std::uint32_t max_frames) noexcept {
    max_frames = std::clamp<std::uint32_t>(max_frames, 1U, kMaxFrames);
    std::size_t ring_total = 0;
    for (std::uint32_t layer = 0; layer < kNumLayers; ++layer) {
        const auto lookback = (kKernel[layer] - 1U) * kDilation[layer];
        ring_total += kFullChannels * ring_stride(ring_cols(lookback, max_frames), max_frames);
    }
    const auto block_frames = kFullChannels * align_up(max_frames, kA2AlignFrames);
    return aligned_bytes<std::int16_t>(ring_total) +
           aligned_bytes<std::int16_t>(A2Weights<kFullChannels>::kPackedWeights) +
           aligned_bytes<float>(block_frames) + // 单核 / prefix 的激活 scratch
           aligned_bytes<float>(block_frames);  // tail 独占的激活 scratch
}

bool FullInt16::allocate(std::span<std::byte> arena) noexcept {
    Workspace ws(arena);
    return allocate_workspace(ws);
}

bool FullInt16::allocate_workspace(Workspace& ws) noexcept {
    ready_ = false;
    weights_ = ws.alloc_aligned<std::int16_t>(A2Weights<kFullChannels>::kPackedWeights);
    rings_ = ws.alloc_aligned<std::int16_t>(fp32_.ring_total_);
    block_ = ws.alloc_aligned<float>(kFullChannels * block_stride());
    block_tail_ = ws.alloc_aligned<float>(kFullChannels * block_stride());
    if (weights_ == nullptr || rings_ == nullptr || block_ == nullptr ||
        block_tail_ == nullptr) {
        weights_ = nullptr;
        rings_ = nullptr;
        block_ = nullptr;
        block_tail_ = nullptr;
        return false;
    }
    return true;
}

bool FullInt16::prepare() noexcept {
    constexpr auto channels = kFullChannels;
    constexpr std::int32_t max_input_mag = 32768;
    constexpr auto l1_limit = std::numeric_limits<std::int32_t>::max() / max_input_mag;
    constexpr float calibration_target = 0.65F * 32767.0F;
    if (!fp32_.loaded_ || weights_ == nullptr || rings_ == nullptr || block_ == nullptr ||
        block_tail_ == nullptr)
        return false;
    ready_ = false;

    float peak[kNumLayers]{};
    float out[kMaxFrames];
    float probe[kMaxFrames];

    // 探针从静音状态开始扫。起点相位由 reset_state 对齐；暖机不额外跑静音，
    // 因为探针开头就是 ±1 满幅台阶，比静音更能激励大 dilation 层。
    fp32_.reset_state();
    std::uint32_t seed = 1618U;
    const auto probe_sample = [&seed](std::uint32_t index) {
        if (index < 1600U) return 1.0F;
        if (index < 3200U) return -1.0F;
        seed = seed * 1664525U + 1013904223U;
        return static_cast<float>(static_cast<double>(seed >> 8) / 8388608.0 - 1.0);
    };

    for (std::uint32_t pos = 0; pos < kProbeFrames;) {
        const auto frames = std::min<std::uint32_t>(fp32_.max_frames_, kProbeFrames - pos);
        for (std::uint32_t i = 0; i < frames; ++i) probe[i] = probe_sample(pos + i);
        fp32_.process(probe, out, frames);
        for (std::uint32_t i = 0; i < frames; ++i)
            if (!rt::isfinite(out[i])) return false;
        for (std::uint32_t li = 0; li < kNumLayers; ++li) {
            const auto& layer = fp32_.layers_[li];
            const auto start = (layer.wp + layer.cols - frames) % layer.cols;
            for (std::uint32_t channel = 0; channel < channels; ++channel) {
                const float* row = layer.ring + channel * layer.rs + start;
                for (std::uint32_t i = 0; i < frames; ++i) {
                    const float mag = rt::fabs(row[i]);
                    if (!rt::isfinite(mag)) return false;
                    peak[li] = std::max(peak[li], mag);
                }
            }
        }
        pos += frames;
    }

    for (std::uint32_t li = 0; li < kNumLayers; ++li) {
        const auto& layer = fp32_.layers_[li];
        input_gain_[li] = calibration_target / std::max(peak[li], 1e-8F);
        const auto terms = layer.kernel * channels;
        const auto* source = fp32_.weights_ + layer.w_off;
        auto* dest = weights_ + layer.w_off;
        for (std::uint32_t output = 0; output < channels; ++output) {
            double max_mag = 0.0;
            double sum_mag = 0.0;
            for (std::uint32_t term = 0; term < terms; ++term) {
                const double mag = rt::fabs(source[term * channels + output]);
                if (!rt::isfinite(mag)) return false;
                max_mag = std::max(max_mag, mag);
                sum_mag += mag;
            }
            const double gain = sum_mag > 0.0
                ? std::min(32767.0 / max_mag, (l1_limit - terms * 0.5 - 1.0) / sum_mag)
                : 1.0;
            std::int32_t sum_q = 0;
            for (std::uint32_t term = 0; term < terms; ++term) {
                const auto offset = term * channels + output;
                const auto value = rt::lround(static_cast<double>(source[offset]) * gain);
                dest[offset] = static_cast<std::int16_t>(value);
                const std::int32_t q = static_cast<std::int32_t>(value);
                sum_q += (q < 0) ? -q : q;
            }
            if (sum_q > l1_limit) return false;
            dequant_[li][output] = static_cast<float>(1.0 / (gain * input_gain_[li]));
            if (!rt::isfinite(dequant_[li][output]) || dequant_[li][output] <= 0.0F)
                return false;
        }
    }

    ready_ = true;
    return true;
}

void FullInt16::reset() noexcept {
    if (!ready_) return;
    fp32_.reset_state();
    rt::memset(rings_, 0, fp32_.ring_total_ * sizeof(std::int16_t));
    const auto scratch = static_cast<std::size_t>(kFullChannels) * block_stride() *
                         sizeof(float);
    rt::memset(block_, 0, scratch);
    rt::memset(block_tail_, 0, scratch);
    sat_blocks_.store(0U, std::memory_order_relaxed);
    clip_ratio_bits_.store(0U, std::memory_order_relaxed);
    float zeros[kMaxFrames]{};
    float out[kMaxFrames];
    for (std::uint32_t done = 0; done < kPrewarmSamples;) {
        const auto frames = std::min<std::uint32_t>(fp32_.max_frames_,
                                                    kPrewarmSamples - done);
        process(zeros, out, frames);
        done += frames;
    }
    sat_blocks_.store(0U, std::memory_order_relaxed); // prewarm 是静音，统计从第一个真实 block 开始。
    reset_parallel();
}

void FullInt16::reset_parallel() noexcept {
    prefix_seq_.store(0U, std::memory_order_relaxed);
    tail_seq_.store(0U, std::memory_order_relaxed);
    for (auto& v : prefix_clipped_) v.store(0U, std::memory_order_relaxed);
    for (auto& v : prefix_ratio_bits_) v.store(0U, std::memory_order_relaxed);
}

void FullInt16::layer(std::uint32_t li, const float* in, std::size_t n, float* block_buf,
                           float* head_buf, bool head_overwrite,
                           std::uint32_t* clipped_layers, float* clip_ratio) noexcept {
    constexpr auto channels = kFullChannels;
    using Packed = A2Weights<channels>;
    auto& current = fp32_.layers_[li];
    const auto wp = current.wp;
    const auto rs = current.rs;
    const auto stride = block_stride();
    auto* ring = rings_ + (current.ring - fp32_.ring_base_);
    const auto gain = vdupq_n_f32(input_gain_[li]);
    const auto vector_frames = n & ~std::size_t{3};
    int32_t quantized_peak = 0;
    for (std::uint32_t channel = 0; channel < channels; ++channel) {
        const float* src = block_buf + channel * stride;
        auto* row = ring + channel * rs;
        auto* dest = row + wp;
        int32x4_t peak_acc = vdupq_n_s32(0);
        std::size_t frame = 0;
        for (; frame + 8U <= n; frame += 8U) {
            const auto lo = quantize4(vld1q_f32(src + frame), gain, peak_acc);
            const auto hi = quantize4(vld1q_f32(src + frame + 4U), gain, peak_acc);
            vst1q_s16(dest + frame, vcombine_s16(lo, hi));
        }
        for (; frame < vector_frames; frame += 4U)
            vst1_s16(dest + frame, quantize4(vld1q_f32(src + frame), gain, peak_acc));
        for (; frame < n; ++frame)
            dest[frame] = vget_lane_s16(
                quantize4(vdupq_n_f32(src[frame]), gain, peak_acc), 0);
        const auto folded = vmax_s32(vget_low_s32(peak_acc), vget_high_s32(peak_acc));
        quantized_peak = std::max(quantized_peak,
                                  std::max(vget_lane_s32(folded, 0), vget_lane_s32(folded, 1)));
        if (wp < fp32_.max_frames_)
            rt::memcpy(dest + current.cols, dest,
                        std::min<std::size_t>(n, fp32_.max_frames_ - wp) * sizeof(std::int16_t));
        if (wp + n > current.cols)
            rt::memcpy(row, row + current.cols, (wp + n - current.cols) * sizeof(std::int16_t));
    }
    // 定标留了 1/0.65 余量，只有 |x·gain| 越过 INT16 满量程才算削顶。
    *clip_ratio = std::max(*clip_ratio, static_cast<float>(quantized_peak) / 32767.0F);
    if (quantized_peak > 32767) ++*clipped_layers;

    const auto kernel = current.kernel;
    // tap 表放栈上：prefix 与 tail 并发时不能共享任何成员。
    const std::int16_t* taps[kMaxKernel];
    for (std::uint32_t tap = 0, delay = current.lookback; tap < kernel;
         ++tap, delay -= current.dilation)
        taps[tap] = ring + (wp >= delay ? wp - delay : wp + current.cols - delay);
    const auto* weights = weights_ + current.w_off;
    const auto* cb = fp32_.weights_ + current.w_off + kernel * Packed::kTap;
    const auto* mx = cb + channels;
    const auto* rb = mx + channels;
    const auto* rw = rb + channels;
    const auto* scale = dequant_[li];
    const bool has_out = li + 1U < kNumLayers;
    const bool accumulate = !head_overwrite;
    float* head = head_buf;

    for (std::size_t frame = 0; frame < vector_frames; frame += 4U) {
        auto [a0, a1, a2, a3, b0, b1, b2, b3] =
            full_conv_int16(taps, kernel, frame * sizeof(std::int16_t), rs * sizeof(std::int16_t),
                            weights, cb, scale, in + frame);
        float* h = head + frame * channels;
        store_full_head_half(h, a0, a1, a2, a3, accumulate);
        store_full_head_half(h + 4U, b0, b1, b2, b3, accumulate);
        if (has_out) {
            transpose_frames(a0, a1, a2, a3);
            transpose_frames(b0, b1, b2, b3);
            const auto bytes = stride * sizeof(float);
            full_resid4(block_buf + frame, block_buf + frame, bytes, bytes, rw, rb, a0, a1, a2,
                        a3, b0, b1, b2, b3);
        }
    }
    for (std::size_t frame = vector_frames; frame < n; ++frame) {
        std::int32_t acc[channels]{};
        for (std::uint32_t tap = 0; tap < kernel; ++tap)
            for (std::uint32_t input = 0; input < channels; ++input) {
                const auto x = taps[tap][input * rs + frame];
                for (std::uint32_t output = 0; output < channels; ++output)
                    acc[output] += x * weights[tap * Packed::kTap + input * channels + output];
            }
        float act[channels];
        for (std::uint32_t output = 0; output < channels; ++output) {
            const float y = static_cast<float>(acc[output]) * scale[output] + cb[output] +
                            in[frame] * mx[output];
            act[output] = std::max(y, y * 0.01F);
            float& h = head[frame * channels + output];
            h = head_overwrite ? act[output] : h + act[output];
        }
        if (has_out) {
            for (std::uint32_t output = 0; output < channels; ++output) {
                float resid = rb[output];
                for (std::uint32_t input = 0; input < channels; ++input)
                    resid += act[input] * rw[Packed::residual_index(input, output)];
                block_buf[output * stride + frame] += resid;
            }
        }
    }
    current.wp += static_cast<std::uint32_t>(n);
    if (current.wp >= current.cols) current.wp -= current.cols;
}


void FullInt16::fill_block(const float* in, std::size_t n, float* block_buf) noexcept {
    constexpr auto channels = kFullChannels;
    const auto stride = block_stride();
    const auto vector_frames = n & ~std::size_t{3};
    for (std::uint32_t channel = 0; channel < channels; ++channel) {
        float* dst = block_buf + channel * stride;
        const float weight = fp32_.weights_[channel];
        for (std::size_t frame = 0; frame < vector_frames; frame += 4U)
            vst1q_f32(dst + frame, vmulq_n_f32(vld1q_f32(in + frame), weight));
        for (std::size_t frame = vector_frames; frame < n; ++frame)
            dst[frame] = in[frame] * weight;
    }
}

void FullInt16::process(const float* in, float* out, std::size_t n) noexcept {
    constexpr auto channels = kFullChannels;
    if (out == nullptr) return;
    if (!ready_ || in == nullptr || n == 0) {
        rt::memset(out, 0, n * sizeof(float));
        return;
    }
    if (n > fp32_.max_frames_) n = fp32_.max_frames_;
    const auto vector_frames = n & ~std::size_t{3};
    std::uint32_t clipped_layers = 0;
    float clip_ratio = 0.0F;
    fill_block(in, n, block_);
    float* const head = fp32_.head_ + (kHeadKernel - 1U) * channels;
    for (std::uint32_t li = 0; li < kNumLayers; ++li)
        layer(li, in, n, block_, head, li == 0U, &clipped_layers, &clip_ratio);
    fp32_.head_neon(out, vector_frames);
    if (vector_frames < n) fp32_.head_scalar(out, vector_frames, n);
    rt::memmove(fp32_.head_, fp32_.head_ + n * channels,
                 (kHeadKernel - 1U) * channels * sizeof(float));
    clip_ratio_bits_.store(std::bit_cast<std::uint32_t>(clip_ratio), std::memory_order_relaxed);
    if (clipped_layers != 0U) sat_blocks_.fetch_add(1U, std::memory_order_relaxed);
}

void FullInt16::process_prefix(const float* in, std::size_t n, float* boundary_out,
                                    float* head_partial_out, std::uint32_t split) noexcept {
    if (!ready_ || in == nullptr || boundary_out == nullptr || head_partial_out == nullptr)
        return;
    if (n == 0U) return;
    if (n > fp32_.max_frames_) n = fp32_.max_frames_;
    if (split == 0U) split = 1U;
    if (split >= kNumLayers) split = kNumLayers - 1U;

    std::uint32_t clipped_layers = 0;
    float clip_ratio = 0.0F;
    fill_block(in, n, block_);
    // 层 0 覆盖写 head_partial，后续层累加；与单核的 head 累加顺序一致。
    for (std::uint32_t li = 0; li < split; ++li)
        layer(li, in, n, block_, head_partial_out, li == 0U, &clipped_layers, &clip_ratio);

    // 最后一层 residual 已在 block_ 内原地覆盖：按 [C][n] 平面交给 tail。
    constexpr auto channels = kFullChannels;
    const auto stride = block_stride();
    for (std::uint32_t channel = 0; channel < channels; ++channel)
        rt::memcpy(boundary_out + static_cast<std::size_t>(channel) * n,
                    block_ + static_cast<std::size_t>(channel) * stride, n * sizeof(float));

    // 发布到 2 槽轮转；tail 用同相位的计数读取，合并后每 block 只记一次削顶。
    const std::uint32_t slot = prefix_seq_.load(std::memory_order_relaxed) & 1U;
    prefix_clipped_[slot].store(clipped_layers, std::memory_order_relaxed);
    prefix_ratio_bits_[slot].store(std::bit_cast<std::uint32_t>(clip_ratio),
                                   std::memory_order_relaxed);
    prefix_seq_.fetch_add(1U, std::memory_order_relaxed);
}

void FullInt16::process_tail(const float* dry, std::size_t n, const float* boundary_in,
                                  const float* head_partial_in, float* out,
                                  std::uint32_t split) noexcept {
    constexpr auto channels = kFullChannels;
    if (!ready_) {
        if (out != nullptr) rt::memset(out, 0, n * sizeof(float));
        return;
    }
    if (out == nullptr) return;
    if (dry == nullptr || boundary_in == nullptr || head_partial_in == nullptr || n == 0U) {
        rt::memset(out, 0, n * sizeof(float));
        return;
    }
    if (n > fp32_.max_frames_) n = fp32_.max_frames_;
    if (split == 0U) split = 1U;
    if (split >= kNumLayers) split = kNumLayers - 1U;

    // prefix 的最后一层输出装进 tail 独占的激活 scratch（层 split 的量化输入）。
    const auto stride = block_stride();
    for (std::uint32_t channel = 0; channel < channels; ++channel)
        rt::memcpy(block_tail_ + static_cast<std::size_t>(channel) * stride,
                    boundary_in + static_cast<std::size_t>(channel) * n, n * sizeof(float));

    float* const head = fp32_.head_ + (kHeadKernel - 1U) * channels;
    rt::memcpy(head, head_partial_in, n * channels * sizeof(float));

    std::uint32_t clipped_layers = 0;
    float clip_ratio = 0.0F;
    for (std::uint32_t li = split; li < kNumLayers; ++li)
        layer(li, dry, n, block_tail_, head, false, &clipped_layers, &clip_ratio);

    const auto vector_frames = n & ~std::size_t{3};
    fp32_.head_neon(out, vector_frames);
    if (vector_frames < n) fp32_.head_scalar(out, vector_frames, n);
    rt::memmove(fp32_.head_, fp32_.head_ + n * channels,
                 (kHeadKernel - 1U) * channels * sizeof(float));

    // tail 是该 block 的收尾线程：合并 prefix 半边后统一记账。
    const std::uint32_t slot = tail_seq_.load(std::memory_order_relaxed) & 1U;
    const std::uint32_t prefix_clipped = prefix_clipped_[slot].load(std::memory_order_relaxed);
    const float prefix_ratio =
        std::bit_cast<float>(prefix_ratio_bits_[slot].load(std::memory_order_relaxed));
    tail_seq_.fetch_add(1U, std::memory_order_relaxed);
    clip_ratio_bits_.store(std::bit_cast<std::uint32_t>(std::max(clip_ratio, prefix_ratio)),
                           std::memory_order_relaxed);
    if (clipped_layers != 0U || prefix_clipped != 0U)
        sat_blocks_.fetch_add(1U, std::memory_order_relaxed);
}
#endif // FullInt16 (ARMv7 NEON)

// 显式实例化：nam_a2.cpp 只看到声明，NEON 内核的实体在这里。
#if NAM_A2_HELION_NEON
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
#endif

} // namespace nam_a2::helion

#endif // defined(__arm__) && NAM_A2_HELION_NEON
