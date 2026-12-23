// SPDX-License-Identifier: MPL-2.0
//
// nam-a2-engine / extensions/helion-a7 —— 隔离命名的 C API 包装
//
// 把 nam_a2::helion::Model<8/3> 包装成扩展自有前缀的 C API
// （nam_a2_helion_full_* / nam_a2_helion_lite_*，自有头文件/不透明布局/版本 1）。
// 它不声称与官方 nam_a2full_*/nam_a2lite_* 具有相同调用约定或 ABI 兼容性；
// 调用方持有 weights/inst/state、零堆分配。上游 test/accuracy 仅通过
// test/compat/ 的测试专用名称映射 shim 调用本 API 进行对拍。
#include "nam_a2_helion_full.h"
#include "nam_a2_helion_lite.h"

#include <cstddef>
#include <new>
#include <span>

#include "nam_a2_helion.hpp"
#include "nam_a2_helion_detail.hpp"

namespace nam_a2::helion {

namespace {

// 与 Model::arena_bytes 同一公式的 constexpr 复核，用来在对拍 C 头宏。
constexpr std::size_t model_state_bytes(std::uint32_t channels, std::uint32_t max_frames) {
    if (max_frames == 0U) max_frames = 1U;
    if (max_frames > kMaxFrames) max_frames = kMaxFrames;
    std::size_t ring_total = 0;
    for (std::uint32_t l = 0; l < kNumLayers; ++l) {
        const std::uint32_t lookback = (kKernel[l] - 1U) * kDilation[l];
        const std::uint32_t cols = detail::ring_cols(lookback, max_frames);
        const std::uint32_t rs = detail::ring_stride(cols, max_frames);
        ring_total += static_cast<std::size_t>(channels) * rs;
    }
    const std::size_t packed = channels == kFullChannels
        ? detail::A2Weights<kFullChannels>::kPackedWeights
        : detail::A2Weights<kLiteChannels>::kPackedWeights;
    return detail::aligned_bytes<float>(packed) +
           detail::aligned_bytes<float>(ring_total) +
           detail::aligned_bytes<float>(
               static_cast<std::size_t>(channels) * (kHeadKernel - 1U + max_frames));
}

static_assert(sizeof(nam_a2_helion_full_state_t::opaque) ==
                  model_state_bytes(kFullChannels, NAM_A2_HELION_FULL_MAX_BUFFER_SIZE),
              "nam_a2_helion_full_state_t size must match Model<8>::arena_bytes");
static_assert(sizeof(nam_a2_helion_lite_state_t::opaque) ==
                  model_state_bytes(kLiteChannels, NAM_A2_HELION_LITE_MAX_BUFFER_SIZE),
              "nam_a2_helion_lite_state_t size must match Model<3>::arena_bytes");

struct FullCInstance {
    Full model;
    const nam_a2_helion_full_weights_t* weights{nullptr};
};

struct LiteCInstance {
    Lite model;
    const nam_a2_helion_lite_weights_t* weights{nullptr};
};

static_assert(sizeof(FullCInstance) <= NAM_A2_HELION_FULL_INST_BYTES,
              "nam_a2_helion_full_t opaque storage too small");
static_assert(sizeof(LiteCInstance) <= NAM_A2_HELION_LITE_INST_BYTES,
              "nam_a2_helion_lite_t opaque storage too small");

inline FullCInstance* full_instance(nam_a2_helion_full_t* inst) noexcept {
    return reinterpret_cast<FullCInstance*>(inst->opaque);
}

inline LiteCInstance* lite_instance(nam_a2_helion_lite_t* inst) noexcept {
    return reinterpret_cast<LiteCInstance*>(inst->opaque);
}

} // namespace

} // namespace nam_a2::helion

extern "C" {

void nam_a2_helion_full_init(nam_a2_helion_full_t* inst, const nam_a2_helion_full_weights_t* weights,
                     nam_a2_helion_full_state_t* state) {
    if (inst == nullptr || weights == nullptr || state == nullptr) return;
    auto* fi = new (inst->opaque) nam_a2::helion::FullCInstance{};
    fi->weights = weights;
    const std::span<std::byte> arena(reinterpret_cast<std::byte*>(state->opaque),
                                     sizeof(state->opaque));
    if (!fi->model.init(arena, NAM_A2_HELION_FULL_MAX_BUFFER_SIZE)) return;
    (void)fi->model.load_weights(weights->raw, NAM_A2_HELION_FULL_RAW_WEIGHTS, false);
}

void nam_a2_helion_full_set_weights(nam_a2_helion_full_t* inst, const nam_a2_helion_full_weights_t* weights) {
    if (inst == nullptr || weights == nullptr) return;
    auto* fi = nam_a2::helion::full_instance(inst);
    fi->weights = weights;
    (void)fi->model.load_weights(weights->raw, NAM_A2_HELION_FULL_RAW_WEIGHTS, false);
}

void nam_a2_helion_full_reset(nam_a2_helion_full_t* inst) {
    if (inst == nullptr) return;
    nam_a2::helion::full_instance(inst)->model.clear_state();
}

void nam_a2_helion_full_prewarm(nam_a2_helion_full_t* inst) {
    if (inst == nullptr) return;
    auto* fi = nam_a2::helion::full_instance(inst);
    if (fi->model.loaded()) fi->model.prewarm();
}

void nam_a2_helion_full_process(nam_a2_helion_full_t* inst, const float* const* input,
                        float* const* output, int num_frames) {
    if (inst == nullptr || output == nullptr || output[0] == nullptr || num_frames < 0) return;
    const float* in = input != nullptr ? input[0] : nullptr;
    nam_a2::helion::full_instance(inst)->model.process(
        in, output[0], static_cast<std::size_t>(num_frames));
}

int nam_a2_helion_full_load_weights(nam_a2_helion_full_weights_t* dst, const float* weights, int num_weights) {
    if (dst == nullptr || weights == nullptr ||
        num_weights != static_cast<int>(NAM_A2_HELION_FULL_RAW_WEIGHTS))
        return -1;
    __builtin_memcpy(dst->raw, weights,
                     NAM_A2_HELION_FULL_RAW_WEIGHTS * sizeof(float));
    return 0;
}

void nam_a2_helion_lite_init(nam_a2_helion_lite_t* inst, const nam_a2_helion_lite_weights_t* weights,
                     nam_a2_helion_lite_state_t* state) {
    if (inst == nullptr || weights == nullptr || state == nullptr) return;
    auto* li = new (inst->opaque) nam_a2::helion::LiteCInstance{};
    li->weights = weights;
    const std::span<std::byte> arena(reinterpret_cast<std::byte*>(state->opaque),
                                     sizeof(state->opaque));
    if (!li->model.init(arena, NAM_A2_HELION_LITE_MAX_BUFFER_SIZE)) return;
    (void)li->model.load_weights(weights->raw, NAM_A2_HELION_LITE_RAW_WEIGHTS, false);
}

void nam_a2_helion_lite_set_weights(nam_a2_helion_lite_t* inst, const nam_a2_helion_lite_weights_t* weights) {
    if (inst == nullptr || weights == nullptr) return;
    auto* li = nam_a2::helion::lite_instance(inst);
    li->weights = weights;
    (void)li->model.load_weights(weights->raw, NAM_A2_HELION_LITE_RAW_WEIGHTS, false);
}

void nam_a2_helion_lite_reset(nam_a2_helion_lite_t* inst) {
    if (inst == nullptr) return;
    nam_a2::helion::lite_instance(inst)->model.clear_state();
}

void nam_a2_helion_lite_prewarm(nam_a2_helion_lite_t* inst) {
    if (inst == nullptr) return;
    auto* li = nam_a2::helion::lite_instance(inst);
    if (li->model.loaded()) li->model.prewarm();
}

void nam_a2_helion_lite_process(nam_a2_helion_lite_t* inst, const float* const* input,
                        float* const* output, int num_frames) {
    if (inst == nullptr || output == nullptr || output[0] == nullptr || num_frames < 0) return;
    const float* in = input != nullptr ? input[0] : nullptr;
    nam_a2::helion::lite_instance(inst)->model.process(
        in, output[0], static_cast<std::size_t>(num_frames));
}

int nam_a2_helion_lite_load_weights(nam_a2_helion_lite_weights_t* dst, const float* weights, int num_weights) {
    if (dst == nullptr || weights == nullptr ||
        num_weights != static_cast<int>(NAM_A2_HELION_LITE_RAW_WEIGHTS))
        return -1;
    __builtin_memcpy(dst->raw, weights,
                     NAM_A2_HELION_LITE_RAW_WEIGHTS * sizeof(float));
    return 0;
}

} // extern "C"
