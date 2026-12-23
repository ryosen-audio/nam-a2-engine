// SPDX-License-Identifier: MPL-2.0
//
// nam-a2-engine / extensions/helion-a7 —— Helion NAM A2 优化后端（C++20）
//
// 来源：Helion（https://github.com/ryosen-audio/helion，MPL-2.0，
// Copyright (c) 2026 PP Kun (PPKunOfficial)）的 libhelion/src/nam_a2* 与
// include/helion/nam_a2.hpp、nam_parallel.hpp。为便于上游合并，这里放在
// extensions/helion-a7 独立命名空间 nam_a2::helion 下，不修改官方
// engines/simd、cortex-a76、cortex-m7 的源码/API/测试。
//
// 迁入的优化：
//   - A2-Full (C=8) / A2-Lite (C=3) 的 f32 标量参考路径与环形历史布局；
//   - ARMv7 Cortex-A7 手写 NEON/A32 汇编内核（Full 4 帧 x 8 输出双缓冲、
//     Lite 8 帧权重复用、按 dilation 预取）；
//   - A2-Full INT16 混合精度后端（逐层输入定标 + vmlal.s16 + 削顶统计）；
//   - prefix/tail 层流水线（双缓冲，+1 block 语义，可关闭）；
//   - AArch64 NEON intrinsics 路径（非 ARMv7 主机/板卡可用）。
//
// 与上游官方 C API 的区别：
//   * 隔离 C API 在 nam_a2_helion_full.h / nam_a2_helion_lite.h（名称为
//     nam_a2_helion_*，不冒充官方 ABI；状态/权重仍由调用方持有，零堆分配）；
//   * 本头是明确的 C++ 扩展 API，提供 INT16、层流水线与跨核服务。
//   两种接口都不会改动上游原有引擎。
//
// 所有内存由调用方提供；热路径 process 不分配、不加锁、不做系统调用。
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

#include "nam_a2_helion_parallel.hpp"

namespace nam_a2::helion {

inline constexpr std::uint32_t kNumLayers = 23U;
inline constexpr std::uint32_t kMaxKernel = 15U;
inline constexpr std::uint32_t kHeadKernel = 16U;
inline constexpr std::uint32_t kPrewarmSamples = 6347U;
inline constexpr std::uint32_t kFullChannels = 8U;
inline constexpr std::uint32_t kLiteChannels = 3U;
inline constexpr std::uint32_t kProbeFrames = 6400U;
inline constexpr std::uint32_t kMaxFrames = 256U;

// 两种模型共享的固定拓扑：21 层 k6 + 2 层 k15（第 14/15 层）。
inline constexpr std::uint32_t kKernel[kNumLayers] = {6, 6, 6,  6,  6, 6, 6, 6, 6, 6, 6, 6,
                                                      6, 6, 15, 15, 6, 6, 6, 6, 6, 6, 6};
inline constexpr std::uint32_t kDilation[kNumLayers] = {
    1, 3, 7, 17, 41, 101, 239, 1, 3, 7, 17, 41, 101, 239, 1, 13, 1, 3, 7, 17, 41, 101, 239};

[[nodiscard]] constexpr std::uint32_t weight_count(std::uint32_t channels) noexcept {
    std::uint32_t n = channels; // rechannel
    for (std::uint32_t k : kKernel)
        n += k * channels * channels + channels * channels + 3U * channels;
    n += kHeadKernel * channels + 2U;
    return n;
}

[[nodiscard]] constexpr std::uint32_t receptive_field() noexcept {
    std::uint32_t n = 1U;
    for (std::uint32_t i = 0; i < kNumLayers; ++i)
        n += (kKernel[i] - 1U) * kDilation[i];
    return n + kHeadKernel - 1U;
}

static_assert(weight_count(kFullChannels) == 12146U);
static_assert(weight_count(kLiteChannels) == 1871U);
static_assert(receptive_field() == kPrewarmSamples);

#if defined(__ARM_NEON) && !defined(NAM_A2_HELION_SCALAR)
#define NAM_A2_HELION_NEON 1
#else
#define NAM_A2_HELION_NEON 0
#endif

namespace detail {
class Workspace;
#if defined(NAM_A2_HELION_TESTING) && NAM_A2_HELION_TESTING
using EngineProcessTestHook = void (*)();
// 测试专用：在 Engine::process 入口调用，用于确定性验证 stop 与在途 process 重叠。
void set_engine_process_test_hook(EngineProcessTestHook hook) noexcept;
#endif
} // namespace detail

// 精度档位。两种档位共享同一份模型权重与环形几何，随时可在控制线程切换：
//   f32   —— 默认；逐样本与 Tone3000 golden 对等。
//   int16 —— 23 个卷积层用 INT16 权重 + INT16 层间激活（vmlal.s16 累加），
//            bias / mixin / LeakyReLU / residual / head 保持 FP32。
//            需要 ARMv7 NEON，且只对 A2-Full 提供（Lite 的 C=3 卷积本来就不贵）。
enum class Precision : std::uint8_t { f32 = 0, int16 = 1 };

// 单通道数特化：C = 8 (Full) 或 3 (Lite)。
template <std::uint32_t Channels> class Model {
  public:
    static constexpr std::uint32_t kChannels = Channels;
    static constexpr std::uint32_t kLayers = kNumLayers;
    static constexpr std::uint32_t kHeadKernel = nam_a2::helion::kHeadKernel;
    static constexpr std::uint32_t kWeightCount = weight_count(Channels);
    static constexpr std::uint32_t kPrewarmSamples = nam_a2::helion::kPrewarmSamples;

    static_assert(Channels == kFullChannels || Channels == kLiteChannels);
    // head 布局：Full 用 [frame][C] 交错，Lite 用 [C][frame] 供 4 帧并行。
    static constexpr bool kPlanarHead = Channels != kFullChannels;

    [[nodiscard]] static std::size_t arena_bytes(std::uint32_t max_frames) noexcept;

    // 从调用方内存初始化几何与状态区；max_frames 夹在 1..kMaxFrames。
    bool init(std::span<std::byte> arena, std::uint32_t max_frames) noexcept;

    // 解析并加载对应通道数的 A2 .namb。校验失败时旧模型保持不变。
    // 非实时：会做 CRC 与 6,347 样本 prewarm，只能在控制线程调用。
    [[nodiscard]] bool load_namb(const void* data, std::size_t size) noexcept;

    // 按 .namb 扁平权重（C++ set_weights_ 顺序）加载。校验失败时旧模型不变。
    // do_prewarm=false 时只重置状态并标记已加载（C API 的 init/set_weights 语义）。
    [[nodiscard]] bool load_weights(const float* weights, std::size_t count,
                                    bool do_prewarm = true) noexcept;

    // 清空环形历史与 head；已加载时重新 prewarm。
    void reset() noexcept;

    // 只清空环形历史与 head（不 prewarm），对应上游 reset 语义。
    void clear_state() noexcept;

    // 用静音跑满感受野，消除起始瞬态。非实时。
    void prewarm() noexcept;

    // 单声道推理；n <= max_frames（初始化时确定）。未加载时输出静音。
    void process(const float* in, float* out, std::size_t n) noexcept;

    // ---- 层流水线（仅 A2-Full；见 extensions/helion-a7/README.md）----
    // split = prefix 的层数（1..kLayers-1）。prefix 在音频线程跑 0..split-1，
    // 把最后一层输出写入 boundary[C][n]、把 head 累加写入 head_partial[n][C]；
    // tail 在工作线程跑 split..kLayers-1 并做 head，写 out。
    // 两个函数只在同一个模型上、不同层范围并发调用；taps 缓冲分线程。
    void process_prefix(const float* in, std::size_t n, float* boundary,
                        float* head_partial, std::uint32_t split) noexcept;
    void process_tail(const float* in, std::size_t n, const float* boundary,
                      const float* head_partial, float* out, std::uint32_t split) noexcept;
    // 单线程跑完整 split 路径（prewarm / 无工作线程时的回退），结果与 process() 逐位一致。
    void process_split(const float* in, float* out, std::size_t n, float* boundary,
                       float* head_partial, std::uint32_t split) noexcept;

    [[nodiscard]] bool loaded() const noexcept { return loaded_; }
    [[nodiscard]] std::uint32_t max_frames() const noexcept { return max_frames_; }
    [[nodiscard]] std::uint32_t sample_rate() const noexcept { return sample_rate_; }

  private:
    friend class FullInt16;
    friend class Engine;
    friend struct C_api_access;

    struct Layer {
        std::uint32_t kernel{0};
        std::uint32_t dilation{0};
        std::uint32_t lookback{0};
        std::uint32_t cols{0};  // 环形长度 >= lookback + max_frames
        std::uint32_t rs{0};    // 行跨距 >= cols + max_frames（含镜像与对齐）
        std::uint32_t wp{0};    // 本 block 的写起点
        std::uint32_t w_off{0}; // 在 weights_ 中的层起始偏移
        float* ring{nullptr};
    };

    [[nodiscard]] std::uint32_t head_stride() const noexcept {
        return nam_a2::helion::kHeadKernel - 1U + max_frames_;
    }

    bool init_workspace(detail::Workspace& ws, std::uint32_t max_frames) noexcept;
    void clear_storage() noexcept;
    void reset_state() noexcept;
    void sync_ring_mirror(const Layer& dst, std::size_t n) noexcept;
    void process_impl(const float* in, float* out, std::size_t n) noexcept;
    void layer_scalar(std::uint32_t li, const float* in, std::size_t begin, std::size_t end,
                      float* head_base, std::uint32_t head_frame_stride,
                      std::uint32_t head_channel_stride, bool head_overwrite, float* out_dst,
                      std::uint32_t out_stride) noexcept;
    void head_scalar(float* out, std::size_t begin, std::size_t n) noexcept;
#if NAM_A2_HELION_NEON
    // 4 帧一批的输入重分布；返回已处理的帧数（4 的倍数），余数由标量尾处理。
    std::size_t rechannel_neon(std::uint32_t li, const float* in, std::size_t n) noexcept;
    template <std::uint32_t K>
    void layer_neon_k(std::uint32_t li, const float* in, std::size_t begin, std::size_t end,
                      float* head_base, std::uint32_t head_frame_stride,
                      std::uint32_t head_channel_stride, bool head_overwrite, float* out_dst,
                      std::uint32_t out_stride, const float** tapbuf) noexcept;
    void layer_neon(std::uint32_t li, const float* in, std::size_t begin, std::size_t end,
                    float* head_base, std::uint32_t head_frame_stride,
                    std::uint32_t head_channel_stride, bool head_overwrite, float* out_dst,
                    std::uint32_t out_stride, const float** tapbuf) noexcept;
    void head_neon(float* out, std::size_t n) noexcept;
#endif

    Layer layers_[kLayers]{};
    // k15 + 一个预取哨兵，逐层复用；不在热函数栈上取数组地址。
    // prefix/音频线程用 taps_，tail/工作线程用 taps_tail_（两者并发，不可共享）。
    const float* taps_[kMaxKernel + 1U]{};
    const float* taps_tail_[kMaxKernel + 1U]{};
    float* weights_{nullptr};
    float* head_{nullptr};
    float* ring_base_{nullptr};
    std::size_t ring_total_{0}; // 以 float 计

    float* head_w_{nullptr};
    float head_bias_{0.0F};
    float head_scale_{1.0F};

    std::uint32_t max_frames_{0};
    std::uint32_t sample_rate_{48000};
    bool loaded_{false};
};

using Full = Model<kFullChannels>;
using Lite = Model<kLiteChannels>;

// A2-Full 的 INT16 档位后端：复用 fp32 模型的层几何与权重，另建 INT16 环形历史。
// 定标（内置探针 → 逐层输入增益）与运行都在这里；FP32 模型仍是唯一权重来源。
// 非 NEON 构建上可编译、可 link，但 prepare() 恒失败，调用方应回落到 f32。
//
// 与 Full 的层流水线对齐：process_prefix 跑层 0..split-1（音频线程），
// process_tail 跑 split..22 并做 head（工作线程）。两半各自独占一份 float
// 激活 scratch（block_ / block_tail_），boundary 以 [C][n] 浮点平面传递，
// tail 将其量化进 layer split 的 INT16 环。削顶统计按 block 由 tail 合并
// prefix 的 2 槽结果后记一次，保证 prefix/tail 并发时也精确且无数据竞争。
class FullInt16 {
  public:
    explicit FullInt16(Full& fp32) noexcept : fp32_(fp32) {}

    [[nodiscard]] static constexpr bool available() noexcept {
#if defined(__arm__) && NAM_A2_HELION_NEON
        return true;
#else
        return false;
#endif
    }
    [[nodiscard]] static std::size_t arena_bytes(std::uint32_t max_frames) noexcept;

    // 从调用方内存划出状态区（init 时调用一次，不动音频数据）。
    [[nodiscard]] bool allocate(std::span<std::byte> arena) noexcept;

    // 用内置满幅探针扫描 FP32 层峰值并量化权重（控制线程，约 0.21 s）。
    // 完成后模型权重即被固化成 INT16；换 .namb 后需重新 prepare()。
    [[nodiscard]] bool prepare() noexcept;

    // 重新对齐共享层写指针、清空 INT16 历史并 prewarm（约 0.08 s）。
    // 进入 int16 档、reset()、以及每次 prepare() 之后都要调用。
    void reset() noexcept;

    // 清空已准备状态与全部 workspace 指针（对象回到未分配状态）；之后必须
    // 重新 allocate() 才能 prepare()/process()。Engine 内部换权重只需
    // invalidate_prepared()（保留其 arena 指针）。
    void invalidate() noexcept {
        ready_ = false;
        weights_ = nullptr;
        rings_ = nullptr;
        block_ = nullptr;
        block_tail_ = nullptr;
    }
    [[nodiscard]] bool ready() const noexcept { return ready_; }

    void process(const float* in, float* out, std::size_t n) noexcept;

    // ---- 层流水线（与 Model::process_prefix/process_tail 对应）----
    // 同一模型上并发调用：prefix 在音频线程跑层 0..split-1，把最后一层输出
    // 写入 boundary_out（[C][n] 平面）并把 head 累加写入 head_partial_out
    // （[frame][C] 交错）；tail 在工作线程跑 split..22 并做 head，写 out。
    // 每个 prefix 必须恰好配对一次同 block 的 tail，且 slot 复用前 tail 已返回
    // （Engine 的双缓冲等待已保证这一点）。
    void process_prefix(const float* in, std::size_t n, float* boundary_out,
                        float* head_partial_out, std::uint32_t split) noexcept;
    void process_tail(const float* dry, std::size_t n, const float* boundary_in,
                      const float* head_partial_in, float* out, std::uint32_t split) noexcept;
    // 控制线程：drain 之后清空 prefix/tail 配对计数（恢复逐 block 统计的相位）。
    void reset_parallel() noexcept;

    // 量化削顶统计：自 reset_saturation() 以来，有层输入超过 INT16 满量程的 block 数。
    // 定标留了 1/0.65 ≈ 3.7 dB 余量，所以只有输入被推到 1.54 倍满幅时才会触发。
    [[nodiscard]] std::uint64_t saturation_blocks() const noexcept {
        return sat_blocks_.load(std::memory_order_relaxed);
    }
    void reset_saturation() noexcept {
        sat_blocks_.store(0U, std::memory_order_relaxed);
        clip_ratio_bits_.store(0U, std::memory_order_relaxed);
    }
    // 最近一个 block 里最大的量化前幅值，以 INT16 满量程为单位（>1 即削顶）。
    [[nodiscard]] float peak_ratio() const noexcept {
        return std::bit_cast<float>(clip_ratio_bits_.load(std::memory_order_relaxed));
    }

  private:
    friend class Engine;

    // 仅作废旧量化表，不清 workspace 指针（由 allocate 分配、Engine 持有）。
    void invalidate_prepared() noexcept { ready_ = false; }

    [[nodiscard]] std::size_t block_stride() const noexcept;
    bool allocate_workspace(detail::Workspace& ws) noexcept;
    // 1 -> C 的输入重分布，写入 float 激活 scratch（[C][block_stride]）。
    void fill_block(const float* in, std::size_t n, float* block_buf) noexcept;
    // 单层：量化 block_buf 进本层 INT16 环 → 卷积 + mixin + LeakyReLU →
    // head 累加到 head_buf → residual 覆盖写回 block_buf。单核 process 与
    // prefix/tail 共用这一份内核，FP 加法顺序因此逐位一致。
    void layer(std::uint32_t li, const float* in, std::size_t n, float* block_buf, float* head_buf,
               bool head_overwrite, std::uint32_t* clipped_layers, float* clip_ratio) noexcept;

    Full& fp32_;
    bool ready_{false};
    std::int16_t* weights_{nullptr};
    std::int16_t* rings_{nullptr};
    // 单核 process 用 block_；tail 用 block_tail_，两者可在不同线程并发。
    float* block_{nullptr};
    float* block_tail_{nullptr};
    float input_gain_[nam_a2::helion::kNumLayers]{};
    alignas(32) float dequant_[nam_a2::helion::kNumLayers][nam_a2::helion::kFullChannels]{};
    // prefix / tail 并发记账：sat_blocks_ 只由 tail（或单核 process）每 block
    // 加一次；prefix 把自己的削顶结果发布到 2 槽轮转的槽位，tail 读取同 block
    // 的槽位后合并。槽位复用由 Engine 的双缓冲等待保证。
    std::atomic<std::uint64_t> sat_blocks_{0};
    std::atomic<std::uint32_t> clip_ratio_bits_{0}; // float 位模式
    std::atomic<std::uint32_t> prefix_seq_{0};
    std::atomic<std::uint32_t> tail_seq_{0};
    std::atomic<std::uint32_t> prefix_clipped_[2]{};
    std::atomic<std::uint32_t> prefix_ratio_bits_[2]{};
};

// 门面：按 .namb 的 channels 字段自动选择 Full / Lite 内核，并管理
// INT16 档位与可选的 +1 block 层流水线。参数与 Helion 的 NamA2 一致。
class Engine {
  public:
    static constexpr std::uint32_t kLayers = kNumLayers;
    static constexpr std::uint32_t kHeadKernel = nam_a2::helion::kHeadKernel;
    static constexpr std::uint32_t kPrewarmSamples = nam_a2::helion::kPrewarmSamples;

    [[nodiscard]] static std::size_t arena_bytes(std::uint32_t max_frames) noexcept;

    bool init(std::span<std::byte> arena, std::uint32_t max_frames) noexcept;

    // 自动识别 A2-Full / A2-Lite；其他模型返回 false 且保持旧模型不变。
    [[nodiscard]] bool load_namb(const void* data, std::size_t size) noexcept;

    void reset() noexcept;
    void prewarm() noexcept;
    void process(const float* in, float* out, std::size_t n) noexcept;

    [[nodiscard]] bool loaded() const noexcept { return kind_ != NambA2Kind::none; }
    [[nodiscard]] std::uint32_t channels() const noexcept;
    [[nodiscard]] std::uint32_t layer_count() const noexcept { return loaded() ? kLayers : 0U; }
    [[nodiscard]] std::uint32_t weight_count() const noexcept;
    [[nodiscard]] std::uint32_t sample_rate() const noexcept;
    [[nodiscard]] const char* arch_name() const noexcept;

    // 精度档位（控制线程）。未 init 或未加载模型返回 false；precision 与当前
    // 档位相同（已加载）时直接返回 true（幂等：不 drain、不 reset_pipeline、
    // 不重跑 prewarm，不打断在途 tail/fallback）。实际切到 int16 会先 drain
    // 已接受 tail，再用内置探针定标（约 0.21 s）并重新 prewarm；失败（非 NEON、
    // Lite 模型）时保持当前档位并返回 false。切回 f32 会重跑 FP32 prewarm
    // （约 0.13 s），因为两条路径的历史互不复用。
    [[nodiscard]] bool set_precision(Precision precision) noexcept;
    [[nodiscard]] Precision precision() const noexcept { return precision_; }
    [[nodiscard]] bool int16_supported() const noexcept { return FullInt16::available(); }

    // 当前档位的削顶统计（见 FullInt16）。f32 档恒为 0。
    [[nodiscard]] std::uint64_t saturation_blocks() const noexcept;
    void reset_saturation() noexcept;

    // ---- 层流水线（A2-Full 的 f32 / int16 档；控制线程调用）----
    // service 由调用方创建并持有；enabled=false 时立即排空在途 tail 并回到单核。
    // A2-Full 的 f32 与 int16 混合精度都会走流水线；Lite 自动回落单核。
    // 并发契约：除 ParallelService::stop() 外，所有 Engine 控制方法
    // (set_nam_parallel/reset/prewarm/load_namb/set_precision/init/drain) 都
    // 要求外部已停止调用 process；process 可与 ParallelService::stop() 并发。
    void set_nam_parallel(ParallelService* service, bool enabled,
                          std::uint32_t split_layer) noexcept;
    // 返回当前是否实际处于并行双缓冲路径；service 未运行、Lite、非 Full 或
    // 已进入单核 pending fallback 时返回 false（fallback 由 reset/set_nam_parallel
    // 等 reset_pipeline() 调用清除）。
    [[nodiscard]] bool parallel_active() const noexcept;
    // 音频线程曾经等待过 tail 完成的 block 数（用于验收；正常应接近 0）。
    [[nodiscard]] std::uint32_t parallel_wait_blocks() const noexcept {
        return wait_blocks_.load(std::memory_order_relaxed);
    }
    // 控制线程：等待本模型所有已提交的 tail 完成（换模型/切档/复位前调用）。
    void nam_parallel_drain() noexcept;

  private:
    enum class NambA2Kind : std::uint8_t { none = 0, lite = 3, full = 8 };

    Full full_{};
    Lite lite_{};
    FullInt16 full_int16_{full_};
    NambA2Kind kind_{NambA2Kind::none};
    Precision precision_{Precision::f32};
    bool inited_{false};

    // 层流水线状态（双缓冲：prefix 写 block N，tail 读 block N-1）。
    void process_parallel(const float* in, float* out, std::size_t n) noexcept;
    void process_single_core(const float* in, float* out, std::size_t n) noexcept;
    // 非 max_frames block（或服务已停止但仍有未取走的 tail 输出）安全路径：
    // 先完整 drain 在途 tail，把上一块输出放入 pending_out_ 环形队列，之后
    // 单核推进当前输入并保持 +1 block（max_frames 样本）延迟，不与 worker
    // 并发访问 layers_/head_，也不丢上一块输出。
    void process_pipeline_fallback(const float* in, float* out, std::size_t n) noexcept;
    void enter_pipeline_fallback() noexcept;
    void reset_pipeline() noexcept;
    void wait_for_done(std::uint32_t target, bool* waited) noexcept;

    static constexpr std::uint32_t kPipelineChannels = kFullChannels;
    ParallelService* service_{nullptr};
    bool parallel_{false};
    std::uint32_t split_layer_{9U};
    std::uint32_t max_frames_{0};
    std::atomic<std::uint32_t> submitted_{0};
    std::atomic<std::uint32_t> done_seq_{0};
    std::atomic<std::uint32_t> wait_blocks_{0};
    float* boundary_[2]{};
    float* head_partial_[2]{};
    float* dry_[2]{};
    float* out_[2]{};
    // 单核 fallback 的延迟输出环形队列，长度始终为 max_frames_。
    float* pending_out_{nullptr};
    std::uint32_t pending_head_{0};
    std::uint32_t pending_count_{0};
    bool pipeline_fallback_{false};
};

} // namespace nam_a2::helion
