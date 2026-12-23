// SPDX-License-Identifier: MPL-2.0
//
// nam-a2-engine / extensions/helion-a7 —— Full/Lite/INT16/层流水线门面
//
// 从 Helion 的 libhelion/src/nam_a2.cpp（NamA2 门面部分）迁入，
// 保留 Arena 顺序布局、档位切换与 +1 block 双缓冲流水线语义；改用上游
// namb_reader 与本地 Workspace，去掉 Helion 测量钩子与 profiling。
#include "nam_a2_helion.hpp"

#include <algorithm>

#include "nam_a2_helion_detail.hpp"
#include "namb_reader.h"

namespace nam_a2::helion {

using namespace detail;

#if defined(NAM_A2_HELION_TESTING) && NAM_A2_HELION_TESTING
namespace detail {
EngineProcessTestHook g_engine_process_test_hook = nullptr;
void set_engine_process_test_hook(EngineProcessTestHook hook) noexcept {
    g_engine_process_test_hook = hook;
}
} // namespace detail
#endif

// ---------------------------------------------------------------- 生命周期

std::size_t Engine::arena_bytes(std::uint32_t max_frames) noexcept {
    if (max_frames == 0U) max_frames = 1U;
    if (max_frames > kMaxFrames) max_frames = kMaxFrames;
    const std::size_t n = max_frames;
    // head_partial 在 Full 是 [frame][C] 紧凑；Lite 是 [C][frame] 平面。
    const std::size_t hp = std::max<std::size_t>(
        kFullChannels * n,
        kLiteChannels * (static_cast<std::size_t>(kHeadKernel) - 1U + n));
    // 两个 slot 的 boundary/head_partial/dry/out + 单核 fallback 的 pending 队列，
    // 加上 9 次 arena 对齐余量。
    const std::size_t pipe = 2U * kFullChannels * n + 2U * hp + 2U * n + 2U * n + n;
    const std::size_t pipe_bytes = pipe * sizeof(float) + 9U * 32U;

    const std::size_t int16 = FullInt16::available() ? FullInt16::arena_bytes(max_frames) : 0U;
    return Full::arena_bytes(max_frames) + int16 + Lite::arena_bytes(max_frames) + pipe_bytes;
}

bool Engine::init(std::span<std::byte> arena, std::uint32_t max_frames) noexcept {
    if (inited_) nam_parallel_drain();
    if (max_frames == 0U) max_frames = 1U;
    if (max_frames > kMaxFrames) max_frames = kMaxFrames;
    max_frames_ = max_frames;

    // 失败时把对象留在安全的空状态（inited_=false），不保留半初始化后端。
    inited_ = false;
    kind_ = NambA2Kind::none;
    precision_ = Precision::f32;
    parallel_ = false;
    service_ = nullptr;
    split_layer_ = 9U;
    full_.clear_storage();
    lite_.clear_storage();
    full_int16_.invalidate();
    for (std::uint32_t i = 0; i < 2U; ++i) {
        boundary_[i] = nullptr;
        head_partial_[i] = nullptr;
        dry_[i] = nullptr;
        out_[i] = nullptr;
    }
    pending_out_ = nullptr;
    pending_head_ = 0;
    pending_count_ = 0;
    pipeline_fallback_ = false;
    reset_pipeline();

    const auto fail = [this]() noexcept {
        full_.clear_storage();
        lite_.clear_storage();
        full_int16_.invalidate();
        for (std::uint32_t i = 0; i < 2U; ++i) {
            boundary_[i] = nullptr;
            head_partial_[i] = nullptr;
            dry_[i] = nullptr;
            out_[i] = nullptr;
        }
        pending_out_ = nullptr;
        pending_head_ = 0;
        pending_count_ = 0;
        pipeline_fallback_ = false;
        inited_ = false;
        kind_ = NambA2Kind::none;
        precision_ = Precision::f32;
        parallel_ = false;
        service_ = nullptr;
        reset_pipeline();
        return false;
    };

    Workspace ws(arena);
    if (!full_.init_workspace(ws, max_frames)) return fail();
    // INT16 状态区在 init 时一次划出；不可用的平台（非 ARMv7 NEON）不占内存。
    if (FullInt16::available() && !full_int16_.allocate_workspace(ws)) return fail();
    if (!lite_.init_workspace(ws, max_frames)) return fail();

    const std::size_t hp = std::max<std::size_t>(
        kFullChannels * max_frames_,
        kLiteChannels * (static_cast<std::size_t>(kHeadKernel) - 1U + max_frames_));
    for (std::uint32_t i = 0; i < 2U; ++i) {
        boundary_[i] = ws.alloc_aligned<float>(kFullChannels * max_frames_);
        head_partial_[i] = ws.alloc_aligned<float>(hp);
        dry_[i] = ws.alloc_aligned<float>(max_frames_);
        out_[i] = ws.alloc_aligned<float>(max_frames_);
        if (boundary_[i] == nullptr || head_partial_[i] == nullptr || dry_[i] == nullptr ||
            out_[i] == nullptr)
            return fail();
    }
    pending_out_ = ws.alloc_aligned<float>(max_frames_);
    if (pending_out_ == nullptr) return fail();

    kind_ = NambA2Kind::none;
    precision_ = Precision::f32;
    reset_pipeline();
    inited_ = true;
    return true;
}

// ---------------------------------------------------------------- 层流水线

void Engine::reset_pipeline() noexcept {
    submitted_.store(0U, std::memory_order_relaxed);
    done_seq_.store(0U, std::memory_order_release);
    wait_blocks_.store(0U, std::memory_order_relaxed);
    pipeline_fallback_ = false;
    pending_head_ = 0;
    pending_count_ = 0;
    // INT16 的 prefix/tail 削顶统计同样以 block 配对，清空相位后重新计数。
    full_int16_.reset_parallel();
    for (std::uint32_t i = 0; i < 2U; ++i) {
        if (out_[i] != nullptr) rt::memset(out_[i], 0, max_frames_ * sizeof(float));
        if (dry_[i] != nullptr) rt::memset(dry_[i], 0, max_frames_ * sizeof(float));
    }
    if (pending_out_ != nullptr)
        rt::memset(pending_out_, 0, max_frames_ * sizeof(float));
}

void Engine::wait_for_done(std::uint32_t target, bool* waited) noexcept {
    bool local_waited = false;
    std::uint32_t spins = 0;
    while (static_cast<std::int32_t>(done_seq_.load(std::memory_order_acquire) - target) < 0) {
        local_waited = true;
        cpu_relax();
        if ((++spins & 0x3FFFU) == 0U) parallel_relax_slow();
    }
    if (waited != nullptr && local_waited) *waited = true;
}

void Engine::nam_parallel_drain() noexcept {
    if (service_ == nullptr) return;
    std::uint32_t spins = 0;
    while (static_cast<std::int32_t>(done_seq_.load(std::memory_order_acquire) -
                                     submitted_.load(std::memory_order_relaxed)) < 0) {
        cpu_relax();
        if ((++spins & 0x3FFFU) == 0U) parallel_relax_slow();
    }
}

void Engine::set_nam_parallel(ParallelService* service, bool enabled,
                              std::uint32_t split_layer) noexcept {
    nam_parallel_drain();
    // parallel_ 只表示“请求”；是否真的走流水线由 parallel_active() 再检查
    // service->active()、模型类型与精度档。这样服务晚于 attach 启动也能生效。
    parallel_ = enabled && service != nullptr;
    service_ = parallel_ ? service : nullptr;
    split_layer_ = split_layer == 0U ? 9U : split_layer;
    if (split_layer_ < 1U) split_layer_ = 1U;
    if (split_layer_ >= kNumLayers) split_layer_ = kNumLayers - 1U;
    reset_pipeline();
}

bool Engine::parallel_active() const noexcept {
    if (!inited_ || !parallel_ || service_ == nullptr || !service_->active()) return false;
    if (pipeline_fallback_) return false;
    if (kind_ != NambA2Kind::full) return false;
    if (precision_ == Precision::int16) return full_int16_.ready();
    return precision_ == Precision::f32 && full_.loaded();
}

namespace {
void full_tail(void* model, const float* dry, const float* boundary,
               const float* head_partial, float* out, std::size_t n,
               std::uint32_t split) noexcept {
    static_cast<Full*>(model)->process_tail(dry, n, boundary, head_partial, out, split);
}

void full_int16_tail(void* model, const float* dry, const float* boundary,
                     const float* head_partial, float* out, std::size_t n,
                     std::uint32_t split) noexcept {
    static_cast<FullInt16*>(model)->process_tail(dry, n, boundary, head_partial, out, split);
}
} // namespace

void Engine::process_parallel(const float* in, float* out, std::size_t n) noexcept {
    // 双缓冲流水：音频线程做 block N 的 prefix 并提交 tail N，然后取 tail N-1 的输出。
    // 稳态下 tail N-1 已有一个完整 block（1333 µs）的时间完成，等待接近 0。
    const std::uint32_t seq = submitted_.load(std::memory_order_relaxed) + 1U;
    const std::uint32_t slot = seq & 1U;
    // 复用 slot 前确认 tail (seq-2) 已读完；正常上一块已经等过，不会自旋。
    if (seq >= 3U) wait_for_done(seq - 2U, nullptr);

    rt::memcpy(dry_[slot], in, n * sizeof(float));

    ParallelJob job{};
    job.dry = dry_[slot];
    job.boundary = boundary_[slot];
    job.head_partial = head_partial_[slot];
    job.out = out_[slot];
    job.done = &done_seq_;
    job.seq = seq;
    job.n = static_cast<std::uint32_t>(n);
    job.split = split_layer_;
    if (precision_ == Precision::int16) {
        full_int16_.process_prefix(in, n, boundary_[slot], head_partial_[slot], split_layer_);
        job.model = &full_int16_;
        job.tail = &full_int16_tail;
    } else {
        full_.process_prefix(in, n, boundary_[slot], head_partial_[slot], split_layer_);
        job.model = &full_;
        job.tail = &full_tail;
    }
    const bool accepted = service_->submit(job);
    bool waited = false;
    if (!accepted) {
        // ParallelService::stop() 与音频线程并发：stop 已拒绝本块 submit。
        // 先等待前一块（若已被接受）的 tail 完成，避免与 worker 同时写 tail
        // 层；然后在音频线程同步执行本块 tail 并写 done，最后仍按正常流水线
        // 规则交付上一块输出。下一次 process 会因 pending 走 fallback。
        if (seq >= 2U) wait_for_done(seq - 1U, &waited);
        if (job.tail != nullptr)
            job.tail(job.model, job.dry, job.boundary, job.head_partial, job.out, n,
                     job.split);
        if (job.done != nullptr) job.done->store(job.seq, std::memory_order_release);
        if (seq >= 2U) {
            if (waited) wait_blocks_.fetch_add(1U, std::memory_order_relaxed);
            rt::memcpy(out, out_[slot ^ 1U], n * sizeof(float));
        } else {
            rt::memset(out, 0, n * sizeof(float));
        }
        submitted_.store(seq, std::memory_order_relaxed);
        return;
    }

    if (seq >= 2U) {
        wait_for_done(seq - 1U, &waited);
        if (waited) wait_blocks_.fetch_add(1U, std::memory_order_relaxed);
        rt::memcpy(out, out_[slot ^ 1U], n * sizeof(float));
    } else {
        // 第一块没有上一块的 tail，输出一个 block 的静音（流水线填充）。
        rt::memset(out, 0, n * sizeof(float));
    }
    submitted_.store(seq, std::memory_order_relaxed);
}

// ---------------------------------------------------------------- 档位与加载

bool Engine::set_precision(Precision precision) noexcept {
    if (!inited_ || kind_ == NambA2Kind::none) return false;
    if (precision == precision_) return true; // 幂等：重复设置不打断正在跑的历史
    nam_parallel_drain(); // 切档会改共享层历史，先等在途 tail 收尾
    if (precision == Precision::f32) {
        if (precision_ == Precision::int16) full_.reset(); // FP32 历史需重新 prewarm
        precision_ = Precision::f32;
        reset_pipeline();
        return true;
    }
    if (kind_ != NambA2Kind::full || !FullInt16::available()) return false;
    if (!full_int16_.ready() && !full_int16_.prepare()) {
        full_.reset(); // 探针已搅乱共享的 FP32 历史，恢复干净状态再退回 f32
        reset_pipeline();
        return false;
    }
    full_int16_.reset(); // 对齐共享层写指针 + 清 INT16 历史 + prewarm
    precision_ = Precision::int16;
    reset_pipeline();
    return true;
}

std::uint64_t Engine::saturation_blocks() const noexcept {
    if (kind_ != NambA2Kind::full || precision_ != Precision::int16) return 0U;
    return full_int16_.saturation_blocks();
}

void Engine::reset_saturation() noexcept { full_int16_.reset_saturation(); }

bool Engine::load_namb(const void* data, std::size_t size) noexcept {
    if (!inited_ || data == nullptr || size == 0) return false;
    nam_parallel_drain();

    namb_model_t m{};
    if (namb_parse(data, size, &m) != NAMB_OK) return false;
    if (namb_verify_crc(data, size) != NAMB_OK) return false;
    if (!(m.sample_rate >= 47999.0 && m.sample_rate <= 48001.0)) return false;
    const auto rate = static_cast<std::uint32_t>(rt::lround(m.sample_rate));

    NambA2Kind kind = NambA2Kind::none;
    if (namb_check_a2full(&m) == NAMB_OK) kind = NambA2Kind::full;
    else if (namb_check_a2lite(&m) == NAMB_OK) kind = NambA2Kind::lite;

    switch (kind) {
    case NambA2Kind::full:
        if (!full_.load_weights(m.weights, m.weight_count, true)) return false;
        full_.sample_rate_ = rate;
        full_int16_.invalidate_prepared(); // 权重已换，仅作废旧量化表，保留 arena 指针
        kind_ = NambA2Kind::full;
        precision_ = Precision::f32;
        reset_pipeline();
        return true;
    case NambA2Kind::lite:
        if (!lite_.load_weights(m.weights, m.weight_count, true)) return false;
        lite_.sample_rate_ = rate;
        kind_ = NambA2Kind::lite;
        precision_ = Precision::f32;
        reset_pipeline();
        return true;
    default:
        return false;
    }
}

void Engine::reset() noexcept {
    nam_parallel_drain();
    switch (kind_) {
    case NambA2Kind::full:
        if (precision_ == Precision::int16)
            full_int16_.reset();
        else
            full_.reset();
        break;
    case NambA2Kind::lite:
        lite_.reset();
        break;
    default:
        break;
    }
    reset_pipeline();
}

void Engine::prewarm() noexcept {
    nam_parallel_drain();
    switch (kind_) {
    case NambA2Kind::full:
        if (precision_ == Precision::int16)
            full_int16_.reset(); // reset() 内含 prewarm
        else
            full_.prewarm();
        break;
    case NambA2Kind::lite:
        lite_.prewarm();
        break;
    default:
        break;
    }
    reset_pipeline();
}

void Engine::process_single_core(const float* in, float* out, std::size_t n) noexcept {
    switch (kind_) {
    case NambA2Kind::full:
        if (precision_ == Precision::int16)
            full_int16_.process(in, out, n);
        else
            full_.process(in, out, n);
        break;
    case NambA2Kind::lite:
        lite_.process(in, out, n);
        break;
    default:
        if (out != nullptr)
            for (std::size_t i = 0; i < n; ++i)
                out[i] = 0.0F;
        break;
    }
}

void Engine::enter_pipeline_fallback() noexcept {
    if (pipeline_fallback_) return;
    // 先等在途 tail 完成；之后 worker 不再访问本模型的 layers_/head_。
    nam_parallel_drain();
    const std::uint32_t last = submitted_.load(std::memory_order_relaxed);
    pending_head_ = 0;
    pending_count_ = 0;
    if (last != 0U && pending_out_ != nullptr && max_frames_ != 0U) {
        const std::uint32_t slot = last & 1U;
        if (out_[slot] != nullptr) {
            rt::memcpy(pending_out_, out_[slot], max_frames_ * sizeof(float));
            pending_count_ = max_frames_;
        }
    }
    submitted_.store(0U, std::memory_order_relaxed);
    done_seq_.store(0U, std::memory_order_release);
    pipeline_fallback_ = true;
}

void Engine::process_pipeline_fallback(const float* in, float* out, std::size_t n) noexcept {
    if (n > max_frames_) n = max_frames_;
    if (out == nullptr || n == 0) return;
    if (!pipeline_fallback_) enter_pipeline_fallback();

    // pending 队列满长 max_frames_；若异常状态（未分配）则退回单核。
    float* const scratch = dry_[0];
    if (scratch == nullptr || pending_out_ == nullptr || pending_count_ != max_frames_ ||
        max_frames_ == 0U) {
        process_single_core(in, out, n);
        return;
    }

    // 先处理当前输入到 scratch：即使 in/out 别名，也不会在读完输入前覆盖 out。
    process_single_core(in, scratch, n);

    const std::uint32_t cap = max_frames_;
    const std::uint32_t old_head = pending_head_;
    const auto m = static_cast<std::uint32_t>(n);
    for (std::uint32_t i = 0; i < m; ++i) {
        const std::uint32_t idx = (old_head + i) % cap;
        out[i] = pending_out_[idx];
        pending_out_[idx] = scratch[i];
    }
    pending_head_ = (old_head + m) % cap;
}

void Engine::process(const float* in, float* out, std::size_t n) noexcept {
#if defined(NAM_A2_HELION_TESTING) && NAM_A2_HELION_TESTING
    if (detail::g_engine_process_test_hook != nullptr) detail::g_engine_process_test_hook();
#endif
    if (n > max_frames_) n = max_frames_;
    if (out == nullptr || n == 0) return;

    const bool pending =
        pipeline_fallback_ ||
        submitted_.load(std::memory_order_acquire) != 0U;

    if (in == nullptr) {
        if (pending) process_pipeline_fallback(in, out, n);
        else process_single_core(in, out, n);
        return;
    }

    if (pending) {
        // 正常等长块且流水线仍可用 → 双缓冲并发路径；否则（换 block 大小、
        // service 已停止等）先 drain 再走单核延迟 fallback，避免与 worker
        // 同时访问 layers_/head_，同时把上一块输出交还给调用方。
        if (!pipeline_fallback_ && n == max_frames_ && parallel_active()) {
            process_parallel(in, out, n);
            return;
        }
        process_pipeline_fallback(in, out, n);
        return;
    }

    if (parallel_active() && n == max_frames_) {
        process_parallel(in, out, n);
        return;
    }
    process_single_core(in, out, n);
}

std::uint32_t Engine::channels() const noexcept {
    switch (kind_) {
    case NambA2Kind::full:
        return kFullChannels;
    case NambA2Kind::lite:
        return kLiteChannels;
    default:
        return 0U;
    }
}

std::uint32_t Engine::weight_count() const noexcept {
    switch (kind_) {
    case NambA2Kind::full:
        return Full::kWeightCount;
    case NambA2Kind::lite:
        return Lite::kWeightCount;
    default:
        return 0U;
    }
}

std::uint32_t Engine::sample_rate() const noexcept {
    switch (kind_) {
    case NambA2Kind::full:
        return full_.sample_rate();
    case NambA2Kind::lite:
        return lite_.sample_rate();
    default:
        return 0U;
    }
}

const char* Engine::arch_name() const noexcept {
    switch (kind_) {
    case NambA2Kind::full:
        return "a2-full";
    case NambA2Kind::lite:
        return "a2-lite";
    default:
        return "none";
    }
}

} // namespace nam_a2::helion
