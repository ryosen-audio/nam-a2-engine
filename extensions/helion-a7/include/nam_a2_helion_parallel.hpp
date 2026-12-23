// SPDX-License-Identifier: MPL-2.0
//
// nam-a2-engine / extensions/helion-a7 —— 层流水线的跨核执行器（可选扩展）
//
// 从 Helion（https://github.com/ryosen-audio/helion，MPL-2.0，
// Copyright (c) 2026 PP Kun (PPKunOfficial)）的 nam_parallel.hpp 迁入，
// 去掉 Helion 私有测量钩子，接口与任务协议保持一致。
//
// 设计：
//   * 音频线程只做 submit（无锁 SPSC 队列）；
//   * 工作线程从队列取任务并调用函数指针；
//   * 线程创建/绑定/销毁全部在 parallel.cpp 里，只在控制线程调用；
//   * 没有 pthread 的构建（如 freestanding）编译成 stub，能力关闭。
//
// 这个头不依赖模型类型或 pthread 实现细节（pthread 仅在可用时包含，
// 用于服务对象里的线程句柄）。
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

#if !defined(NAM_A2_HELION_FREESTANDING) && (defined(__unix__) || defined(__APPLE__))
#include <pthread.h>
#define NAM_A2_HELION_PARALLEL_PTHREAD 1
#define NAM_A2_HELION_PARALLEL_AVAILABLE 1
#else
#define NAM_A2_HELION_PARALLEL_AVAILABLE 0
#endif

namespace nam_a2::helion {

// 自旋等待的 CPU hint。Cortex-A7 / x86 都退让流水线；不是系统调用。
inline void cpu_relax() noexcept {
#if defined(__arm__) || defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

// 自旋过久后的慢速退让：短睡让出 CPU。只会在异常等待（工作核被抢占、
// 配平严重失衡）时触发，正常稳态一次都不会走到。音频线程也可安全调用。
void parallel_relax_slow() noexcept;

// tail 执行体：由 Full 模型或 FullInt16 注入，避免服务层依赖模板/模型类型。
//   model        = Model<8>* 或 FullInt16*
//   dry          = 本 block 的干声（tail 各层 mixin 用）
//   boundary     = prefix 最后一层的输出，[C][n] 平面布局
//   head_partial = prefix 各层对 head 的累加，[n][C] 交错布局
//   out          = tail 写出的本 block 输出
using TailFn = void (*)(void* model, const float* dry, const float* boundary,
                        const float* head_partial, float* out, std::size_t n,
                        std::uint32_t split) noexcept;

struct ParallelJob {
    void* model{nullptr};
    TailFn tail{nullptr};
    const float* dry{nullptr};
    const float* boundary{nullptr};
    const float* head_partial{nullptr};
    float* out{nullptr};
    // 任务完成时工作线程 release-store 到这个序号；音频线程 acquire 等待。
    std::atomic<std::uint32_t>* done{nullptr};
    std::uint32_t seq{0};
    std::uint32_t n{0};
    std::uint32_t split{0};
};

// 单工作线程、单生产者/单消费者队列。正常每块只有 1 个在途任务；
// 队列留 4 个槽位吸收换链过渡期（旧链 tail 未完成、新链已 submit）。
class ParallelService {
  public:
    static constexpr std::uint32_t kQueue = 4U;
    static constexpr std::uint32_t kMask = kQueue - 1U;

    ParallelService() noexcept = default;
    ParallelService(const ParallelService&) = delete;
    ParallelService& operator=(const ParallelService&) = delete;

    // 控制线程：创建工作线程并尝试绑定到 core、SCHED_FIFO priority。
    // priority <= 0 表示不请求实时调度。失败不影响音频（调用方回落单核）。
    [[nodiscard]] bool start(std::uint32_t core, int priority) noexcept;
    void stop() noexcept;

    [[nodiscard]] bool active() const noexcept {
#if defined(NAM_A2_HELION_PARALLEL_PTHREAD)
        return has_thread_.load(std::memory_order_relaxed);
#else
        return false;
#endif
    }
    [[nodiscard]] std::uint32_t worker_core() const noexcept { return core_; }

    // 音频线程：发布 tail 任务。队列满时自旋等待（正常不会发生）。
    void submit(const ParallelJob& job) noexcept;

  private:
    static void* entry(void* ctx);
    void run() noexcept;

    ParallelJob jobs_[kQueue]{};
    std::atomic<std::uint32_t> head_{0}; // 生产者写
    std::atomic<std::uint32_t> tail_{0}; // 消费者写
    std::atomic<bool> stop_{false};
#if defined(NAM_A2_HELION_PARALLEL_PTHREAD)
    pthread_t thread_{};
    std::atomic<bool> has_thread_{false};
#else
    void* thread_{nullptr};
#endif
    std::uint32_t core_{0};
};

} // namespace nam_a2::helion
