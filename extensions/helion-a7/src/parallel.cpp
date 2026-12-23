// SPDX-License-Identifier: MPL-2.0
//
// nam-a2-engine / extensions/helion-a7 —— 层流水线工作线程（POSIX，可选）
//
// 从 Helion 的 nam_a2_parallel.cpp 迁入，去掉 Helion 测量钩子依赖，
// 保持同一套队列/调度/休眠策略；没有 pthread 的构建编译为 stub。
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "nam_a2_helion_parallel.hpp"

#if defined(NAM_A2_HELION_PARALLEL_PTHREAD)
#include <pthread.h>
#include <sched.h>
#include <time.h>
#if defined(__linux__)
#include <unistd.h>
#endif
#endif

namespace nam_a2::helion {

void parallel_relax_slow() noexcept {
#if defined(NAM_A2_HELION_PARALLEL_PTHREAD)
    // 20 µs 足够让同核的 CFS 线程拿到时间片；正常实时路径不会走到这里。
    struct timespec ts{};
    ts.tv_nsec = 20 * 1000;
    (void)nanosleep(&ts, nullptr);
#endif
}

#if defined(NAM_A2_HELION_PARALLEL_PTHREAD)

namespace {
constexpr std::size_t kWorkerStackBytes = 256U * 1024U;
// 空闲轮询间隔。工作线程是 SCHED_FIFO 60：如果空转自旋，会把每核默认
// 950ms/1s 的 RT 带宽吃满，内核随后停它约 50ms，tail 直接错过 deadline。
// 用短睡把 RT 运行时间压到 tail 本身（约 75%），同时把任务启动延迟控制在 50µs。
constexpr long kIdleSleepNs = 50 * 1000;

bool core_in_range(std::uint32_t core) noexcept {
#if defined(__linux__)
    if (core >= static_cast<std::uint32_t>(CPU_SETSIZE)) return false;
    cpu_set_t set;
    CPU_ZERO(&set);
    if (::sched_getaffinity(0, sizeof(set), &set) == 0)
        return CPU_ISSET(static_cast<int>(core), &set) != 0;
    return true;
#else
    return core < 1024U;
#endif
}
} // namespace

void* ParallelService::entry(void* ctx) {
    static_cast<ParallelService*>(ctx)->run();
    return nullptr;
}

bool ParallelService::start(std::uint32_t core, int priority) noexcept {
    // 校验 core 上界/当前允许集合；非法请求直接失败，调用方回落单核。
    if (!core_in_range(core)) return false;
    if (has_thread_) stop();

    head_.store(0U, std::memory_order_relaxed);
    tail_.store(0U, std::memory_order_relaxed);
    stop_.store(false, std::memory_order_relaxed);
    core_ = core;

    pthread_attr_t attr;
    if (pthread_attr_init(&attr) != 0) return false;
    (void)pthread_attr_setstacksize(&attr, kWorkerStackBytes);
    // 关键：显式指定调度策略，不能让工作线程继承调用方的 SCHED_FIFO。
    // 否则 `chrt -f 80 ./prog` 启动时，工作线程会以 RT 80 自旋，和音频线程
    // 抢同一个核（实测会把整链从 1668 µs 拖到 2016 µs）。
    struct sched_param sp{};
    sp.sched_priority = priority > 0 ? priority : 0;
    (void)pthread_attr_setinheritsched(&attr, PTHREAD_EXPLICIT_SCHED);
    (void)pthread_attr_setschedpolicy(&attr, priority > 0 ? SCHED_FIFO : SCHED_OTHER);
    (void)pthread_attr_setschedparam(&attr, &sp);

    int rc = pthread_create(&thread_, &attr, &ParallelService::entry, this);
    if (rc != 0) {
        // SCHED_FIFO 通常需要 CAP_SYS_NICE；失败就退回默认策略，核心绑定仍然有效。
        pthread_attr_t plain;
        if (pthread_attr_init(&plain) != 0) {
            pthread_attr_destroy(&attr);
            has_thread_ = false;
            return false;
        }
        (void)pthread_attr_setstacksize(&plain, kWorkerStackBytes);
        (void)pthread_attr_setinheritsched(&plain, PTHREAD_EXPLICIT_SCHED);
        (void)pthread_attr_setschedpolicy(&plain, SCHED_OTHER);
        struct sched_param plain_sp{};
        (void)pthread_attr_setschedparam(&plain, &plain_sp);
        rc = pthread_create(&thread_, &plain, &ParallelService::entry, this);
        pthread_attr_destroy(&plain);
    }
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        has_thread_ = false;
        return false;
    }

    has_thread_ = true;
    return true;
}

void ParallelService::stop() noexcept {
    if (!has_thread_) return;
    stop_.store(true, std::memory_order_release);
    pthread_join(thread_, nullptr);
    has_thread_ = false;
}

void ParallelService::submit(const ParallelJob& job) noexcept {
    std::uint32_t h = head_.load(std::memory_order_relaxed);
    while (h - tail_.load(std::memory_order_acquire) >= kQueue)
        cpu_relax();
    jobs_[h & kMask] = job;
    head_.store(h + 1U, std::memory_order_release);
}

void ParallelService::run() noexcept {
#if defined(__linux__)
    // 在自身线程里绑定：pthread_setaffinity_np 在部分 musl/内核组合上不可靠，
    // 而 sched_setaffinity(0, ...) 直接作用于当前线程。
    // 注意不要用 sysconf(_SC_NPROCESSORS_ONLN) 做前置判断：musl 在
    // `taskset -c 2` 下会返回 1（当前掩码里的核数），从而错误地跳过绑核。
    {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(static_cast<int>(core_), &set);
        (void)::sched_setaffinity(0, sizeof(set), &set);
    }
#endif
    for (;;) {
        const std::uint32_t t = tail_.load(std::memory_order_relaxed);
        if (t == head_.load(std::memory_order_acquire)) {
            if (stop_.load(std::memory_order_acquire)) return;
            // 空闲即短睡：绝不能空转，否则 SCHED_FIFO 会触发 RT 带宽节流。
            struct timespec ts{};
            ts.tv_nsec = kIdleSleepNs;
            (void)nanosleep(&ts, nullptr);
            continue;
        }
        // 先拷贝再释放队列槽：生产者随后可以覆盖该槽位。
        const ParallelJob job = jobs_[t & kMask];
        tail_.store(t + 1U, std::memory_order_release);
        if (job.tail != nullptr) {
            job.tail(job.model, job.dry, job.boundary, job.head_partial, job.out, job.n, job.split);
        }
        if (job.done != nullptr) job.done->store(job.seq, std::memory_order_release);
        // stop() 到达时仍先把已入队任务执行完并写回 done，再在队列为空时退出；
        // 这样 Engine::nam_parallel_drain() 不会永久自旋（有界完成）。
    }
}

#else // !NAM_A2_HELION_PARALLEL_PTHREAD

bool ParallelService::start(std::uint32_t core, int priority) noexcept {
    (void)core;
    (void)priority;
    return false;
}

void ParallelService::stop() noexcept {}

void ParallelService::submit(const ParallelJob& job) noexcept {
    (void)job;
}

void ParallelService::run() noexcept {}

#endif

} // namespace nam_a2::helion
