// SPDX-License-Identifier: MPL-2.0
//
// nam-a2-engine / extensions/helion-a7 —— 自检与 golden/精度/流水线测试
//
//   nam_a2_helion_tests                        全部自检
//   nam_a2_helion_tests --emit model.namb in.raw out.raw [block]
//   nam_a2_helion_tests --emit-int16 model.namb in.raw out.raw [block]
//
// 测试不依赖 Helion 的 libhelion/runtime；只使用本扩展 + 仓库自带参考模型
// （reference/a2_reference.c、test/accuracy/a2_reference_f32.c）与官方
// golden / captures。
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <span>
#include <string>
#include <vector>

#include "nam_a2_helion.hpp"
#include "nam_a2_helion_full.h"
#include "nam_a2_helion_lite.h"

extern "C" {
#include "a2_reference.h"
#include "a2_reference_f32.h"
#include "namb_reader.h"
}

using namespace nam_a2::helion;

namespace {

int g_fails = 0;

void check(bool ok, const char* what) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fails;
}

std::string root_dir() {
#ifdef NAM_A2_HELION_TEST_ROOT
    return NAM_A2_HELION_TEST_ROOT;
#else
    return ".";
#endif
}

bool read_bytes(const std::string& path, std::vector<std::byte>* out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff n = f.tellg();
    if (n <= 0) return false;
    out->resize(static_cast<std::size_t>(n));
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out->data()), n);
    return static_cast<std::streamoff>(f.gcount()) == n;
}

bool read_f32(const std::string& path, std::vector<float>* out) {
    std::vector<std::byte> b;
    if (!read_bytes(path, &b) || (b.size() % sizeof(float)) != 0U) return false;
    out->resize(b.size() / sizeof(float));
    std::memcpy(out->data(), b.data(), b.size());
    return true;
}

bool write_f32(const std::string& path, const std::vector<float>& v) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(reinterpret_cast<const char*>(v.data()),
            static_cast<std::streamsize>(v.size() * sizeof(float)));
    return static_cast<bool>(f);
}

struct Error {
    double peak_error{0.0};
    double esr_db{0.0};
    double max_abs{0.0};
    double peak{0.0};
    bool finite{true};
};

Error measure_f32(const float* y, const double* ref, std::size_t n) {
    Error e;
    double err = 0.0, sig = 0.0, worst = 0.0, peak = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(y[i]) || !std::isfinite(ref[i])) e.finite = false;
        const double d = static_cast<double>(y[i]) - ref[i];
        err += d * d;
        sig += ref[i] * ref[i];
        worst = std::max(worst, std::fabs(d));
        peak = std::max(peak, std::fabs(ref[i]));
    }
    e.max_abs = worst;
    e.peak = peak;
    e.peak_error = worst / (peak > 0.0 ? peak : 1.0);
    e.esr_db = 10.0 * std::log10((err + 1e-300) / (sig + 1e-300));
    if (!std::isfinite(e.esr_db) || !std::isfinite(e.peak_error)) e.finite = false;
    return e;
}

Error measure_f32_f32(const float* y, const float* ref, std::size_t n) {
    std::vector<double> r(n);
    for (std::size_t i = 0; i < n; ++i) r[i] = ref[i];
    return measure_f32(y, r.data(), n);
}

class ModelRunner {
  public:
    bool init(const char* model_rel, std::uint32_t max_frames) {
        std::vector<std::byte> model;
        if (!read_bytes(root_dir() + "/" + model_rel, &model)) return false;
        mem_.assign(Engine::arena_bytes(max_frames) + 1U, std::byte{0});
        arena_ = std::span<std::byte>(mem_).subspan(1U); // 故意 1B 偏移，验证对齐余量
        if (!engine_.init(arena_, max_frames)) return false;
        return engine_.load_namb(model.data(), model.size());
    }
    Engine& engine() noexcept { return engine_; }

  private:
    std::vector<std::byte> mem_;
    std::span<std::byte> arena_;
    Engine engine_;
};

void process_blocks(Engine& e, const std::vector<float>& in, std::vector<float>& out,
                    std::uint32_t block) {
    out.assign(in.size(), 0.0F);
    for (std::size_t pos = 0; pos < in.size(); pos += block) {
        const std::size_t n = std::min<std::size_t>(block, in.size() - pos);
        e.process(in.data() + pos, out.data() + pos, n);
    }
}

// ---------------------------------------------------------------- golden

void test_golden(const char* model_rel, const char* golden_rel, const char* label) {
    ModelRunner r;
    const bool loaded = r.init(model_rel, 64U);
    check(loaded, (std::string(label) + " 加载 .namb").c_str());
    if (!loaded) return;
    std::vector<float> in, golden, out;
    const bool files = read_f32(root_dir() + "/test/golden_input.raw", &in) &&
                       read_f32(root_dir() + "/" + golden_rel, &golden) &&
                       in.size() == golden.size();
    check(files, (std::string(label) + " golden 文件可读且等长").c_str());
    if (!files) return;
    process_blocks(r.engine(), in, out, 64U);
    const Error e = measure_f32_f32(out.data(), golden.data(), golden.size());
    std::printf("    %s: frames=%zu max_abs=%.3e ESR=%.1f dB peak_err=%.3e\n", label, in.size(),
                e.max_abs, e.esr_db, e.peak_error);
    check(e.finite && e.peak_error <= 1e-4, (std::string(label) + " 对官方 golden 黑盒对拍").c_str());
}

// ---------------------------------------------------------------- 混合块 / 原地 / guard

void test_mixed_blocks(const char* model_rel, const char* label) {
    std::vector<std::byte> model;
    std::vector<float> in;
    const bool files = read_bytes(root_dir() + "/" + model_rel, &model) &&
                       read_f32(root_dir() + "/test/golden_input.raw", &in);
    check(files, (std::string(label) + " 混合块测试输入").c_str());
    if (!files) return;
    const std::size_t frames = std::min<std::size_t>(in.size(), 4001U);
    in.resize(frames);

    constexpr std::uint32_t kCap = 64U;
    std::vector<std::byte> mem(Engine::arena_bytes(kCap) + 32U, std::byte{0});
    Engine nam;
    const bool init = nam.init(std::span<std::byte>(mem).subspan(1U), kCap) &&
                      nam.load_namb(model.data(), model.size());
    check(init, (std::string(label) + " Engine 初始化").c_str());
    if (!init) return;

    std::vector<float> ref(frames);
    for (std::size_t i = 0; i < frames; ++i)
        nam.process(in.data() + i, ref.data() + i, 1U);

    nam.reset();
    std::vector<float> buf(frames + 2U, 2.0F);
    std::memcpy(buf.data() + 1U, in.data(), frames * sizeof(float));
    const std::size_t blocks[] = {64, 63, 4, 17, 9, 1, 2, 3, 48};
    for (std::size_t pos = 0, bi = 0; pos < frames; ++bi) {
        const std::size_t n = std::min<std::size_t>(blocks[bi % std::size(blocks)], frames - pos);
        float* p = buf.data() + 1U + pos;
        nam.process(p, p, n); // 原地
        pos += n;
    }
    bool same = true;
    bool signal = false;
    for (std::size_t i = 0; i < frames; ++i) {
        if (!(std::fabs(buf[i + 1U] - ref[i]) <= 1e-6F)) same = false;
        signal = signal || std::fabs(ref[i]) > 1e-6F;
    }
    check(same && signal && buf.front() == 2.0F && buf.back() == 2.0F,
          (std::string(label) + " 混合块/原地/边界 guard 与单样本输出一致").c_str());
}

// ---------------------------------------------------------------- 上游精度判据（缩短版）

std::vector<float> make_accuracy_signal() {
    const std::size_t n = 2048U;
    std::vector<float> x(n);
    // 覆盖：扫频、满幅噪声、脉冲、DC 台阶、小信号。
    const double two_pi = 6.283185307179586;
    for (std::size_t i = 0; i < 800U && i < n; ++i) {
        const double k = std::log(20000.0 / 20.0);
        const double phase =
            two_pi * 20.0 * (n / 48000.0) / k * (std::exp(k * (double)i / 800.0) - 1.0);
        x[i] = static_cast<float>(0.8 * std::sin(phase));
    }
    std::uint32_t seed = 0x5eed1234U;
    auto rng = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return static_cast<double>(seed) / 2147483648.0 - 1.0;
    };
    for (std::size_t i = 800U; i < 1200U && i < n; ++i) x[i] = static_cast<float>(rng());
    for (std::size_t i = 1200U; i < 1400U && i < n; ++i)
        x[i] = (i % 101U == 0U) ? ((i / 101U) & 1U ? -0.9F : 0.9F) : 0.0F;
    for (std::size_t i = 1400U; i < 1800U && i < n; ++i)
        x[i] = ((i / 200U) & 1U) ? -0.5F : 0.5F;
    for (std::size_t i = 1800U; i < n; ++i) x[i] = static_cast<float>(1e-4 * rng());
    return x;
}

template <class M>
void accuracy_against_ref(M& model, int channels, const std::vector<float>& weights,
                          const std::vector<float>& x, const char* label) {
    const std::size_t n = x.size();
    a2_ref_t* ref = a2_ref_create(channels, weights.data(), static_cast<int>(weights.size()));
    a2_ref32_t* ref32 = a2_ref32_create(channels, weights.data(), static_cast<int>(weights.size()));
    check(ref != nullptr && ref32 != nullptr, (std::string(label) + " 参考模型创建").c_str());
    if (!ref || !ref32) return;
    a2_ref_prewarm(ref);
    a2_ref32_prewarm(ref32);
    std::vector<double> yref(n), yref32d(n);
    a2_ref_process(ref, x.data(), yref.data(), static_cast<int>(n));
    a2_ref32_process(ref32, x.data(), yref32d.data(), static_cast<int>(n));
    a2_ref_destroy(ref);
    a2_ref32_destroy(ref32);
    std::vector<float> yref32(n);
    for (std::size_t i = 0; i < n; ++i) yref32[i] = static_cast<float>(yref32d[i]);
    const Error f32err = measure_f32(yref32.data(), yref.data(), n);
    check(f32err.finite, (std::string(label) + " 参考输出有限").c_str());

    const int blocks[] = {1, 7, 16, 48, 64, 0};
    bool all_ok = true;
    Error worst{0.0, -1e9, 0.0, 0.0, true};
    for (int block : blocks) {
        model.reset(); // 每次重置到静音 prewarm 状态
        std::vector<float> y(n);
        std::uint32_t sparse = 12345U;
        if (block == 0) {
            for (std::size_t pos = 0; pos < n;) {
                sparse = sparse * 1103515245U + 12345U;
                const std::size_t f = std::min<std::size_t>(
                    n - pos, 1U + (sparse >> 16) % 64U);
                model.process(x.data() + pos, y.data() + pos, f);
                pos += f;
            }
        } else {
            for (std::size_t pos = 0; pos < n; pos += static_cast<std::size_t>(block)) {
                const std::size_t f = std::min<std::size_t>(
                    n - pos, static_cast<std::size_t>(block));
                model.process(x.data() + pos, y.data() + pos, f);
            }
        }
        const Error e = measure_f32(y.data(), yref.data(), n);
        const bool ok = e.finite && e.esr_db <= f32err.esr_db + 12.0 &&
                        e.peak_error <= f32err.peak_error * 4.0;
        all_ok = all_ok && ok;
        if (e.esr_db - f32err.esr_db > worst.esr_db) worst.esr_db = e.esr_db - f32err.esr_db;
        if (e.peak_error > worst.peak_error) worst.peak_error = e.peak_error;
        if (!ok) std::printf("    %s block=%d ESR %.1f (f32 %.1f) peak %.3e (f32 %.3e)\n",
                             label, block, e.esr_db, f32err.esr_db, e.peak_error,
                             f32err.peak_error);
    }
    std::printf("    %s: worst ESR %+0.1f dB vs float32 yardstick, peak_err x%.2f\n", label,
                worst.esr_db, worst.peak_error / std::max(f32err.peak_error, 1e-30));
    check(all_ok, (std::string(label) + " 对双精度参考满足上游 accuracy 容差").c_str());
}

void test_accuracy_vs_reference(const char* model_rel, int channels, const char* label) {
    std::vector<std::byte> model_bytes;
    if (!read_bytes(root_dir() + "/" + model_rel, &model_bytes)) {
        check(false, (std::string(label) + " 读取 .namb").c_str());
        return;
    }
    namb_model_t m{};
    const bool parsed = namb_parse(model_bytes.data(), model_bytes.size(), &m) == NAMB_OK &&
                        namb_verify_crc(model_bytes.data(), model_bytes.size()) == NAMB_OK;
    check(parsed, (std::string(label) + " namb 解析").c_str());
    if (!parsed) return;
    const int expected_weights = a2_ref_weight_count(channels);
    check(static_cast<int>(m.weight_count) == expected_weights,
          (std::string(label) + " 权重数匹配参考").c_str());
    std::vector<float> weights(m.weight_count);
    std::memcpy(weights.data(), m.weights, weights.size() * sizeof(float));
    const auto x = make_accuracy_signal();
    ModelRunner r;
    const bool loaded = r.init(model_rel, 64U);
    check(loaded, (std::string(label) + " Engine 加载").c_str());
    if (!loaded) return;
    accuracy_against_ref(r.engine(), channels, weights, x, label);
}

template <std::uint32_t C> void test_random_accuracy(const char* label) {
    std::vector<float> weights(weight_count(C));
    std::uint32_t seed = 0xa2000000U + C;
    auto rng_uniform = [&seed]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return static_cast<double>(seed) / 2147483648.0 - 1.0;
    };
    const double gain = 1.0;
    const double scale = gain / std::sqrt(6.0 * static_cast<double>(C));
    for (float& w : weights) w = static_cast<float>(scale * rng_uniform());
    weights.back() = 0.25F; // head_scale
    constexpr std::uint32_t kCap = 64U;
    std::vector<std::byte> mem(Model<C>::arena_bytes(kCap) + 1U, std::byte{0});
    Model<C> model;
    const bool ok = model.init(std::span<std::byte>(mem).subspan(1U), kCap) &&
                    model.load_weights(weights.data(), weights.size(), true);
    check(ok, (std::string(label) + " 随机权重加载").c_str());
    if (!ok) return;
    const auto x = make_accuracy_signal();
    accuracy_against_ref(model, static_cast<int>(C), weights, x, label);
}

// ---------------------------------------------------------------- 层流水线（f32）

void test_pipeline_f32() {
    ModelRunner ref_runner;
    const bool loaded = ref_runner.init("weights/a2full.namb", 64U);
    check(loaded, "流水线 f32：加载 A2-Full");
    if (!loaded) return;

    constexpr std::size_t block = 64U;
    constexpr std::size_t blocks = 16U;
    std::vector<float> input(blocks * block);
    for (std::size_t i = 0; i < input.size(); ++i) {
        const float t = static_cast<float>(i) / 48000.0F;
        input[i] = 0.22F * std::sin(2.0F * 3.14159265F * 220.0F * t) +
                   0.08F * std::sin(2.0F * 3.14159265F * 1330.0F * t);
    }
    std::vector<float> out_ref(blocks * block);
    for (std::size_t b = 0; b < blocks; ++b)
        ref_runner.engine().process(input.data() + b * block, out_ref.data() + b * block, block);

    ModelRunner par_runner;
    check(par_runner.init("weights/a2full.namb", 64U), "流水线 f32：第二实例加载");
    ParallelService service;
    if (!service.start(0, 0)) {
        check(false, "流水线 f32：ParallelService 启动");
        return;
    }
    // 允许关闭：无服务/显式 disabled 时必须与单核逐位一致且无 +1 block 延迟。
    par_runner.engine().set_nam_parallel(nullptr, false, 0U);
    check(!par_runner.engine().parallel_active(), "流水线 f32：未 attach 时回落单核");
    std::vector<float> out_off(blocks * block);
    for (std::size_t b = 0; b < blocks; ++b)
        par_runner.engine().process(input.data() + b * block, out_off.data() + b * block, block);
    bool off_same = std::memcmp(out_ref.data(), out_off.data(), out_ref.size() * sizeof(float)) == 0;
    check(off_same, "流水线 f32：关闭时输出与单核逐位一致");

    bool all_ok = true;
    for (std::uint32_t split : {1U, 9U, 22U}) {
        par_runner.engine().set_nam_parallel(nullptr, false, 0U);
        par_runner.engine().reset();
        par_runner.engine().set_nam_parallel(&service, true, split);
        if (!par_runner.engine().parallel_active()) {
            all_ok = false;
            break;
        }
        std::vector<float> out_par(blocks * block);
        for (std::size_t b = 0; b < blocks; ++b)
            par_runner.engine().process(input.data() + b * block, out_par.data() + b * block, block);
        par_runner.engine().set_nam_parallel(nullptr, false, 0U); // drain

        bool ok = true;
        for (std::size_t i = 0; i < block; ++i)
            if (out_par[i] != 0.0F) ok = false; // 第一块静音填充
        bool signal = false;
        for (std::size_t b = 1; b < blocks; ++b) {
            for (std::size_t i = 0; i < block; ++i) {
                const float want = out_ref[(b - 1U) * block + i];
                if (out_par[b * block + i] != want) ok = false;
                signal = signal || std::fabs(want) > 1e-5F;
            }
        }
        if (!signal) ok = false;
        all_ok = all_ok && ok;
    }
    service.stop();
    check(all_ok, "流水线 f32：split=1/9/22 输出 = 单核延迟 1 block（逐位）");

    // A2-Lite 自动回落单核。
    ModelRunner lite_ref, lite_par;
    const bool lite_ok = lite_ref.init("weights/a2lite.namb", 64U) &&
                         lite_par.init("weights/a2lite.namb", 64U);
    check(lite_ok, "流水线 Lite：加载");
    if (lite_ok) {
        ParallelService s2;
        const bool started = s2.start(0, 0);
        if (started) lite_par.engine().set_nam_parallel(&s2, true, 9U);
        check(!lite_par.engine().parallel_active(), "流水线 Lite：parallel_active 为 false");
        std::vector<float> a(blocks * block), b(blocks * block);
        for (std::size_t k = 0; k < blocks; ++k) {
            lite_ref.engine().process(input.data() + k * block, a.data() + k * block, block);
            lite_par.engine().process(input.data() + k * block, b.data() + k * block, block);
        }
        if (started) s2.stop();
        check(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0,
              "流水线 Lite：输出与单核实例逐位一致");
    }
}

void test_split_single_thread() {
    std::vector<std::byte> model;
    if (!read_bytes(root_dir() + "/weights/a2full.namb", &model)) {
        check(false, "process_split：读取模型");
        return;
    }
    constexpr std::uint32_t cap = 128U;
    constexpr std::size_t n = 128U;
    std::vector<std::byte> mem(Full::arena_bytes(cap) + 16U, std::byte{0});
    Full m;
    const bool ok = m.init(std::span<std::byte>(mem).subspan(1U), cap) &&
                    m.load_namb(model.data(), model.size());
    check(ok, "process_split：Model<8> 初始化");
    if (!ok) return;
    std::vector<float> in(n);
    for (std::size_t i = 0; i < n; ++i) in[i] = 0.3F * std::sin(0.02F * static_cast<float>(i));
    std::vector<float> ref(n), out(n), boundary(8U * cap), head_partial(8U * cap);
    m.reset();
    m.process(in.data(), ref.data(), n);
    bool all = true;
    for (std::uint32_t split : {1U, 9U, 22U}) {
        m.reset();
        m.process_split(in.data(), out.data(), n, boundary.data(), head_partial.data(), split);
        all = all && (std::memcmp(ref.data(), out.data(), n * sizeof(float)) == 0);
    }
    check(all, "process_split：单线程 split 路径与 process() 逐位一致");
}

// ---------------------------------------------------------------- 并发/生命周期/边界回归

namespace {
void counting_tail(void* model, const float*, const float*, const float*, float*,
                   std::size_t, std::uint32_t) noexcept {
    static_cast<std::atomic<std::uint32_t>*>(model)->fetch_add(1U, std::memory_order_relaxed);
}
} // namespace

void test_parallel_service_safety() {
    ParallelService bad;
    check(!bad.start(0xFFFFFFFFu, 0) && !bad.active(),
          "ParallelService：非法 core 上界被拒绝");

    ParallelService s;
    if (!s.start(0, 0)) {
        check(false, "ParallelService：启动失败");
        return;
    }
    std::atomic<std::uint32_t> calls{0};
    std::atomic<std::uint32_t> done{0};
    for (std::uint32_t i = 1; i <= ParallelService::kQueue; ++i) {
        ParallelJob job{};
        job.model = &calls;
        job.tail = &counting_tail;
        job.done = &done;
        job.seq = i;
        s.submit(job);
    }
    s.stop(); // 必须先把已入队任务执行完并写回 done，再退出
    check(!s.active() && calls.load() == ParallelService::kQueue &&
              done.load() == ParallelService::kQueue,
          "ParallelService：stop 前入队任务全部执行并写回 done");
}

void test_pipeline_mixed_blocks() {
    ModelRunner ref_runner, par_runner;
    const bool loaded = ref_runner.init("weights/a2full.namb", 64U) &&
                        par_runner.init("weights/a2full.namb", 64U);
    check(loaded, "流水线混合块：加载两个 Engine");
    if (!loaded) return;

    constexpr std::uint32_t cap = 64U;
    const std::uint32_t block_sizes[] = {64U, 17U, 23U, 64U, 5U, 31U, 64U, 1U, 13U};
    std::size_t total = 0;
    for (std::uint32_t b : block_sizes) total += b;
    std::vector<float> input(total);
    for (std::size_t i = 0; i < total; ++i) {
        const float t = static_cast<float>(i) / 48000.0F;
        input[i] = 0.25F * std::sin(2.0F * 3.14159265F * 220.0F * t) +
                   0.10F * std::sin(2.0F * 3.14159265F * 910.0F * t);
    }

    ref_runner.engine().set_nam_parallel(nullptr, false, 0U);
    std::vector<float> ref(total);
    for (std::size_t pos = 0, bi = 0; pos < total; ++bi) {
        const std::uint32_t n = block_sizes[bi % std::size(block_sizes)];
        ref_runner.engine().process(input.data() + pos, ref.data() + pos, n);
        pos += n;
    }

    ParallelService service;
    if (!service.start(0, 0)) {
        check(false, "流水线混合块：ParallelService 启动失败");
        return;
    }
    par_runner.engine().set_nam_parallel(&service, true, 9U);
    if (!par_runner.engine().parallel_active()) {
        service.stop();
        check(false, "流水线混合块：parallel_active 未生效");
        return;
    }
    std::vector<float> out(total, 0.0F);
    for (std::size_t pos = 0, bi = 0; pos < total; ++bi) {
        const std::uint32_t n = block_sizes[bi % std::size(block_sizes)];
        par_runner.engine().process(input.data() + pos, out.data() + pos, n);
        pos += n;
    }
    par_runner.engine().set_nam_parallel(nullptr, false, 0U);
    service.stop();

    bool ok = true;
    bool signal = false;
    for (std::size_t t = 0; t < total; ++t) {
        const float want = t < cap ? 0.0F : ref[t - cap];
        if (out[t] != want) ok = false;
        if (std::fabs(want) > 1e-5F) signal = true;
    }
    check(ok && signal,
          "流水线混合块：换 block 大小先 drain/fallback，无竞态且保持 +1 block 输出");

    // 直接 stop service 时在途 tail 必须完成；随后 drain 有界返回且上一块输出可取回。
    ModelRunner stop_runner;
    if (!stop_runner.init("weights/a2full.namb", cap)) {
        check(false, "ParallelService stop：Engine 加载失败");
        return;
    }
    ParallelService s2;
    if (!s2.start(0, 0)) {
        check(false, "ParallelService stop：启动失败");
        return;
    }
    stop_runner.engine().set_nam_parallel(&s2, true, 9U);
    std::vector<float> first(cap, 0.0F);
    stop_runner.engine().process(input.data(), first.data(), cap); // 提交 tail，结果尚未交付
    s2.stop();                                                      // worker 处理完队列再退出
    stop_runner.engine().nam_parallel_drain();                      // 不得永久自旋
    std::vector<float> next(17, 0.0F);
    stop_runner.engine().process(input.data() + cap, next.data(), 17);
    bool ok2 = true;
    for (std::size_t i = 0; i < 17; ++i)
        if (next[i] != ref[i]) ok2 = false;
    stop_runner.engine().set_nam_parallel(nullptr, false, 0U);
    check(ok2, "ParallelService::stop：drain 有界完成且上一块 tail 输出未丢失");
}

void test_reinit_failure_safety() {
    std::vector<std::byte> model;
    if (!read_bytes(root_dir() + "/weights/a2full.namb", &model)) {
        check(false, "重初始化失败：读取模型");
        return;
    }
    constexpr std::uint32_t cap = 64U;
    std::vector<float> in(cap), out(cap), ref(cap);
    for (std::size_t i = 0; i < cap; ++i) {
        const float t = static_cast<float>(i) / 48000.0F;
        in[i] = 0.3F * std::sin(2.0F * 3.14159265F * 220.0F * t);
    }
    bool signal = false;

    std::vector<std::byte> mem(Full::arena_bytes(cap) + 1U, std::byte{0});
    std::vector<std::byte> tiny(64U, std::byte{0});
    Full m;
    const bool ok1 = m.init(std::span<std::byte>(mem).subspan(1U), cap) &&
                     m.load_namb(model.data(), model.size());
    m.reset();
    m.process(in.data(), ref.data(), cap);
    for (float v : ref) signal = signal || std::fabs(v) > 1e-5F;
    const bool bad = m.init(tiny, cap); // 失败后不得留下 loaded_=true + 空指针
    std::fill(out.begin(), out.end(), 7.0F);
    m.process(in.data(), out.data(), cap);
    bool zeros = true;
    for (float v : out) zeros = zeros && (v == 0.0F);
    m.reset();
    m.prewarm();
    (void)m.load_weights(nullptr, 0U, false);
    std::vector<float> again(cap, 0.0F);
    const bool reok = m.init(std::span<std::byte>(mem).subspan(1U), cap) &&
                      m.load_namb(model.data(), model.size());
    if (reok) {
        m.reset();
        m.process(in.data(), again.data(), cap);
    }
    check(ok1 && !bad, "重初始化失败：Model 容量不足返回 false");
    check(zeros && signal, "重初始化失败：Model process/reset/prewarm 安全不崩");
    check(reok && std::memcmp(ref.data(), again.data(), cap * sizeof(float)) == 0,
          "重初始化失败：Model 以有效 arena 再次初始化恢复正常");

    // Engine：正常初始化/处理 → 小 arena 重初始化失败 → process 安全输出静音 → 再初始化恢复。
    std::vector<std::byte> emem(Engine::arena_bytes(cap) + 1U, std::byte{0});
    Engine e;
    const bool e1 = e.init(std::span<std::byte>(emem).subspan(1U), cap) &&
                    e.load_namb(model.data(), model.size());
    e.set_nam_parallel(nullptr, false, 0U);
    std::vector<float> eref(cap, 0.0F), eout(cap, 0.0F);
    e.process(in.data(), eref.data(), cap);
    const bool ebad = e.init(tiny, cap);
    std::fill(eout.begin(), eout.end(), 9.0F);
    e.process(in.data(), eout.data(), cap);
    bool ezeros = true;
    for (float v : eout) ezeros = ezeros && (v == 0.0F);
    e.reset();
    e.prewarm();
    (void)e.set_precision(Precision::f32);
    e.nam_parallel_drain();
    std::vector<std::byte> near(Engine::arena_bytes(cap) - 64U, std::byte{0});
    const bool enear = e.init(near, cap);
    e.process(in.data(), eout.data(), cap);
    bool nzeros = true;
    for (float v : eout) nzeros = nzeros && (v == 0.0F);
    const bool e2 = e.init(std::span<std::byte>(emem).subspan(1U), cap) &&
                    e.load_namb(model.data(), model.size());
    std::vector<float> eagain(cap, 0.0F);
    if (e2) e.process(in.data(), eagain.data(), cap);
    check(e1 && !ebad && !enear, "重初始化失败：Engine 容量不足返回 false");
    check(ezeros && nzeros, "重初始化失败：Engine process/reset/prewarm/precision 安全不崩");
    check(e2 && std::memcmp(eref.data(), eagain.data(), cap * sizeof(float)) == 0,
          "重初始化失败：Engine 以有效 arena 再次初始化恢复正常");
}

void test_isolated_c_api() {
    // 隔离 C API：nam_a2_helion_full_* / nam_a2_helion_lite_* 冒烟 + 对官方 golden。
    std::vector<std::byte> model;
    std::vector<float> in, golden;
    if (!read_bytes(root_dir() + "/weights/a2full.namb", &model) ||
        !read_f32(root_dir() + "/test/golden_input.raw", &in) ||
        !read_f32(root_dir() + "/test/golden_a2full_output.raw", &golden)) {
        check(false, "隔离 C API：读取 A2-Full 夹具");
        return;
    }
    namb_model_t m{};
    const bool parsed = namb_parse(model.data(), model.size(), &m) == NAMB_OK;
    if (!parsed) {
        check(false, "隔离 C API：解析 A2-Full");
        return;
    }
    static nam_a2_helion_full_weights_t fw;
    static nam_a2_helion_full_state_t fs;
    static nam_a2_helion_full_t fi;
    const int full_n = static_cast<int>(m.weight_count);
    const bool reject = nam_a2_helion_full_load_weights(&fw, m.weights, full_n - 1) == -1;
    const bool loadw = nam_a2_helion_full_load_weights(&fw, m.weights, full_n) == 0;
    nam_a2_helion_full_init(&fi, &fw, &fs);
    nam_a2_helion_full_prewarm(&fi);
    std::vector<float> out(64U);
    const float* ip[1] = {in.data()};
    float* op[1] = {out.data()};
    nam_a2_helion_full_process(&fi, ip, op, 64);
    bool full_ok = true;
    for (std::size_t i = 0; i < 64U; ++i)
        full_ok = full_ok && std::isfinite(out[i]) &&
                  std::fabs(out[i] - golden[i]) <= 1e-5F;

    std::vector<std::byte> lmodel;
    std::vector<float> lgolden;
    if (!read_bytes(root_dir() + "/weights/a2lite.namb", &lmodel) ||
        !read_f32(root_dir() + "/test/golden_a2lite_output.raw", &lgolden)) {
        check(false, "隔离 C API：读取 A2-Lite 夹具");
        return;
    }
    namb_model_t lm{};
    const bool lparsed = namb_parse(lmodel.data(), lmodel.size(), &lm) == NAMB_OK;
    static nam_a2_helion_lite_weights_t lw;
    static nam_a2_helion_lite_state_t ls;
    static nam_a2_helion_lite_t li;
    const int lite_n = static_cast<int>(lm.weight_count);
    const bool lload =
        lparsed && nam_a2_helion_lite_load_weights(&lw, lm.weights, lite_n) == 0;
    nam_a2_helion_lite_init(&li, &lw, &ls);
    nam_a2_helion_lite_prewarm(&li);
    std::vector<float> lout(64U);
    const float* lip[1] = {in.data()};
    float* lop[1] = {lout.data()};
    nam_a2_helion_lite_process(&li, lip, lop, 64);
    bool lite_ok = true;
    for (std::size_t i = 0; i < 64U; ++i)
        lite_ok = lite_ok && std::isfinite(lout[i]) &&
                  std::fabs(lout[i] - lgolden[i]) <= 1e-5F;
    check(reject && loadw && full_ok, "隔离 C API：A2-Full 权重校验/初始化/前 64 帧对 golden");
    check(lload && lite_ok, "隔离 C API：A2-Lite 权重校验/初始化/前 64 帧对 golden");
}

// ---------------------------------------------------------------- INT16 混合精度

void test_int16() {
    if (!FullInt16::available()) {
        ModelRunner r;
        const bool loaded = r.init("weights/a2full.namb", 64U);
        if (loaded) {
            const bool switched = r.engine().set_precision(Precision::int16);
            check(!switched && r.engine().precision() == Precision::f32,
                  "INT16：非 ARMv7 NEON 构建拒绝切档并保持 f32");
        }
        return;
    }
    ModelRunner r;
    const bool loaded = r.init("weights/a2full.namb", 64U);
    check(loaded, "INT16：加载 A2-Full");
    if (!loaded) return;

    constexpr std::size_t block = 64U;
    constexpr std::size_t blocks = 16U;
    std::vector<float> input(blocks * block);
    for (std::size_t i = 0; i < input.size(); ++i) {
        const float t = static_cast<float>(i) / 48000.0F;
        input[i] = 0.22F * std::sin(2.0F * 3.14159265F * 220.0F * t) +
                   0.08F * std::sin(2.0F * 3.14159265F * 1330.0F * t);
    }
    std::vector<float> f32_out(blocks * block);
    for (std::size_t b = 0; b < blocks; ++b)
        r.engine().process(input.data() + b * block, f32_out.data() + b * block, block);

    check(r.engine().set_precision(Precision::int16), "INT16：切到 int16 成功");
    check(r.engine().precision() == Precision::int16, "INT16：档位报告 int16");
    std::vector<float> i16_out(blocks * block);
    for (std::size_t b = 0; b < blocks; ++b)
        r.engine().process(input.data() + b * block, i16_out.data() + b * block, block);
    double err = 0.0, sig = 0.0, peak = 0.0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        const double d = static_cast<double>(i16_out[i]) - f32_out[i];
        err += d * d;
        sig += static_cast<double>(f32_out[i]) * f32_out[i];
        peak = std::max(peak, std::fabs(d));
    }
    const double esr = 10.0 * std::log10((err + 1e-300) / (sig + 1e-300));
    std::printf("    INT16 vs FP32: peak %.3e FS, ESR %.1f dB\n", peak, esr);
    check(peak <= 0.001 && std::isfinite(peak), "INT16：对 FP32 峰值误差 <= 0.001 FS");
    check(r.engine().saturation_blocks() == 0U, "INT16：常规信号无削顶");

    // 精度往返：切回 f32 + 重新加载，与首次 FP32 逐位一致。
    const bool back = r.engine().set_precision(Precision::f32);
    std::vector<std::byte> model;
    const bool reload = read_bytes(root_dir() + "/weights/a2full.namb", &model) &&
                        r.engine().load_namb(model.data(), model.size());
    std::vector<float> f32_again(blocks * block);
    if (back && reload) {
        for (std::size_t b = 0; b < blocks; ++b)
            r.engine().process(input.data() + b * block, f32_again.data() + b * block, block);
    }
    check(back && reload &&
              std::memcmp(f32_out.data(), f32_again.data(), f32_out.size() * sizeof(float)) == 0,
          "INT16：往返 f32 后输出与首次 FP32 逐位一致");

    // INT16 层流水线：输出 = 单核 int16 延迟一个 block（逐位）。
    ModelRunner ref_runner, par_runner;
    const bool both = ref_runner.init("weights/a2full.namb", 64U) &&
                      par_runner.init("weights/a2full.namb", 64U);
    check(both, "INT16 流水线：加载两个实例");
    if (!both) return;
    if (!ref_runner.engine().set_precision(Precision::int16) ||
        !par_runner.engine().set_precision(Precision::int16)) {
        check(false, "INT16 流水线：两个实例切档");
        return;
    }
    ParallelService service;
    if (!service.start(0, 0)) {
        check(false, "INT16 流水线：ParallelService 启动");
        return;
    }
    bool all_ok = true;
    for (std::uint32_t split : {1U, 9U, 22U}) {
        ref_runner.engine().reset();
        par_runner.engine().set_nam_parallel(nullptr, false, 0U);
        par_runner.engine().reset();
        par_runner.engine().set_nam_parallel(&service, true, split);
        if (!par_runner.engine().parallel_active()) {
            all_ok = false;
            break;
        }
        std::vector<float> out_ref(blocks * block), out_par(blocks * block);
        for (std::size_t b = 0; b < blocks; ++b) {
            ref_runner.engine().process(input.data() + b * block, out_ref.data() + b * block, block);
            par_runner.engine().process(input.data() + b * block, out_par.data() + b * block, block);
        }
        par_runner.engine().set_nam_parallel(nullptr, false, 0U);
        for (std::size_t i = 0; i < block; ++i)
            if (out_par[i] != 0.0F) all_ok = false;
        for (std::size_t b = 1; b < blocks; ++b)
            if (std::memcmp(out_par.data() + b * block, out_ref.data() + (b - 1U) * block,
                            block * sizeof(float)) != 0)
                all_ok = false;
    }
    service.stop();
    check(all_ok, "INT16 流水线：split=1/9/22 输出 = 单核 int16 延迟 1 block（逐位）");

    // 削顶统计：把输入推到定标余量之外。
    (void)r.engine().set_precision(Precision::int16);
    r.engine().reset_saturation();
    std::vector<float> loud(block * 4U, 4.0F);
    std::vector<float> sink(block);
    for (int i = 0; i < 4; ++i) r.engine().process(loud.data() + i * block, sink.data(), block);
    check(r.engine().saturation_blocks() > 0U && r.engine().int16_supported(),
          "INT16：过载输入触发削顶统计");
    r.engine().reset_saturation();
    check(r.engine().saturation_blocks() == 0U, "INT16：reset_saturation 清零");

    // Lite 不支持切换。
    ModelRunner lite;
    const bool lite_loaded = lite.init("weights/a2lite.namb", 64U);
    if (lite_loaded) {
        const bool rejected = !lite.engine().set_precision(Precision::int16) &&
                              lite.engine().precision() == Precision::f32;
        check(rejected, "INT16：A2-Lite 拒绝 int16 并保持 f32");
    }
}

void test_int16_bounds_guard() {
#if NAM_A2_HELION_NEON && defined(__arm__)
    if (!FullInt16::available()) return;
    std::vector<std::byte> model;
    if (!read_bytes(root_dir() + "/weights/a2full.namb", &model)) {
        check(false, "FullInt16 边界：读取模型");
        return;
    }
    constexpr std::uint32_t cap = 64U;
    std::vector<std::byte> fp_mem(Full::arena_bytes(cap) + 1U, std::byte{0});
    Full fp;
    if (!fp.init(std::span<std::byte>(fp_mem).subspan(1U), cap) ||
        !fp.load_namb(model.data(), model.size())) {
        check(false, "FullInt16 边界：FP32 模型初始化");
        return;
    }
    FullInt16 q(fp);
    std::vector<std::byte> q_mem(FullInt16::arena_bytes(cap) + 1U, std::byte{0});
    if (!q.allocate(std::span<std::byte>(q_mem).subspan(1U)) || !q.prepare()) {
        check(false, "FullInt16 边界：allocate/prepare");
        return;
    }
    std::vector<float> in(200U);
    for (std::size_t i = 0; i < in.size(); ++i)
        in[i] = 0.3F * std::sin(0.02F * static_cast<float>(i));

    std::vector<float> ref(cap);
    q.reset();
    q.process(in.data(), ref.data(), cap);

    // n > max_frames：截断到 cap，输出与 n=cap 逐位一致，guard 不被写。
    std::vector<float> out(200U, 3.0F);
    q.reset();
    q.process(in.data(), out.data(), 200U);
    bool same = std::memcmp(ref.data(), out.data(), cap * sizeof(float)) == 0;
    bool guard = true;
    for (std::size_t i = cap; i < out.size(); ++i)
        if (out[i] != 3.0F) guard = false;
    check(same && guard, "FullInt16::process 截断 n>max_frames 且不越界写输出/arena");

    // in == nullptr：输出静音，guard 保持。
    std::fill(out.begin(), out.end(), 3.0F);
    q.reset();
    q.process(nullptr, out.data(), cap);
    bool zeros = true;
    for (std::size_t i = 0; i < cap; ++i)
        if (out[i] != 0.0F) zeros = false;
    guard = true;
    for (std::size_t i = cap; i < out.size(); ++i)
        if (out[i] != 3.0F) guard = false;
    check(zeros && guard, "FullInt16::process 空输入安全输出静音");

    // out == nullptr：安全返回。
    q.process(in.data(), nullptr, cap);
    check(true, "FullInt16::process 空输出指针安全返回");

    // !ready：零填充 n 样本且不越界写 guard。
    q.invalidate();
    std::vector<float> big(256U, 5.0F);
    q.process(in.data(), big.data(), 200U);
    bool allzero = true;
    for (std::size_t i = 0; i < 200U; ++i)
        if (big[i] != 0.0F) allzero = false;
    guard = true;
    for (std::size_t i = 200U; i < big.size(); ++i)
        if (big[i] != 5.0F) guard = false;
    check(allzero && guard, "FullInt16::process 未 ready 时零填充且不越界");

    // allocate 失败：对象安全，process 输出静音。
    FullInt16 q2(fp);
    std::vector<std::byte> tiny(32U, std::byte{0});
    const bool afail = !q2.allocate(std::span<std::byte>(tiny));
    std::vector<float> o(200U, 3.0F);
    q2.process(in.data(), o.data(), cap);
    bool z2 = true;
    for (std::size_t i = 0; i < cap; ++i)
        if (o[i] != 0.0F) z2 = false;
    guard = true;
    for (std::size_t i = cap; i < o.size(); ++i)
        if (o[i] != 3.0F) guard = false;
    check(afail && z2 && guard, "FullInt16::allocate 失败后对象安全");
#endif
}

// ---------------------------------------------------------------- CLI（供标量/NEON 对比脚本）

int run_emit(int argc, char** argv, bool int16) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s %s model.namb in.raw out.raw [block]\n", argv[0], argv[1]);
        return 2;
    }
    const std::uint32_t block = argc >= 6 ? static_cast<std::uint32_t>(std::strtoul(argv[5], nullptr, 10)) : 64U;
    std::vector<std::byte> model;
    std::vector<float> in;
    if (!read_bytes(argv[2], &model) || !read_f32(argv[3], &in)) return 1;
    const std::uint32_t cap = std::max<std::uint32_t>(block, 64U);
    std::vector<std::byte> mem(Engine::arena_bytes(cap), std::byte{0});
    Engine e;
    if (!e.init(mem, cap) || !e.load_namb(model.data(), model.size())) return 1;
    if (int16) {
        if (!e.set_precision(Precision::int16)) return 1;
    }
    std::vector<float> out(in.size(), 0.0F);
    for (std::size_t pos = 0; pos < in.size(); pos += block) {
        const std::size_t n = std::min<std::size_t>(block, in.size() - pos);
        e.process(in.data() + pos, out.data() + pos, n);
    }
    return write_f32(argv[4], out) ? 0 : 1;
}

int run_all() {
    std::printf("== helion-a7 golden ==\n");
    test_golden("weights/a2full.namb", "test/golden_a2full_output.raw", "A2-Full");
    test_golden("weights/a2lite.namb", "test/golden_a2lite_output.raw", "A2-Lite");

    std::printf("== helion-a7 混合块/原地 ==\n");
    test_mixed_blocks("weights/a2full.namb", "A2-Full");
    test_mixed_blocks("weights/a2lite.namb", "A2-Lite");

    std::printf("== helion-a7 精度（对照上游参考模型）==\n");
    test_accuracy_vs_reference("weights/a2full.namb", 8, "A2-Full");
    test_accuracy_vs_reference("weights/a2lite.namb", 3, "A2-Lite");
    test_random_accuracy<kFullChannels>("A2-Full 随机权重");
    test_random_accuracy<kLiteChannels>("A2-Lite 随机权重");

    std::printf("== helion-a7 层流水线 ==\n");
    test_pipeline_f32();
    test_split_single_thread();
    test_parallel_service_safety();
    test_pipeline_mixed_blocks();

    std::printf("== helion-a7 生命周期/隔离 C API ==\n");
    test_reinit_failure_safety();
    test_isolated_c_api();

    std::printf("== helion-a7 INT16 混合精度 ==\n");
    test_int16();
    test_int16_bounds_guard();

    std::printf("helion_a7_tests: %s (%d failures)\n", g_fails == 0 ? "PASS" : "FAIL", g_fails);
    return g_fails == 0 ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--emit") == 0) return run_emit(argc, argv, false);
    if (argc >= 2 && std::strcmp(argv[1], "--emit-int16") == 0) return run_emit(argc, argv, true);
    if (argc >= 2 && std::strcmp(argv[1], "--pipeline-mixed") == 0) {
        test_parallel_service_safety();
        test_pipeline_mixed_blocks();
        std::printf("helion_a7_tests[--pipeline-mixed]: %s (%d failures)\n",
                    g_fails == 0 ? "PASS" : "FAIL", g_fails);
        return g_fails == 0 ? 0 : 1;
    }
    return run_all();
}
