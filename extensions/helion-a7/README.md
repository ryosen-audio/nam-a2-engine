# extensions/helion-a7 — Helion A7 优化后端（可选扩展）

本目录把 Helion 的 NAM A2 优化迁入 `nam-a2-engine`，作为**隔离扩展**存在：

- 不修改、不替换官方 `engines/simd`、`engines/cortex-a76`、`engines/cortex-m7`
  的源码、C API 或测试；
- 根 `CMakeLists.txt` 只增加一个默认 `OFF` 的开关 `NAM_A2_HELION_A7`；
- 扩展 C API 使用**明确隔离的命名/头文件**：`include/nam_a2_helion_full.h`、
  `include/nam_a2_helion_lite.h`，符号/类型/宏统一为 `nam_a2_helion_*` /
  `NAM_A2_HELION_*`（扩展自有 API 版本 1、自有不透明布局），不冒充官方
  `nam_a2full_*` / `nam_a2lite_*` ABI，避免与 `engines/*` 混链冲突；
- 上游 `test/accuracy/accuracy.c` 通过 `test/compat/` 的**测试专用**名称映射
  shim 编译到上述隔离 API，不修改上游测试，也不把 shim 放进公共头/安装目录；
- INT16 混合精度与层流水线通过明确的 C++20 扩展 API `include/nam_a2_helion.hpp`
  提供，不污染官方接口。

来源与许可：代码迁自 [Helion](https://github.com/ryosen-audio/helion)
（MPL-2.0，Copyright (c) 2026 PP Kun (PPKunOfficial)）。本目录整体按 MPL-2.0
发布，见 `LICENSE` / `NOTICE`；仓库其余上游文件仍为 MIT（根 `LICENSE`）。
本目录所有源码、头文件、CMake 与脚本文件均带 `SPDX-License-Identifier:
MPL-2.0` 与来源/归属说明（C API 头文件另注明 API 风格参考上游 MIT 官方头，
Copyright (c) 2026 TONE3000；测试 compat shim 注明上游 accuracy.c 的 MIT 归属）。

## 迁入的优化

| 优化 | 位置 | 说明 |
|---|---|---|
| A2-Full / A2-Lite f32 标量参考路径、环形历史与 head 布局 | `src/model.cpp`、`src/nam_a2_helion_detail.hpp` | 与官方参考模型对拍；同时作为 NEON 后端的 golden 参考 |
| ARMv7 Cortex-A7 手写 NEON/A32 汇编 | `src/neon_armv7.cpp` | Full：4 帧 × 8 输出、输入/权重双缓冲、大 dilation 预取；Lite：8 帧权重复用（4 帧尾核）、lane `vmla`；`__arm__ && __ARM_NEON` 下启用 |
| INT16 混合精度（A2-Full） | `src/neon_armv7.cpp` (`FullInt16`) | 内置 6400 帧探针逐层定标、`vmlal.s16` 卷积、FP32 bias/mixin/LeakyReLU/residual/head、削顶统计（`saturation_blocks` / `peak_ratio`） |
| prefix/tail 层流水线（+1 block 语义，可关闭） | `Engine` (`src/engine.cpp`)、`parallel.cpp` | 双缓冲 `boundary`/`head_partial`/`dry`/`out`；f32 与 int16 共用；`ParallelService` 可选（无 pthread 构建为 stub）；`split` 1..22，默认 9 |
| AArch64 NEON intrinsics 路径 | `src/neon_aarch64.cpp` | 非 ARMv7 的 AArch64 构建可用（不在本机 qemu-arm 覆盖范围） |

### 留在 Helion 侧 / 未迁入项

- Helion 的 `Arena`/`helion::rt`/minilib 与 `namb.hpp` 依赖：已替换为自包含的
  span `Workspace` 和编译器 builtin（freestanding 友好）；上游 `namb_reader` 负责
  `.namb` 解析。
- Helion 的 `HELION_NAM_PROFILE` / `HELION_MEASURE_HOOKS` 测量采样器未迁入
  （`helion-nam-layer-ab` 等依赖 Helion 运行时的测量工具仍留 Helion 侧）。
- Helion 的 `helion_slot_*` 引擎槽位、`effects/nam` 干声延迟、配置/命令行接线
  留在 Helion 侧；本目录只提供可被其适配的核心与可测试 API。
- 实际 RK3506 实时调度、`SCHED_FIFO`/绑核收益、P99/超期统计只能在 RK3506 真机
  验证；QEMU 只验证功能与数值，不代表 A7 时序。

## 接口

### 1. 隔离 C API（f32，零堆分配）

`include/nam_a2_helion_full.h` / `include/nam_a2_helion_lite.h`：

```c
nam_a2_helion_full_weights_t weights;  /* 原始权重流（init 时打包进 state arena） */
nam_a2_helion_full_t         inst;
nam_a2_helion_full_state_t   state;    /* 约 343 KB @ NAM_A2_HELION_FULL_MAX_BUFFER_SIZE=64 */

nam_a2_helion_full_load_weights(&weights, w, n);
nam_a2_helion_full_init(&inst, &weights, &state);
nam_a2_helion_full_prewarm(&inst);
const float* in[1] = {input};
float* out[1] = {output};
nam_a2_helion_full_process(&inst, in, out, frames);
```

- **不冒充官方 ABI**：官方 `nam_a2full_*`/`nam_a2lite_*` 的 API 版本 2、结构体
  布局与函数集和这里不同；本扩展使用上述独立前缀、`NAM_A2_HELION_*` 常量与
  自有布局，不能与 `engines/{simd,cortex-a76,cortex-m7}` 的头/目标文件混用。
- 已提供接口与官方 f32 引擎的非 SIMD 子集一致：`load_weights`、`init`、
  `set_weights`、`reset`、`prewarm`、`process`。语义：`reset` 只清状态、
  `prewarm` 单独跑 6347 个静音样本、`set_weights` 后需 `reset` + `prewarm`、
  `process` 允许 input/output 同缓冲。
- **明确缺失**：不提供 `prewarm_constant`（不定义 `HAS_PREWARM_CONSTANT`）与
  内建/烘焙权重接口；INT16 与流水线只在 C++ 扩展 API 中提供。
- 结构体尺寸由 `NAM_A2_HELION_*_MAX_BUFFER_SIZE`（默认 64）在头文件里用宏算出，
  `src/c_api.cpp` 用 `static_assert` 与 C++ `arena_bytes` 逐项校验。
- 上游 `test/accuracy/accuracy.c` 通过 `test/compat/nam_a2full.h` /
  `nam_a2lite.h` 测试专用 shim 映射到本 API（仅用于对拍，不属于公共 ABI）。

### 2. C++ 扩展 API（`include/nam_a2_helion.hpp`）

命名空间 `nam_a2::helion`：

- `Model<8>` / `Model<3>`（别名 `Full` / `Lite`）：`init(span, max_frames)`、
  `load_namb`、`load_weights`、`reset`、`clear_state`、`prewarm`、`process`、
  `process_prefix` / `process_tail` / `process_split`。
- `FullInt16`：`allocate`、`prepare`、`reset`、`invalidate`、`ready`、`process`、
  `process_prefix` / `process_tail`、`saturation_blocks`、`peak_ratio`。
- `ParallelService` + `ParallelJob`：可选 POSIX 工作线程；没有 pthread 或
  `-DNAM_A2_HELION_FREESTANDING` 时编译为 stub，`active()` 恒 false。
- `Engine`：Full/Lite 自动识别、f32/int16 切档、+1 block 流水线双缓冲、
  `set_nam_parallel(service, enabled, split)` / `parallel_active()` /
  `nam_parallel_drain()`。语义与 Helion 的 `NamA2` 一致：
  - 开启流水线时输出 = 单核输出延迟 1 block（第一块输出静音填充）；
  - 等长 `n == max_frames` block 走双缓冲 worker 并发路径；
  - 若已有在途/待交付 tail 后传入 `n != max_frames`：先完整 drain 在途
    tail，把上一块输出放入内部 `pending_out_` 环形队列，再以单核处理当前输入
    并保持 `max_frames` 样本延迟（+1 block），不与 worker 并发访问
    `layers_`/`head_`，也不丢上一块输出；之后直到 `reset/set_nam_parallel`
    前保持该安全延迟路径；
  - A2-Lite、无服务、无 pthread 自动回落单核；
  - `set_precision(Precision::int16)` 仅 A2-Full + ARMv7 NEON 可用，失败保持原档位；
  - `ParallelService::stop()` 会先执行完队列中已提交任务并写回 `done` 再退出，
    避免 `nam_parallel_drain()` 永久自旋；`start(core, ...)` 拒绝超出
    `CPU_SETSIZE`/不在当前允许掩码内的 core。
- `Model::init` / `Engine::init` / `FullInt16::allocate` 失败时清空存储指针并
  回到可安全调用的空状态（`process` 输出静音、`reset/prewarm/set_precision`
  不崩）；之后可用足够 arena 再次初始化。`FullInt16::process` 与 f32 一样
  处理空指针并按 `max_frames` 截断 `n`。

## 构建与测试

### 宿主机（x86-64 / AArch64，标量或 AArch64 NEON）

```sh
cmake -S . -B build-helion -G Ninja -DNAM_A2_HELION_A7=ON
cmake --build build-helion
ctest --test-dir build-helion -R helion_a7 --output-on-failure
# 或直接跑：
./build-helion/extensions/helion-a7/nam_a2_helion_tests
```

测试内容（`test/helion_a7_tests.cpp`，自包含，不依赖 Helion 运行时）：

- 官方 `test/golden_input.raw` + `weights/a2full.namb` / `a2lite.namb` 对
  `test/golden_a2full_output.raw` / `golden_a2lite_output.raw` 的黑盒对拍；
- 混合 block 大小、原地处理、guard 边界；
- 对照官方 `reference/a2_reference.c`（双精度）与
  `test/accuracy/a2_reference_f32.c` 的缩短版 accuracy 判据（ESR +12 dB /
  peak error ×4 的相对 float32 裕度，block 1/7/16/48/64/varying）；
- 层流水线 f32：split=1/9/22 与单核延迟 1 block 逐位一致；关闭/未 attach 与
  单核逐位一致；Lite 自动回落；`process_split` 单线程逐位一致（cap=128/n=128）；
- 流水线混合 block 安全：`process(64)` 后换 17/23/64/5/31/1/13 等 block 尺寸，
  输出与单核参考延迟 64 样本逐位一致（无竞态、不丢上一块输出）；直接
  `ParallelService::stop()` 后在途 tail 完成、drain 有界返回且 pending 输出可取回；
  `start` 非法 core 被拒绝；stop 前入队任务全部执行并写回 done；
- 生命周期失败安全：`Model`/`Engine` 正常 init/load 后以小 arena 重初始化失败，
  `process/reset/prewarm` 安全输出静音且不崩，再以有效 arena 初始化恢复正常；
- 隔离 C API 冒烟：`nam_a2_helion_full_*` / `nam_a2_helion_lite_*` 权重校验、
  init/prewarm/process 前 64 帧对官方 golden；
- INT16（仅 ARMv7 NEON）：与 FP32 峰值误差 ≤0.001 FS、常规信号无削顶、
  f32→int16→f32 往返逐位一致、INT16 流水线 split=1/9/22 逐位一致、过载削顶
  统计与清零、Lite 拒绝切档；`FullInt16::process` 的 `n>max_frames` 截断/guard、
  空 in/out、未 ready 零填充与 allocate 失败安全；非 NEON 构建验证拒绝切档；
- `nam_a2_helion_accuracy` 是上游 `test/accuracy/accuracy.c` 经
  `test/compat` 名称映射 shim 与本后端的编译接线（默认只构建、不注册 CTest；
  完整 20 captures × 1..64 block 的 `check-all` 在本机 x86 标量路径上非常慢，
  需要显式加 `-DNAM_A2_HELION_A7_FULL_ACCURACY_TEST=ON` 才注册为 CTest；
  判据本身由上面的缩短版测试覆盖，含真实权重与随机权重）。

### ARMv7 NEON + QEMU（功能/数值验证）

本机使用 Buildroot 的 ARMv7 musl sysroot + clang + lld（与 Helion 工具链
相同，未新引入依赖）；也可换成任意 ARMv7 hard-float 工具链：

```sh
SYSROOT=$HOME/Projects/helion-buildroot/buildroot-2026.08.2/output/host/arm-buildroot-linux-musleabihf/sysroot
GCCDIR=$HOME/Projects/helion-buildroot/buildroot-2026.08.2/output/host/lib/gcc/arm-buildroot-linux-musleabihf/15.3.0
FLAGS="-mcpu=cortex-a7 -mfpu=neon-vfpv4 -mfloat-abi=hard --sysroot=$SYSROOT --gcc-install-dir=$GCCDIR"
cmake -S . -B build-helion-arm -G Ninja -DNAM_A2_HELION_A7=ON \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=arm \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_C_COMPILER_TARGET=arm-linux-musleabihf \
  -DCMAKE_CXX_COMPILER_TARGET=arm-linux-musleabihf \
  -DCMAKE_C_FLAGS="$FLAGS" -DCMAKE_CXX_FLAGS="$FLAGS" \
  -DCMAKE_EXE_LINKER_FLAGS="-fuse-ld=lld -static" \
  -DCMAKE_CROSSCOMPILING_EMULATOR="qemu-arm -cpu cortex-a7"
cmake --build build-helion-arm
qemu-arm -cpu cortex-a7 ./build-helion-arm/extensions/helion-a7/nam_a2_helion_tests
```

也可用 `extensions/helion-a7/test/run-armv7-qemu.sh` 一键完成交叉构建与 QEMU
验证（需要上述环境变量或默认路径存在；约 2–3 分钟）：NEON 与
`-DNAM_A2_HELION_SCALAR=1` 两个构建都运行**完整自检断言**，随后导出 golden
输入输出做严格比较——检查文件长度一致/非空/有限值，要求 NEON vs scalar、
NEON vs golden、scalar vs golden 均满足 `max_abs <= 1e-5` 且 `ESR <= -120 dB`
（Full NEON vs scalar 并非逐位；Lite 实测逐位但仍按同一阈值断言），任一失败
Python 以非零退出，脚本不会打印 PASS。

并发回归可用 TSAN 单独跑（无需改默认构建）：

```sh
cmake -S . -B build-helion-tsan -G Ninja -DNAM_A2_HELION_A7=ON \
  -DCMAKE_CXX_FLAGS="-fsanitize=thread -fno-omit-frame-pointer" \
  -DCMAKE_EXE_LINKER_FLAGS="-fsanitize=thread"
cmake --build build-helion-tsan --target nam_a2_helion_tests
TSAN_OPTIONS=halt_on_error=1 ./build-helion-tsan/extensions/helion-a7/nam_a2_helion_tests --pipeline-mixed
```

### 标量 / NEON 等价性

NEON 路径与标量路径共用同一份 `A2Weights` 打包、环形布局与 head/residual
顺序，逐层累加顺序也保持一致的 `k -> j -> i`（NEON 手写内核中 Full 4 帧 ×
8 输出共用权重，Lite 8 帧复用权重；INT16 后端仅在 NEON 路径存在）。验证方式：

1. ARMv7 上分别构建普通版与 `-DNAM_A2_HELION_SCALAR=1`（禁用 `NAM_A2_HELION_NEON`，
   走 `layer_scalar`/`head_scalar`），用
   `nam_a2_helion_tests --emit weights/a2full.namb test/golden_input.raw out.raw 64`
   导出同一输入输出，比较两者与官方 golden 的 ESR / max abs。
2. 标量/NEON 两条路径都运行完整自检（golden / 缩短版 accuracy / 流水线 /
   生命周期 / C API）并通过；`run-armv7-qemu.sh` 对两者输出按明确
   `max_abs <= 1e-5`、`ESR <= -120 dB` 阈值断言并失败退出。
3. AArch64 NEON 路径（`src/neon_aarch64.cpp`）只做编译检查，未在本机运行；
   需在 AArch64 主机或 CI 上跑同一测试。

## 与上游同步的工作流

本分支 `helion` 从 `upstream/main`（tone-3000/nam-a2-engine）拉出。上游更新时：

```sh
git fetch upstream
git checkout helion
git merge upstream/main        # 或 git rebase upstream/main
cmake -S . -B build-helion -G Ninja -DNAM_A2_HELION_A7=ON
cmake --build build-helion
ctest --test-dir build-helion -R helion_a7 --output-on-failure
```

扩展只新增 `extensions/helion-a7/`、根 `CMakeLists.txt` 末尾一个 `OFF` 选项块、
`NOTICE` 一段与根 `LICENSE` 无关的说明；上游官方目录零改动。
`-DNAM_A2_HELION_FREESTANDING=ON` 时扩展关闭 POSIX/pthread 服务且不链接
`Threads::Threads`（线程 stub、流水线回落单核）。若上游修改了
`test/accuracy/accuracy.c` / `reference/a2_reference.c` 的接口，只需同步
`extensions/helion-a7/CMakeLists.txt` 的测试源路径；官方内核不需要重写。
