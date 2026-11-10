# Grafio

Grafio 是一个面向 GPU 驱动存储访问实验的 CUDA/C++ 项目。它在 BaM 的页面缓存与设备 I/O 基础上，提供了基于 SPDK NVMe-oF 的远端 NVMe 访问路径，并将远端正式路径固定为 GPU Direct。

项目当前的目标是研究和验证 GPU、页面缓存、SPDK 以及远端 NVMe-oF 之间的 I/O 行为；它不是通用存储库，也不应在未确认目标命名空间用途时用于写入生产数据。

## 功能概览

- CUDA 页面缓存和 GPU benchmark：array、block、cache、BFS、reduction 等。
- SPDK NVMe-oF initiator 与每 worker/QPair 的远端 request/completion ring。
- GPU Direct 远端数据路径；正式 benchmark 不使用 bounce buffer。
- 独立的诊断脚本，可用于 ring、probe、bounce smoke 或 GDB 排查。
- 纯 C++ 的基础参数校验测试，可在没有 GPU、SPDK 或远端服务器时运行。

## 前置条件

运行环境需要 Linux、NVIDIA GPU、CUDA Toolkit、CMake 3.18 或更高版本，以及 C++17 编译器。

远端 NVMe-oF benchmark 还需要：

- 已构建的 SPDK；
- 可访问的、已配置 NVMe-oF target；
- GDRCopy（`libgdrapi` 与 `gdrdrv`）；
- 对远端 namespace 的明确读写授权。

Grafio 是 CUDA-only 项目。旧的 `no_cuda` 选项已移除。

## 快速开始

### 1. 配置本机环境

本机路径、GPU 编号、远端 TRID 和数据目录不提交到仓库。复制模板并按本机环境修改：

```bash
cp -n scripts/env.example.sh scripts/env.local.sh
```

至少配置以下项目：

```bash
export GRAFIO_SPDK_ROOT="/path/to/spdk"
export GRAFIO_GPU=0
export GRAFIO_REMOTE_TRID='trtype:rdma adrfam:ipv4 traddr:SERVER trsvcid:4420 subnqn:NQN'
```

加载配置：

```bash
source scripts/env_setup.sh
```

也可以通过 `GRAFIO_ENV_FILE=/path/to/config.sh` 指定另一份本机配置。`scripts/env.local.sh` 已被 Git 忽略，不会上传远端地址或本机路径。

### 2. 构建核心库

以下示例以 Ada 架构（`89`）为例；请按实际 GPU 修改 `nvidia_archs`。

```bash
cmake -S . -B build-grafio \
  -Dnvidia_archs=89 \
  -Dno_module=true \
  -Dno_smartio=true \
  -Dno_fio=true \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-grafio --target libnvm --parallel
```

常见架构值包括 `70`、`80`、`86`、`89` 与 `90`。可使用分号分隔多个值，例如 `-Dnvidia_archs="80;89"`。

### 3. 构建正式远端 benchmark

SPDK 远端 benchmark 使用专用构建脚本，输出位于 `build/bin/`：

```bash
source scripts/env_setup.sh
scripts/build_all_benchmark.sh
```

也可以单独构建，以缩小排障范围：

```bash
scripts/build_spdk_nvmf_block_bench.sh
scripts/build_spdk_nvmf_cache_bench.sh
scripts/build_spdk_nvmf_array_bench.sh
scripts/build_spdk_nvmf_bfs_bench.sh
scripts/build_spdk_nvmf_reduction_bench.sh
```

`build_all_benchmark.sh` 只构建正式 GPU Direct benchmark，不自动运行 smoke 或 probe。

### 4. 运行远端回归

完整远端回归入口是：

```bash
scripts/test_remote.sh
```

它会依次进行 GDRCopy 设备准备、GPU Direct 环境检查、page-cache smoke、GPU Direct probe，以及 cache、reduction、array benchmark。运行前还需构建两个诊断目标：

```bash
scripts/build_spdk_nvmf_page_cache_smoke.sh
scripts/build_spdk_nvmf_gpu_direct_probe.sh
```

> 注意：`test_remote.sh` 会调用 `ensure_gdrdrv_device.sh`。该脚本可能使用 `sudo` 加载 `gdrdrv`、重建 `/dev/gdrdrv` 并调整其权限。请仅在你管理的实验机器上运行。

## 基础测试与 CI

GitHub Actions 在每次 push 和 pull request 时运行无需 CUDA 的 host-only 测试。可在本机执行同一流程：

```bash
cmake -S . -B build-host-tests -DGRAFIO_BUILD_UNIT_TESTS_ONLY=ON
cmake --build build-host-tests --parallel
ctest --test-dir build-host-tests --output-on-failure
```

该测试覆盖页面大小、2 的幂约束和安全乘法等基础逻辑；它不替代真实 GPU Direct、SPDK 或 NVMe-oF 回归。

## 常用参数

远端 benchmark 通常使用以下概念：

| 参数 | 含义 |
| --- | --- |
| `--threads` | GPU 工作线程上限或 benchmark 线程配置，具体语义因 benchmark 而异。 |
| `--remote_workers` | SPDK worker/QPair 数量。 |
| `--remote_queue_depth` | 每个远端 QPair 的队列深度。 |
| `--max_outstanding` / `BAM_REMOTE_MAX_OUTSTANDING` | 每个 worker 可在途的请求上限。 |
| `--ring_depth` / `BAM_REMOTE_RING_DEPTH` | GPU/CPU request 与 completion ring 的深度。 |
| `BAM_REMOTE_ASYNC_DEPTH` | block benchmark 的每个异步执行上下文深度；`0` 表示 legacy sync 路径。 |

实际远端并发还受 cache miss、worker 分布、ring 容量、队列深度和 completion 回收速度共同限制。建议记录 benchmark 输出中的 `workers`、`max_outstanding`、`ring_depth`、`effective_threads` 和 remote debug counters。

## 诊断工具

以下脚本保留用于人工诊断，不属于正式 benchmark 或默认构建流程：

- `build_spdk_nvmf_smoke.sh`
- `build_spdk_nvmf_ring_smoke.sh`
- `build_spdk_nvmf_bridge_smoke.sh`
- `build_spdk_nvmf_gpu_ring_smoke.sh`
- `build_spdk_nvmf_gpu_bounce_smoke.sh`
- `build_spdk_nvmf_page_cache_smoke.sh`
- `sample_gdb.sh`
- `identify_hba.sh`
- `sweep_remote_async_threads.sh`

## 项目结构

```text
include/       页面缓存、远端 ring 与公共接口
src/           libnvm、Linux 后端和 NVMe-oF bridge 实现
src/nvmf/      SPDK initiator、GPU Direct backend、descriptor ring
benchmarks/    CUDA benchmark
scripts/       构建、回归和诊断脚本
tests/         不依赖 GPU 的基础测试
```

## 安全说明

- 远端 target 的 namespace、NQN 和写权限必须由操作者确认。
- 不要将 `scripts/env.local.sh`、真实 TRID、内网地址、数据目录或凭据提交到仓库。
- 写 benchmark 可能改变远端 namespace 内容；先使用专用测试 namespace。
- `cleanup_gpu_runtime.sh` 会停止服务并重载 NVIDIA/GDRCopy 相关模块，只应作为明确的故障恢复工具使用。

## 当前限制

- 正式远端路径要求 GPU Direct；bounce 仅保留为诊断代码。
- GitHub CI 不具备 GPU、SPDK 或 NVMe-oF 环境，不能替代 `test_remote.sh`。
- 项目仍包含部分来自 BaM 的旧 benchmark 和本机 NVMe 代码；当前远端工作流以 `scripts/test_remote.sh` 与对应的 SPDK build 脚本为准。
