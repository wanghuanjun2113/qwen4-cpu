# Qwen4 CPU

面向 **Qwen4-35B-A3B** 的单并发文本推理框架。Python 提供 HTTP 服务与热更新控制，C++17 根据主机指令集选择前向内核。推理只使用 CPU，支持流式输出、工具调用、混合量化、MTP 多 token 预测，以及 DRAM 和 SSD 两级前缀缓存。

**[综合性能测试 · 38f8c50](benchmarks/full-38f8c50.md)**　双路鲲鹏 920 上，84 核单并发、2048 输入和 2048 输出，禁用前缀缓存时平均首字 **2.228 秒**、TPOT **9.308 毫秒**、端到端 **21.282 秒**。15 条请求中 13 条达到 10 毫秒解码目标，首字均超过 1 秒。

本次 2K 前缀完整命中时，DRAM、混合、文件层平均首字分别为 **10.99、18.23、39.63 毫秒**。该组连续命中两次，[上一轮前缀专项](#前缀命中首字时延)每次建缓存后只测一次命中。另测最长 32K 输入、最长 8K 输出、四并发、不同核数和 MTP 开关。历史精度测试尚未确认与 BF16 等精度。

[一键安装](#一键安装) · [内核自动选择](#内核自动选择) · [启动服务](#启动服务) · [前缀缓存](#前缀缓存) · [工具调用](#工具调用) · [命名与量化](#cpu83-的命名与量化) · [性能对比](#bf16-与-cpu83-性能对比) · [任务精度](#任务精度) · [目录与代码量](#目录与代码量) · [服务接口](#服务接口) · [五项加速技术](#五项加速技术) · [运行指南](engine/README.md)

## 一键安装

```bash
git clone https://github.com/wanghuanjun2113/qwen4-cpu.git
cd qwen4-cpu
./install.sh
```

安装不需要模型权重。请先准备 Bash、Python 3.10+ 和 `venv`。首次从源码构建需要 GCC 12+ 或近期的 Clang，以及 OpenMP。macOS 使用 Apple Clang 时可通过 `brew install libomp` 安装 OpenMP。[安装脚本](install.sh)只管理项目内的 `engine/.venv` 和原生库，不修改系统软件包。

**什么时候需要编译？** 安装器按 [requirements.txt](engine/requirements.txt) 检查 Python 依赖，随后分别检查常驻库 `resident.so` 和前向库 `forward.so`。

| 场景 | 安装器的处理 |
|---|---|
| 首次克隆，或只有旧版库、没有构建记录 | 自动编译两份库，写入 `engine/build/native.json` |
| 重复安装，源码和库摘要匹配 | 在子进程中验证加载、ABI、内核标识和整数点积。通过后直接复用，无需编译器 |
| 只改了前向源码，或其中一份库损坏 | ABI 兼容时只重编受影响的库 |
| 换机或更换内核 | 重新检测 CPU，按当前系统和内核检查产物。需要切换 ABI 时整套重编并重启服务 |

## 内核自动选择

[CPU 检测](engine/cpu.py)读取操作系统报告的指令集。Linux 上，AArch64 优先读取 `AT_HWCAP`，x86-64 取 `/proc/cpuinfo` 中各核指令集的交集。macOS 使用 `sysctl`。支持的系统范围为 64 位小端 Linux 和 macOS。

| 架构 | 优先级从高到低 | 选择依据 |
|---|---|---|
| AArch64（含 Apple Silicon） | `sdot` → `neon` → `portable` | SDOT 需要 NEON 和点积扩展。Linux 的 Armv8.2-A 构建还检查 CRC32、原子操作和 RDM。基础 NEON 使用加宽乘法和分组求和，无需 FP16FML |
| x86-64（Intel / AMD） | `avx2` → `portable` | Linux 检查 AVX、AVX2 和 FMA，macOS 检查 AVX2 和 FMA |

[构建程序](engine/build_native.py)会跳过 CPU 不支持的内核。自动模式下，若优化内核编译或试运行失败，会继续尝试较低档的兼容实现。新库通过验证后才更新链接。降级保留原来的模型与量化设置，性能可能不同。所有路径都需要 OpenMP 运行库。

```bash
# 以下命令在仓库根目录按需执行
./install.sh --check              # 只检查依赖和现有库，不安装或编译
./install.sh --kernel portable    # 手动选择通用内核
./install.sh --force              # 重新自动选择并强制编译
./engine/tests/native.sh          # 编译并执行无模型测试
```

安装日志中的 `sdot > neon > portable` 是候选顺序，`reuse neon: resident, forward` 表示本次复用了 NEON 库。服务运行期间不会自动切换计算内核。手动指定不支持的内核会报错。更多环境选项见[运行指南](engine/README.md#安装和内核选择)。

**从旧版 NEON 升级**　若 GCC 12 曾在 `vdotq_s32` 处报 `target specific option mismatch`，更新源码并重启服务。[serve.sh](engine/serve.sh) 检测到旧版自动降级产物需要重编时会重试 SDOT，手动选定的 NEON 会保留。要明确要求 SDOT，可在仓库根目录执行 `./install.sh --kernel sdot`，重启后确认 `/health` 中的 `cpu_kernel` 为 `sdot`。切换内核需要重建两份库。

**验证范围**　鲲鹏 920 上，GCC 12.3 和 Clang 17 均已构建并通过 SDOT 点积探测，GCC 版本还完成了真实模型的[工具调用测试](engine/tests/README.md)。Apple Silicon 上的 SDOT、NEON 和通用内核均已通过无模型测试。x86-64 通用路径仅在 Rosetta 下验证了部分算子，AVX2 内核仅完成交叉编译，尚未在原生 x86-64 主机上运行。

## 启动服务

请自行准备受信任的原始 BF16 检查点。目录需包含 `config.json`、`model.safetensors.index.json`、索引列出的分片、`tokenizer_config.json`、`generation_config.json`、`tiktoken.model` 和 `encoding_qwen4.py`。[manifest.py](engine/manifest.py) 检查模型结构，[tokens.py](engine/tokens.py) 校验编码器摘要后执行其代码。其他模型或编码器版本不保证兼容。仓库不包含权重或编码器。

原测试配置预热后 RSS 约 96.18 GB，进程峰值 101.56 GB。自动选择内核不会降低模型本身的内存要求。请为系统、前缀缓存及其他进程预留空间。

```bash
# 从仓库根目录进入引擎目录，无需手动激活虚拟环境
cd engine
export MODEL=/path/to/Qwen4-35B-A3B
./serve.sh --model "$MODEL" --capacity 40960 --chunk 2048 \
  --bits 4 --dense 4 --hc 8 --draft 3 --draft-probability 0.45 \
  --block 1024 --dram-mib 1024 --ssd-mib 0 --port 18329
```

默认线程数取可用逻辑 CPU 数与 80 的较小值。复现原测试配置时请加上 `--threads 84`。Linux 双节点示例为 `--nodes 0,1 --threads 42`。服务默认仅监听本机，一次处理一个请求。另开终端查看 `/health` 的 `cpu_kernel` 和 `worker_threads`，确认实际内核和线程数，再验证流式输出。

```bash
curl -sS http://127.0.0.1:18329/health
curl -N http://127.0.0.1:18329/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"解释潮汐为什么会变化。"}],"temperature":0,"stream":true,"max_tokens":128}'
```

## 前缀缓存

上面的启动示例启用了 1 GiB DRAM 前缀缓存。**不传预算参数时，服务默认关闭跨请求复用。** 可按下表替换启动参数，块长均为 `--block 1024`。

| 模式 | 启动参数 |
|---|---|
| 关闭缓存 | `--dram-mib 0 --ssd-mib 0` |
| DRAM | `--dram-mib 1024 --ssd-mib 0` |
| DRAM 与 SSD | `--dram-mib 128 --ssd-mib 4096 --ssd-dir "$PWD/store"` |
| 纯文件层 | `--dram-mib 0 --ssd-mib 4096 --ssd-dir "$PWD/store"` |

在仓库根目录执行下列命令，连续测一次未命中和一次完整命中。客户端逐个核对输出 ID，要求第二次的首个非空正文时间低于第一次的 10%。重复测试时换一个未使用的 `--seed`。

```bash
python3 engine/tests/client.py --input 2048 --output 2048 --repeat 2 --seed 61729 --check-prefix
```

查看 `/health` 的 `cache.hit_tokens`。完整命中时它应等于包含聊天模板的输入长度，`dram_hit_tokens` 和 `ssd_hit_tokens` 给出两层贡献。只命中一部分时，剩余输入仍需计算。每次请求都执行输出头和后续解码，缓存不保存答案。文件层可能命中系统页缓存。`--kv-dir` 单独控制当前请求的 KV 存储，不能单独开启跨请求复用。

**升级提示**　更新后运行 `./install.sh` 并重启服务。新版文件使用 `q4-prefix-v3/`，首次访问会重建缓存。旧版 `q4-prefix-v2/` 文件原样保留，不计入新版预算。每个实例使用独立的私有目录，详见[缓存布局及恢复流程](engine/README.md#kv-和前缀缓存)。

## 工具调用

`POST /v1/chat/completions` 支持 OpenAI 风格的 `tools`、`tool_choice` 和 `parallel_tool_calls`。服务只生成调用请求。客户端负责校验函数名、参数和权限，执行工具后按 `tool_call_id` 回传结果。

服务启动后可从仓库根目录运行[完整示例](examples/tool_call.py)。示例只允许查询北京，使用模拟气温，不访问外部天气服务。OpenAI Python SDK 仅供示例使用。

```bash
python3 -m pip install openai
python3 examples/tool_call.py
python3 examples/tool_call.py --stream
```

默认的 `auto` 允许模型直接回答。如果必须调用工具，请使用 `required` 或指定函数名。允许多个调用时，模型仍可能只生成一个，客户端应检查是否覆盖所有目标。普通响应读取 `message.tool_calls`，流式响应读取 `delta.tool_calls`。等到 `finish_reason="tool_calls"` 再执行。详见[请求、回传和错误处理](engine/README.md#工具调用协议)。

## 架构

![Qwen4 CPU 架构图，展示分词、前缀缓存、推理调度、常驻状态、可热更新前向库、软件依赖与硬件](docs/images/architecture.png)

[Service.prepare](engine/server.py) 处理消息、工具定义与选择策略。聊天模板生成 token ID 后，[Prefix.prefill](engine/prefix.py) 查找可复用的前缀，[Engine](engine/runtime.py) 通过 `ctypes` 调用原生库，补算剩余输入并逐步生成。Python 将 token 解码为正文，通过 SSE 或完整 JSON 返回。

- **常驻状态**由 [resident.so](engine/resident.cpp) 管理，包括权重映射、量化打包、CPU 绑核、活动 KV 和循环状态。可选的文件映射为活动 KV 提供后备存储。
- **前向计算**由 [forward.so](engine/forward.cpp) 执行。模型包含 30 层门控 Delta 网络（GDN）和 10 层稀疏注意力（QSA）。每个 MoE 层从 256 个路由专家中选择 8 个，并计算一个共享专家。
- **图中的基准环境**使用 Python 3.11、tiktoken、GCC 12、OpenMP 和 ARM NEON。Linux 提供文件映射、线程亲和性和 Unix 域套接字。NumPy 仅用于部分开发测试。服务不依赖 PyTorch、GPU 或 NPU。

## CPU83 的命名与量化

**CPU** 表示整个推理过程只用 CPU。**83** 是开发时按创建顺序分配的实验编号。本版从第 80 号方案演进而来，冻结时的候选目录名为 `83_cpu`，因此称为 **CPU83**。实际用多少核由 `--threads` 决定，本次测试使用 84 个物理核。

### 各阶段用什么精度

下表对应本文的实测配置 `--bits 4 --dense 4 --hc 8`。W 表示权重位宽，A 表示激活位宽。例如，W4A8 使用 4 位权重和动态量化的 8 位激活。

| 模块 | 预填充（Prefill） | 解码（Decode） |
|---|---|---|
| 路由专家、共享专家、PLE 投影 | W8A8 | W4A8 |
| GDN 输入投影、QSA 输入与输出投影 | W8A8 | W4A8 |
| GDN 输出投影、超连接（HC）两级混合矩阵 | W8A8 | W8A8 |
| 主模型词表输出头（LM Head） | W8A8 | W4A8 扫描全词表，W8A8 重算高分词块 |
| MoE 路由器 | BF16 权重，FP32 累加 | 同左 |
| QSA 的 Q、K、V | 按头量化为 INT8 | 同左，K/V 缓存为 INT8 |
| 注意力索引、GDN 循环状态 | FP32 | FP32 |

加载时，[权重打包函数 `pack`](engine/resident.cpp) 从同一份 BF16 权重分别生成预填充和解码布局。W8 逐输出通道对称量化。W4 沿输入维每 128 个权重分一组，[算法 `grid128`](engine/grid.hpp) 比较不同截断范围和缩放系数的正负方向，选择重建误差较小的方案。[解码内核](engine/decode.hpp)在寄存器内解包，在支持点积的 ARM CPU 上用 SDOT 做整数点积，以 INT32 累加，再按尺度还原为 FP32。

### 为什么这样选

- **预填充优先提高计算吞吐。** 多个输入位置可以复用同一块权重。[W8A8 内核](engine/sdot.hpp)一次计算 12 个位置和 8 个输出通道，直接使用 INT8 点积，省去在矩阵乘法中反复解包 4 位权重的开销。
- **单并发解码优先减少权重读取。** 每步只处理少数位置，权重复用较少。W4 每组 128 个权重占 64 字节，加一个 FP32 尺度共 68 字节。相比 W8，这部分权重的读取量接近减半，代价是需要同时存放两套布局。
- **在误差敏感处保留 8 位。** 开发阶段用 8 条自拟提示，在相同的 350 个生成位置对照量化模型和 BF16 的输出分布。早期实验中，仅将 HC 从 W4 提到 W8，平均 KL 散度从 0.882 降至 0.216。另一次独立对照中，仅提升 GDN 输出投影，平均 KL 从 0.1505 降至 0.1214。仅提升输入投影则降至 0.1185，但额外读取的权重约为前者的 3 倍。因此选择提升输出投影。KL 越小表示分布越接近，任务精度见下方实测。
- **兼顾词表排序和缓存容量。** [`Step::refine_head`](engine/forward.cpp) 对距最高分不超过 4 的候选所在的 8 行块做 W8 重算，降低近分候选的排序误差。[QSA](engine/attention.hpp) 将 K/V 压缩到 8 位，保留 FP32 索引。启用 MTP 时，KV 和索引从 FP16 K/V 方案的 28,160 字节/token 降到 19,712 字节/token，减少 30%。

## 测试结果

测试机为双路 Kunpeng 920，96 个物理核、约 1 TiB 内存。实测使用 84 核，4 个 NUMA 节点各 21 核。模型已加载，单并发，贪心生成，不启用思考模式。性能目标为首个非空正文到达时间（TTFT）≤ 1 秒，首末生成 ID 的时间差除以间隔数（TPOT）≤ 10 毫秒。

### 前缀命中首字时延

前一版为 [0bbf64c](https://github.com/wanghuanjun2113/qwen4-cpu/commit/0bbf64c95fd62644db2a7950847209e948fcd413)。同机对比两版，每档每版测 6 对请求，输入和输出各 2048 token。未命中指启用缓存后首次计算同一提示。完整命中复用全部 2048 个输入，仍逐步生成输出。

| 前缀来源 | 前一版命中 | 新版未命中 | 新版命中 | 新版命中 / 未命中 | 命中耗时降幅 |
|---|---:|---:|---:|---:|---:|
| DRAM | 38.98 ms | 2391.32 ms | **11.81 ms** | **0.49%** | 69.70% |
| DRAM 和 SSD 各 1024 token | 83.75 ms | 2506.06 ms | **20.27 ms** | **0.81%** | 75.80% |
| SSD 文件层 | 133.92 ms | 2522.17 ms | **50.04 ms** | **1.98%** | 62.64% |

两版均达到完整命中首字时间低于未命中的 10% 这一目标。新版逐条最大比值为 **2.45%**。改用同输入、完全禁用前缀缓存的请求作分母，最大为 **2.73%**。所有对照的输出 ID 一致。三档完整命中的平均 TPOT 为 9.18～9.26 ms，端到端仍需约 19 秒。

**部分命中取决于剩余输入。** 另测 64 个输出 token，复用 2048 个输入再追加 8 个时，三档平均首字时间为对应禁缓存请求的 4.82%～8.26%。仅复用 1024/2048 时仍需约 1.23～1.26 秒。

[测试设置和重启结果](benchmarks/README.md#前缀缓存复测) · [132 条脱敏记录](benchmarks/results/prefix.csv) · [如何开启并检查命中](#前缀缓存)

### SDOT 构建复测

以下是前缀优化前的 SDOT 兼容性测试。原 CPU83 和加入工具调用的 `0bbf64c` 都使用 SDOT。两版按原版、新版、新版、原版顺序分别启动，使用同一组 15 条中英文及代码请求，每版共 30 条。输入和输出各 2048 token，关闭跨请求前缀缓存，性能请求不带工具定义。工具调用另做[功能验证](engine/tests/README.md)。

| 平均指标 | 原 CPU83 同机复测 | 新版 SDOT | 新版相对变化 |
|---|---:|---:|---:|
| TTFT | 2255.13 ms | 2235.60 ms | −0.87% |
| TPOT | 9.342 ms | 9.371 ms | +0.32% |
| 端到端时间 | 21.378 s | 21.419 s | +0.19% |

两个版本每个生成位置的 ID 和正文都一致。两组对照的 TPOT 分别变化 +1.92% 和 −1.25%，同版两轮波动最高为 1.98%。本次未确认稳定回退或提速，也不足以证明严格等效。原版和新版分别有 25/30、26/30 条达到 TPOT 目标。原版第二轮的一次 1.256 秒长间隔已计入。

[四轮明细与判定方法](benchmarks/README.md#sdot-构建复测) · [60 条脱敏记录](benchmarks/results/sdot.csv)。下方 BF16 对比、历史实文窗口和精度测试保留原 CPU83 的测量结果。

### BF16 与 CPU83 性能对比

**2048 输入、2048 输出时，CPU83 的首字加速比为 6.25×，解码加速比为 6.85×。** 平均端到端耗时从 144.73 秒降至 21.34 秒，约加速 6.78×。

两版在同一台机器上先后运行，使用同一份检查点、相同的 84 核绑定和单并发配置，关闭跨请求前缀复用。合成输入按实际分词数校准，两侧随机标记不同。加速比取 BF16 平均耗时除以 CPU83 平均耗时，按[未舍入的原始数据](benchmarks/results/synthetic.csv)计算。

| 输入 + 输出 | 每版请求数 | BF16 首字 (s) | CPU83 首字 (s) | 首字加速比 | BF16 TPOT (ms) | CPU83 TPOT (ms) | 解码加速比 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 257 + 63 | 1 | 1.859 | 0.414 | 4.49× | 61.482 | 11.344 | 5.42× |
| **2048 + 2048** | **3** | **14.438** | **2.310** | **6.25×** | **63.651** | **9.296** | **6.85×** |
| 3583 + 513 | 1 | 25.743 | 4.182 | 6.16× | 61.498 | 10.424 | 5.90× |
| 8192 + 1024 | 1 | 59.922 | 9.755 | 6.14× | 62.671 | 10.019 | 6.25× |
| 32768 + 1024 | 1 | 247.366 | 47.225 | 5.24× | 66.885 | 12.381 | 5.40× |

CPU83 降低了常驻内存和峰值内存，但启动时需要量化并打包权重。表中的首字时间按模型已加载计算，启动开销单列如下。

| 启动与内存 | BF16 | CPU83 |
|---|---:|---:|
| 启动至健康检查通过 | 6.37 s | 15.14 s |
| 启动至短问答首个正文 | 8.73 s | 16.89 s |
| 预热后 RSS | 111.35 GB | 96.18 GB |
| 进程峰值内存（VmHWM） | 179.20 GB | 101.56 GB |
| 每 token 的 KV 与索引 | 46,080 B | 19,712 B |

BF16 参照使用早期冻结的直接解码实现，线性层将 BF16 权重展开为 FP32 计算，K/V 为 FP32。CPU83 同时使用混合量化、优化内核和 MTP。以上加速比反映整套实现的差异。除 2048 + 2048 外，其余长度每版各测一次，仅供观察趋势。

### CPU83 实文流式性能

下表使用九种确定性构造的中英文及代码输入，包含聊天模板在内均为 2048 token。扩展测试关闭跨请求前缀缓存。

| 窗口 | 请求数 | 平均 TTFT | 平均 TPOT | 相邻 ID 间隔 P95 | TPOT 达标 |
|---|---:|---:|---:|---:|---:|
| 原三类各跑三次 | 9 | 2.322 s | 9.095 ms | 27.53 ms | 9/9 |
| 新增六类各一次 | 6 | 2.292 s | 9.586 ms | 28.05 ms | 4/6 |
| **以上全部定长** | **15** | **2.310 s** | **9.291 ms** | **27.78 ms** | **13/15** |
| 九类各一次，允许自然结束 | 9 | 2.285 s | 9.597 ms | 27.98 ms | 6/9 |

定长请求强制生成 2048 个 ID，平均端到端耗时 21.33 秒，最长相邻间隔 92.30 ms。另跑的九条请求允许遇 EOS 停止，其中八条达到长度上限，一条在第 1191 个 ID 停止。该英文输入越过 EOS 后出现重复内容，三次定长平均 TPOT 为 9.139 ms，实际允许停止时为 10.755 ms。九条自然停止请求的输出均与对应定长序列前缀一致。

原始 CPU83 曾单独测过一次混合缓存完整命中，DRAM 和文件层各恢复 1024 个输入 token，再生成 2048 个 ID。TTFT 为 73.78 ms，TPOT 为 9.065 ms，输出与该条冷算一致。该历史单例未并入上方的[前缀对照](#前缀命中首字时延)。此前五条请求开关 MTP 后共 6720 个输出 ID 一致。

### 任务精度

BF16 参照与 CPU83 各答同一批 560 题。单题自然停止，上限 1024 token。两侧均无请求错误或空答，未提取项保留在分母内。

| 公开基准 | BF16 参照 | CPU83 | 差值（百分点） | 配对差值 95% 区间 |
|---|---:|---:|---:|---:|
| GSM8K | 260/280（92.86%） | 257/280（91.79%） | −1.07 | [−4.64, +2.14] |
| MMLU-Pro | 188/280（67.14%） | 206/280（73.57%） | +6.43 | [+1.43, +11.43] |

GSM8K 净少答对 3 题。MMLU-Pro 净增的 18 题中，11 题来自只有一侧能提取答案的样本组，整体对错翻转率为 20.71%。**等精度结论仍未确定。** 两版同机串行测试和回收共 3 小时 36 分 03 秒。

参见[完整测量方法、五档合成负载和分学科结果](benchmarks/README.md)与[逐请求 CSV](benchmarks/results/requests.csv)。在仓库根目录执行 `python3 benchmarks/summary.py` 即可离线复核均值和达标数。

## 目录与代码量

按目录列到第二级，行数只计该目录直属的 `.py`、`.cpp`、`.hpp`、`.sh` 文件，包含注释和空行，子目录不重复计入。

| 目录 | 源文件 | 物理行数 | 主要功能 |
|---|---:|---:|---|
| [仓库根目录](install.sh) | 1 | 45 | 创建虚拟环境、安装依赖、触发按需构建 |
| [engine/](engine/) | 24 | 4,750 | CPU 检测、原生内核、服务、工具调用、分词、缓存与模型加载 |
| [engine/tests/](engine/tests/) | 25 | 2,429 | 安装与降级、算子、回退、注意力、缓存、热更、工具调用及 SSE 测试 |
| [examples/](examples/) | 1 | 63 | 使用 OpenAI SDK 发起工具调用并回传结果 |
| [benchmarks/](benchmarks/) | 1 | 106 | 从公开记录复算前缀命中时延、SDOT 版本对比及精度配对得失 |
| [benchmarks/results/](benchmarks/results/) | 0 | 0 | 12 张 CSV 和 1 份 JSON，包含性能、精度及分学科数据 |
| [docs/](docs/) | 0 | 0 | 项目插图目录 |
| [docs/images/](docs/images/) | 0 | 0 | 架构图 PNG |
| **合计** | **52** | **7,393** | **安装与引擎 4,795 行，示例、测试和复核 2,598 行** |

## 服务接口

| 入口 | 主要功能 |
|---|---|
| `POST /v1/chat/completions` | 输入 `messages`，支持函数调用、非流式 JSON 与流式 SSE |
| `POST /v1/completions` | 输入文本或 token ID 数组 `prompt` |
| `POST /tokenize` | 按包含工具定义的聊天模板或原始文本返回 `count`、`tokens` |
| `GET /v1/models` | 查看当前模型标识 |
| `GET /health` | 查看核组、量化配置、构建版本、KV 容量、命中和提案计数 |
| `GET /metrics` | 获取 KV 容量与已用位置高水位 |
| `python manage.py` 加 `status`、`reload`、`rollback` 或 `flush` | 通过本地 Unix 套接字查状态、热更新、回滚或刷写前缀 |

兼容常用的文本生成请求字段，要求 `temperature=0`、`n=1`。输入与最大输出之和不能超过 `--capacity`。不支持多模态、随机采样或多请求连续批处理。

### 热更新与测试

在 `engine/` 下修改计算内核后执行 `./build.sh forward && .venv/bin/python manage.py reload`。服务等待当前请求结束，校验 ABI 并执行短输入探测，再切换计算库。用 `.venv/bin/python manage.py rollback` 回退一版。常驻权重、状态布局、线程拓扑和 Python 层的变更需要重启。仅加载可信代码，服务无公网认证。

同版专项实测内部切换 48.57 ms，含在途请求等待 1028.55 ms，回滚 51.45 ms。原始、在途、替换和回滚四次各 96 个 ID 一致。

```bash
# 在 engine/ 目录，先运行不需要模型的测试
python3 -B tests/test_prefix.py
.venv/bin/python -B tests/test_tools.py
./tests/native.sh

# 服务已启动时，运行单并发开发样本
python3 tests/client.py --input 2048 --output 2048 --repeat 2

# 在已安装 OpenAI SDK 的客户端上，验证 SDOT 服务的真实工具调用
python3 tests/tools_live.py --kernel sdot
```

更多操作见[运行指南](engine/README.md)与[测试说明](engine/tests/README.md)。

## 五项加速技术

1. **向量点积和混合精度。** 在支持 SDOT 的 ARM 上，[预填充内核](engine/sdot.hpp)按 12 个位置 × 8 个输出通道做 W8A8 点积。解码使用分组 W4 或逐通道 W8，GDN 输出投影至少 8 位。[输出头](engine/forward.cpp)先扫描全词表，再用 W8 重算接近最高分的词块。
2. **NUMA 本地化与专家共享。** [常驻库](engine/resident.cpp)绑定线程并按分片首次触页。[多行核验](engine/verify.hpp)按路由专家归并多行输入，同一专家的权重可服务多个位置，减少重复读取。
3. **压缩注意力和循环状态更新。** [QSA](engine/attention.hpp)按头量化 Q/K/V，索引保持 FP32。开启 MTP 后 KV 与索引合计 19,712 字节/token。[GDN](engine/forward.cpp)写回当前状态时同步累积下一位置的键点积。
4. **多 token 提案与验证。** [解码循环](engine/runtime.py)利用检查点自带的 MTP 层和本次输出中重复的后缀提出候选，按连续置信度缩短草稿。目标模型核验完整词表，遇到不匹配时只提交正确前缀和目标赢家。
5. **DRAM 与 SSD 前缀缓存。** [Prefix](engine/prefix.py)按块保存 KV、索引和循环状态。[绑核线程](engine/resident.cpp)并行恢复数据，文件层单独校验 KV 和循环状态，连续恢复时只需读取末端的循环状态。完整命中仍从最后隐藏行计算首个 token。
