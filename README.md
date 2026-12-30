# Qwen4 CPU

面向 **Qwen4-35B-A3B** 的单并发文本推理框架。Python 提供 HTTP 服务与热更新控制，C++17 在 Linux AArch64 上执行模型前向。推理只使用 CPU，支持流式输出、混合量化、MTP 多 token 预测，以及 DRAM 和 SSD 两级前缀缓存。

本仓对应 **CPU83** 构建。双路鲲鹏 920 上，15 次不复用前缀的 2048 输入、2048 输出请求，平均首字时间 **2.310 秒**，后续平均 **9.291 毫秒/token**。13 次达到解码目标，首字均超过 1 秒。扩展精度测试尚不能确认与 BF16 等精度。

[命名与量化](#cpu83-的命名与量化) · [快速启动](#快速启动) · [性能对比](#bf16-与-cpu83-性能对比) · [任务精度](#任务精度) · [目录与代码量](#目录与代码量) · [服务接口](#服务接口) · [五项加速技术](#五项加速技术) · [运行指南](engine/README.md)

## 架构

![Qwen4 CPU 架构图，展示分词、前缀缓存、推理调度、常驻状态、可热更新前向库、软件依赖与硬件](docs/images/architecture.png)

一次请求从 [Service.generate](engine/server.py) 开始。聊天模板生成 token ID 后，[Prefix.prefill](engine/prefix.py) 查找可复用的前缀，[Engine](engine/runtime.py) 通过 `ctypes` 调用原生库，补算剩余输入并逐步生成。Python 将 token 解码为正文，通过 SSE 或完整 JSON 返回。

- **常驻状态**由 [resident.so](engine/resident.cpp) 管理，包括权重映射、量化打包、CPU 绑核、活动 KV 和循环状态。可选的文件映射为活动 KV 提供后备存储。
- **前向计算**由 [forward.so](engine/forward.cpp) 执行。模型包含 30 层门控 Delta 网络（GDN）和 10 层稀疏注意力（QSA）。每个 MoE 层从 256 个路由专家中选择 8 个，并计算一个共享专家。
- **软件与硬件**使用 Python 3.11、tiktoken、GCC 12、OpenMP 和 ARM NEON。Linux 提供文件映射、线程亲和性和 Unix 域套接字。NumPy 仅用于部分开发测试。服务不依赖 PyTorch、GPU 或 NPU。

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

加载时，[权重打包函数 `pack`](engine/resident.cpp) 从同一份 BF16 权重分别生成预填充和解码布局。W8 逐输出通道对称量化。W4 沿输入维每 128 个权重分一组，[算法 `grid128`](engine/grid.hpp) 比较不同截断范围和缩放系数的正负方向，选择重建误差较小的方案。[解码内核](engine/decode.hpp)在寄存器内解包，用 ARM SDOT 做整数点积，以 INT32 累加，再按尺度还原为 FP32。

### 为什么这样选

- **预填充优先提高计算吞吐。** 多个输入位置可以复用同一块权重。[W8A8 内核](engine/sdot.hpp)一次计算 12 个位置和 8 个输出通道，直接使用 INT8 点积，省去在矩阵乘法中反复解包 4 位权重的开销。
- **单并发解码优先减少权重读取。** 每步只处理少数位置，权重复用较少。W4 每组 128 个权重占 64 字节，加一个 FP32 尺度共 68 字节。相比 W8，这部分权重的读取量接近减半，代价是需要同时存放两套布局。
- **在误差敏感处保留 8 位。** 开发阶段用 8 条自拟提示，在相同的 350 个生成位置对照量化模型和 BF16 的输出分布。早期实验中，仅将 HC 从 W4 提到 W8，平均 KL 散度从 0.882 降至 0.216。另一次独立对照中，仅提升 GDN 输出投影，平均 KL 从 0.1505 降至 0.1214。仅提升输入投影则降至 0.1185，但额外读取的权重约为前者的 3 倍。因此选择提升输出投影。KL 越小表示分布越接近，任务精度见下方实测。
- **兼顾词表排序和缓存容量。** [`Step::refine_head`](engine/forward.cpp) 对距最高分不超过 4 的候选所在的 8 行块做 W8 重算，降低近分候选的排序误差。[QSA](engine/attention.hpp) 将 K/V 压缩到 8 位，保留 FP32 索引。启用 MTP 时，KV 和索引从 FP16 K/V 方案的 28,160 字节/token 降到 19,712 字节/token，减少 30%。

## 快速启动

需要支持 ASIMDDP 和 ASIMDFHM 的 Linux AArch64 主机、Bash、GCC 12 及 OpenMP。实测配置预热后 RSS 约 96.18 GB，进程峰值 101.56 GB。启动前还应为操作系统、前缀缓存和其他进程预留内存。

请自行准备受信任的原始 BF16 检查点。目录需包含 `config.json`、`model.safetensors.index.json`、索引列出的分片、`tokenizer_config.json`、`generation_config.json`、`tiktoken.model` 和 `encoding_qwen4.py`。[manifest.py](engine/manifest.py) 检查模型结构，[tokens.py](engine/tokens.py) 校验编码器摘要后执行其代码。其他模型或编码器版本不保证兼容。仓库不包含权重或编码器。

```bash
git clone https://github.com/wanghuanjun2113/qwen4-cpu.git
cd qwen4-cpu/engine
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
./build.sh
export MODEL=/path/to/Qwen4-35B-A3B
./serve.sh --model "$MODEL" --threads 84 --capacity 40960 --chunk 2048 \
  --bits 4 --dense 4 --hc 8 --draft 3 --draft-probability 0.45 \
  --dram-mib 0 --ssd-mib 0 --port 18329
```

以上命令使用测试配置。请按可用物理核数调整 `--threads`，例如两节点可指定 `--nodes 0,1 --threads 42`。服务默认仅监听本机，一次处理一个请求。另开终端验证流式输出。

```bash
curl -sS http://127.0.0.1:18329/health
curl -N http://127.0.0.1:18329/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"解释潮汐为什么会变化。"}],"temperature":0,"stream":true,"max_tokens":128}'
```

要启用两级前缀缓存，将启动命令中的两个零预算改为 `--block 1024 --dram-mib 2048 --ssd-mib 16384 --ssd-dir "$PWD/store"`。另加 `--kv-dir "$PWD/live"` 可以将当前请求的 KV 映射到文件。两类存储独立计量，文件可能命中 Linux 页缓存。请为每个实例使用独立的私有目录。

## 测试结果

测试机为双路 Kunpeng 920，96 个物理核、约 1 TiB 内存。实测使用 84 核，4 个 NUMA 节点各 21 核。模型已加载，单并发，贪心生成，不启用思考模式。性能目标为首个非空正文到达时间（TTFT）≤ 1 秒，首末生成 ID 的时间差除以间隔数（TPOT）≤ 10 毫秒。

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

**缓存专项单独计时。** 同版本此前一次完整命中测试中，DRAM 和文件层各恢复 1024 个输入 token，再生成 2048 个 ID。TTFT 为 73.78 ms，TPOT 为 9.065 ms，输出与该条冷算一致。此前五条请求开关 MTP 后共 6720 个输出 ID 一致。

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
| [engine/](engine/) | 19 | 3,805 | HTTP 服务、分词、缓存、模型加载、C++ 前向与构建脚本 |
| [engine/tests/](engine/tests/) | 20 | 1,735 | 原生算子、回退、稀疏注意力、缓存、热更新及 SSE 测试 |
| [benchmarks/](benchmarks/) | 1 | 52 | 从公开测量记录复算请求统计及配对得失 |
| [benchmarks/results/](benchmarks/results/) | 0 | 0 | 5 张 CSV，包含性能、精度与分学科数据 |
| [docs/](docs/) | 0 | 0 | 项目插图目录 |
| [docs/images/](docs/images/) | 0 | 0 | 架构图 PNG |
| **合计** | **40** | **5,592** | **推理与服务 3,805 行，测试和复核 1,787 行** |

## 服务接口

| 入口 | 主要功能 |
|---|---|
| `POST /v1/chat/completions` | 输入 `messages`，支持非流式 JSON 与流式 SSE |
| `POST /v1/completions` | 输入文本或 token ID 数组 `prompt` |
| `POST /tokenize` | 按实际聊天模板或原始文本返回 `count`、`tokens` |
| `GET /v1/models` | 查看当前模型标识 |
| `GET /health` | 查看核组、量化配置、构建版本、KV 容量、命中和提案计数 |
| `GET /metrics` | 获取 KV 容量与已用位置高水位 |
| `python manage.py` 加 `status`、`reload`、`rollback` 或 `flush` | 通过本地 Unix 套接字查状态、热更新、回滚或刷写前缀 |

兼容常用的文本生成请求字段，要求 `temperature=0`、`n=1`。输入与最大输出之和不能超过 `--capacity`。不支持多模态、随机采样或多请求连续批处理。

### 热更新与测试

在 `engine/` 下修改计算内核后执行 `./build.sh forward && python manage.py reload`。服务等待当前请求结束，校验 ABI 并执行短输入探测，再切换计算库。用 `python manage.py rollback` 回退一版。常驻权重、状态布局、线程拓扑和 Python 层的变更需要重启。仅加载可信代码，服务无公网认证。

同版专项实测内部切换 48.57 ms，含在途请求等待 1028.55 ms，回滚 51.45 ms。原始、在途、替换和回滚四次各 96 个 ID 一致。

```bash
# 在 engine/ 目录，先运行不需要模型的测试
python3 -B tests/test_prefix.py
./tests/native.sh

# 服务已启动时，运行单并发开发样本
python3 tests/client.py --input 2048 --output 2048 --repeat 2
```

更多操作见[运行指南](engine/README.md)与[测试说明](engine/tests/README.md)。

## 五项加速技术

1. **ARM SDOT 和混合精度。** [预填充内核](engine/sdot.hpp)按 12 个位置 × 8 个输出通道做 W8A8 点积。解码使用分组 W4 或逐通道 W8，GDN 输出投影至少 8 位。[输出头](engine/forward.cpp)先扫描全词表，再用 W8 重算接近最高分的词块。
2. **NUMA 本地化与专家共享。** [常驻库](engine/resident.cpp)绑定线程并按分片首次触页。[多行核验](engine/verify.hpp)按路由专家归并多行输入，同一专家的权重可服务多个位置，减少重复读取。
3. **压缩注意力和循环状态更新。** [QSA](engine/attention.hpp)按头量化 Q/K/V，索引保持 FP32。开启 MTP 后 KV 与索引合计 19,712 字节/token。[GDN](engine/forward.cpp)写回当前状态时同步累积下一位置的键点积。
4. **多 token 提案与验证。** [解码循环](engine/runtime.py)利用检查点自带的 MTP 层和本次输出中重复的后缀提出候选，按连续置信度缩短草稿。目标模型核验完整词表，遇到不匹配时只提交正确前缀和目标赢家。
5. **DRAM 与 SSD 前缀缓存。** [Prefix](engine/prefix.py)保存分块 KV、索引和循环边界状态。DRAM 按字节预算淘汰，SSD 支持重启恢复。命中时只补算新输入，完整命中仍从最后隐藏行重新读出首个 token。
