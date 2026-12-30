# CPU83 运行指南

下列命令均在仓库的 `engine/` 目录执行。

适用 Qwen4-35B-A3B 的 33 片 BF16 检查点。服务按一个请求一次处理，支持可变输入、输出、流式响应、贪心解码和文本聊天。模型权重由用户提供。启动时直接读取原始权重并在内存中打包，不写入模型目录。

## 安装和内核选择

从本目录运行 `../install.sh`。脚本使用 Python 3.10+、Bash 和 `venv`，安装 [requirements.txt](requirements.txt) 中的依赖。可通过 `PYTHON=python3.11 ../install.sh` 指定创建环境的解释器。服务脚本会自动使用这里的 `.venv`。如需换 Python 大版本，请在干净的目录重新安装。

- Linux 推荐 GCC 12+ 和 OpenMP。Debian / Ubuntu 可先安装 `g++ python3-venv`，使用 Clang 时另需 `libomp-dev`。可通过 `CXX=g++-12` 指定编译器。
- macOS 需要 Xcode 命令行工具和 OpenMP。使用 Homebrew 时运行 `brew install libomp`。自定义路径可设置 `LIBOMP_PREFIX="$(brew --prefix libomp)"`。macOS 不绑核，不传 `--nodes`，文件后备使用文件扩展而非预分配，请保证磁盘空间充足。
- AArch64 优先使用 SDOT，其次为基础 NEON。x86-64 优先使用 AVX2 点积，Linux 检查 AVX、AVX2 和 FMA，macOS 检查 AVX2 和 FMA。两者均有 GCC/Clang 通用向量实现。默认在安装时选择，运行中不自动切换。CPU 内核与 `--bits`、`--dense`、`--hc` 的量化选择相互独立。

`build/native.json` 记录主机目标、内核、源码及依赖头文件摘要、ABI 和库摘要。需要离线复用时，请从可信构建环境复制完整的 `build/`（含两个软链接和对应的带摘要库），配合相同版本源码使用。只复制两份旧 .so 或缺少元数据时会重新构建。有效库在子进程中通过加载、ABI、内核标识和点积检查后才能复用。安装器可以在没有编译器的情况下复用匹配的产物，但仍需可用的 Python 依赖和 OpenMP 运行库。

使用 `../install.sh --kernel portable` 指定兼容路径，或用 `../install.sh --force` 回到自动选择。可选内核有 `sdot`、`neon`、`avx2` 和 `portable`。显式选择不支持的内核会失败。切换指令集或 ABI 时请整套重编并重启服务，不能仅热更一份库。

## 快速启动

```bash
../install.sh
source .venv/bin/activate
export MODEL=/path/to/Qwen4-35B-A3B
./serve.sh --model "$MODEL" --bits 4 --dense 4 --hc 8 --draft 3 --draft-probability 0.45 \
  --capacity 40960 --chunk 2048 --port 18329
```

服务默认仅监听本机。确认端口可用后再启动，多个实例需要不同的端口、控制套接字和 SSD 缓存目录。示例服务未提供公网认证。停止时发送 SIGTERM 或 Ctrl+C，当前请求结束后刷写前缀并退出。

```bash
curl -sS http://127.0.0.1:18329/health
curl -NsS http://127.0.0.1:18329/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B","messages":[{"role":"user","content":"用两句话解释潮汐。"}],"temperature":0,"stream":true,"stream_options":{"include_usage":true},"max_tokens":128}'
```

- `POST /tokenize` 接受 messages 或 prompt，返回 count 与 tokens。`POST /v1/completions` 支持文本和整数 ID 列表。聊天接口使用检查点自带的 Qwen4ChatEncoder 和 tiktoken，默认关闭 thinking。只支持 temperature=0、n=1。流式返回每步的 token_id，多字节字符解码完成前正文可能为空。
- 默认在 EOS 停止。定长测速可传 `ignore_eos=true`，这会继续生成到长度上限，回答可能跨越自然结束符。输入和输出之和不得超过 capacity。超长请求返回错误，不静默截断。
- `GET /health` 返回 PID、版本、权重标识、CPU 核号、状态地址、分片精度与缓存计数。控制面和健康检查与生成共用一个调度线程，长请求期间排队。

## 工具调用协议

在聊天请求中传入 `tools` 即可启用，服务端不需要额外启动参数。升级已有服务时需要重启 Python 进程。工具定义由 [Tokens.prompt](tokens.py) 交给检查点自带的模板，生成时由 [ToolCalls.feed](tool_calls.py) 识别 Qwen4 的专用边界 token。普通正文里写出的同名标签不会触发工具。

以下请求指定单个函数。只想让模型自行判断时，将 `tool_choice` 改为 `"auto"`。

```bash
curl -sS http://127.0.0.1:18329/v1/chat/completions \
  -H 'Content-Type: application/json' -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role":"user","content":"请查询北京天气，简短回答。"}],
    "tools": [{
      "type":"function",
      "function":{
        "name":"get_weather",
        "description":"Look up the current weather in a city.",
        "parameters":{
          "type":"object",
          "properties":{"city":{"type":"string","description":"中文城市名"}},
          "required":["city"],
          "additionalProperties":false
        }
      }
    }],
    "tool_choice":{"type":"function","function":{"name":"get_weather"}},
    "temperature":0,
    "max_tokens":128
  }'
```

### 选择方式

| 参数 | 行为 |
|---|---|
| `tool_choice: "auto"` | 提供工具时的默认值。模型可输出正文，也可请求一个或多个函数。 |
| `tool_choice: "none"` | 本轮不向模型提供工具定义，按普通文本生成。可用于回传结果后的总结。 |
| `tool_choice: "required"` | 预填充工具调用开头，让模型在已声明的函数中选择。有且只有一个函数时也预填充函数名。 |
| `tool_choice: {"type":"function","function":{"name":"get_weather"}}` | 只提供指定函数，并在第一次完整调用后结束。 |
| `parallel_tool_calls: false` | 至多返回一个调用。默认允许多个调用，实际执行和调度由客户端负责，推理服务仍为单并发。 |

### 接收调用与回传结果

1. 检查 `choices[0].finish_reason`。值为 `tool_calls` 时，读取 `message.tool_calls`，其中每个 `function.arguments` 都是 **JSON 字符串**。无正文时 `message.content` 为 `null`。
2. 流式请求使用 `"stream":true`。每个调用完整解析后，在一个 `delta.tool_calls` 事件里发送 `index`、`id`、`type`、函数名和完整参数。中间事件可能只有 `token_id`。需要用量统计可加 `"stream_options":{"include_usage":true}`。
3. 客户端解析参数并校验授权。把完整的 assistant 消息加入历史，然后为每次调用追加一个 `role="tool"` 的结果，使用返回的原始 ID。多条结果可乱序回传，模板会按调用顺序排列。下方是追加的两条消息示意，实际 ID 每次生成。

```json
[
  {
    "role": "assistant",
    "content": null,
    "tool_calls": [
      {"id":"call_example","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"北京\"}"}}
    ]
  },
  {"role":"tool","tool_call_id":"call_example","content":"{\"city\":\"北京\",\"temp_c\":23}"}
]
```

将更新后的历史再次发给聊天接口。可用[客户端示例](../examples/tool_call.py)走通这两轮。

### 边界与限制

- 支持最多 128 个 `type="function"` 工具。函数名由 1–64 个英文字母、数字、下划线或连字符组成。参数使用对象 schema，支持顶层基础类型、必填字段和 `additionalProperties: false`。嵌套约束、枚举等仍需客户端校验，不提供 `strict: true` 约束解码。
- 强制调用要求关闭思考模式（默认）。强制预填充的控制符和函数头计入输入 token。用相同的 `messages`、`tools` 与选择参数请求 `/tokenize` 可核对长度。`/v1/completions` 不接受工具参数。
- 未声明的指定函数、缺失或重复的结果 ID 等请求错误返回 HTTP 400。生成的调用格式或参数无效时返回 `invalid_tool_call` 错误，SSE 已开始时通过流内错误通知。长度截断的未完成调用不会作为工具返回。遇 `length`、错误或断流时请勿执行。

## CPU、量化与内存

| 参数 | 含义 |
|---|---|
| --threads | 根据进程可用 CPU 集合选择线程，含调用线程。服务默认取可用核数与 80 的较小值。本次实测用 84 核，四节点各 21 核 |
| --nodes | 逗号分隔的 NUMA 节点列表，如 --nodes 1,3 --threads 40。缺省使用所有可用节点 |
| --bits | 路由专家和共享专家的权重位宽，4、8 或 16 |
| --dense | 注意力输入、全注意力输出、PLE 和解码输出头的基础位宽，GDN 输出及最终候选重算规则见下文 |
| --hc | 超连接两级主矩阵，省略时跟随 dense。小型注入矩阵和路由矩阵不压到 INT4 |
| --capacity | 预留的最大上下文 token 数，上限取模型声明的 1048576。仅宣告软件边界，实际验证长度见验收记录 |
| --chunk | 单次预填充的行数上限，长提示分段执行。建议 2048，根据可用内存调整 |
| --lazy-ple | 不预读约 41 GB 的 PLE 表，以缺页代价换取更低的初始驻留量 |

预填充的专家、注意力和超连接矩阵在 ARM 点积路径上使用 W8A8 的 12×8 SDOT 内核，解码按本表选择 W4A8 或 W8A8。两套权重分别从同一份原始 BF16 打包。W4 每 128 元素一组，W8 逐输出通道定标。GDN 输出投影最低 8 位。W4 解码按 128 个权重的误差选择截断幅度和有符号尺度。使用 dense=4 时，预填充读出使用 8 位输出头，解码先在完整词表使用 4 位权重打分，再以 8 位权重和激活重算距全局最高分不超过 4 的候选所在的 8 行块。最终比较所有分数。这是混合精度决策，不能视为数学等价的全词表 W8。超连接的小型注入矩阵、路由、卷积和归一化保留 BF16 或 FP32。QSA 使用 8 位 Q/K/V 和每头的 FP32 尺度。局部 softmax 使用 FP32，乘 V 时以两组有符号 8 位数表示权重，整数累加后恢复浮点。索引和 GDN 状态保留 FP32。编译时只针对选中的内核启用相应的指令扩展。

需要 8 位解码可设置 --bits 8 --dense 8 --hc 8。当前程序也支持 --bits 16 --dense 16 --hc 16 --draft 0 来检查 BF16 线性权重，仍采用本版压缩 KV 和向量激活。本文的 BF16 性能参照使用另一版运行时，不能直接互换结果。程序把权重、工作区和状态留在主机内存，实际进程占用还包括预读文件页。低内存时可先减小 chunk、capacity 和 DRAM 前缀预算，再按需关闭 PLE 预读。

预填充按每个原始位置量化一次专家输入，随后按路由顺序打包。GDN 的每个头沿时间连续存取，用同一状态更新同时计算当前输出和下一位置的键点积。8 位解码矩阵按四行、每行十六字节交错。只剩一行需要验证时就地提交主模型状态，无需复制回退槽。相关入口为 sdot.hpp 的 int8_group、forward.cpp 的 transition 与 verify。

## 多 token 预测

- --draft 0 用主模型逐 token 解码。1 到 3 会加载检查点自带的 MTP 层，最多向后提议对应数量的 token。使用 MTP 时各大矩阵应选择 4 或 8 位。
- MTP 依据请求内已提交的词频选取 24 个词区以及末尾 512 个词，草稿头使用 4 位。--draft-probability 控制连续提案的置信度门槛。每追加一行，按草稿子词表概率的乘积决定是否继续，第三行要求更高。阈值 0 关闭概率截断。
- 第二、三步提案的输入由上一位置隐藏状态和当前草稿状态共同预测。forward.cpp 的 predict 使用一个四路共享的 9×4 映射。36 个系数由 12 条自拟校准输入产生，固化在 draft_fit 中，无在线训练、外部文件或网络依赖。该映射只服务于草稿。即使预测错误，也必须以目标前向的全词表贪心结果为准。
- 当深度为 3 且新生成的连续 12 个 ID 曾在本次输出中出现，允许使用先前相同后缀的三个后继作为提案。请求结束即释放这张表。**主模型始终在完整 248320 词表上贪心核验**，首次不同即返回主模型赢家。外部提案仍补齐已提交位置的 MTP 历史。
- 保留已提交的 GDN 锚点和完整验证块的末态。部分拒绝时按原次序重放已接受行的秩一更新。卷积和 PLE 按行留存。被拒绝的 KV 在未来读取前覆盖。验证步可能一次发出多枚 token，测时分别检查平均 TPOT 和流式停顿。
- /health 中 proposed_drafts 为产生的提案总数，checked_drafts 为交由主模型核验的提案数，matched_drafts 为连续匹配的提案数。advanced_tokens / verify_steps 是每步推进量。suffix_steps 单列后缀表提议次数。遇到 EOS 时，最后一次内部验证步可能包括未发送的行。

## KV 和前缀缓存

添加如下参数启用前缀。默认 DRAM 和 SSD 前缀预算均为 0，便于测冷请求。缓存仅在同一受信任使用域内共享，SSD 文件含可恢复的模型状态，按私有数据保管。多用户隔离需不同服务和目录。

```bash
./serve.sh --model "$MODEL" --bits 4 --dense 4 --hc 8 --draft 3 --draft-probability 0.45 \
  --block 1024 --dram-mib 2048 --ssd-mib 16384 --ssd-dir "$PWD/store"
```

1. **查找边界。** `Prefix.prefill` 按模型、常驻库、前向库、精度、块长和输入 ID 查找连续可复用的区间。每个完整块及原提示的末尾都可作为检查点。新请求从最后一个匹配边界续算。如果只改了末块中的一个 token，仍要从上一个可用边界重算。缓存不保存答案。
2. **恢复输入状态。** `Engine.checkpoint_copy` 调用 `resident.cpp` 的 `checkpoint_copy`，复用已绑核的 OpenMP 线程，分段复制每层 K/V、索引和最后一个有效检查点的循环状态。主模型有十层 K/V，启用 MTP 时还会恢复第十一层及跨块重叠的一行。完整命中由 `Engine.next_from_cache` 重新运行混合层与输出头。
3. **校验文件。** v3 在私有映射上分别校验 K/V 与索引、循环状态两段 CRC。连续读取时，中间检查点只需校验和恢复 K/V 与索引。末端或要提升到 DRAM 的检查点还要校验循环状态。文件长度、身份或所需数据损坏会触发重算。提升到 DRAM 时使用独立的匿名内存，后续文件淘汰不会破坏该副本。`ssd_read_bytes` 是逻辑读取量，物理 I/O 还受系统页缓存和预读影响。
4. **写回与重启。** DRAM 按字节 LRU 淘汰。服务在最后一段需要写盘时，先取得独立快照，再让一个临时线程与解码并行处理入缓存和写回。下次预填充、缓存状态查询、`flush` 或关闭前会等待写线程结束。文件仍用目录锁、临时文件、`fsync` 和原子替换。可用 `python manage.py flush` 显式落盘。更新原生常驻库后需重新安装并重启。新版使用 `q4-prefix-v3/`，不会加载或删除旧的 `q4-prefix-v2/`。旧文件与活跃读写的临时内存需单独预留空间。

**空间估算**　每层每 token 的 K/V 为 1280 B，索引为 512 B。直接解码共 17,920 B/token，MTP 共 19,712 B/token。每个检查点另含 66,191,852 B 的 GDN、卷积、PLE、前驱 ID、词频和最后隐藏行。MTP 跨块追加会补算前一块末行，后续检查点多带 1792 B。块长 1024、输入 2048 时，两段合计约 161.25 MiB，开启 MTP 后约 164.75 MiB。128 MiB DRAM 只能容纳其中一段，需配置文件层或增大 DRAM 预算才能完整命中。

`--kv-dir /path/on/ssd` 独立地将**当前请求**的 KV 和索引映射到已预分配的临时文件，由 Linux 页缓存管理。常规方式使用匿名 DRAM。映射长度为 capacity × kv_bytes_per_token。40960 token 约 0.68 GiB，MTP 约 0.75 GiB，独立于 --ssd-mib。进程关闭后文件自动释放，跨进程复用由前缀层负责。文件映射不保证物理内存的硬上限，访问热页仍会占用内存。GDN 等递归状态和计算工作区始终驻留 DRAM。

## 热更新和回滚

```bash
python manage.py status
# 修改 forward.cpp、kernels.hpp、attention.hpp、sdot.hpp、decode.hpp 或 verify.hpp
./build.sh forward
python manage.py reload
python manage.py rollback
```

- 编译在服务进程外完成。build.sh 通过内容摘要命名新文件，以原子软链发布。只允许本机受信任的代码。控制命令通过权限受限的 Unix socket 送达，可用 --port 或 --socket 指定实例，--epoch 和 --sha256 防止旧版本覆盖。
- 服务在请求结束后检查摘要与 ABI，再用独立的短输入执行预填充与读出探测，成功才切换活动函数并提升 epoch。常驻权重、CPU 团队和状态分配保持不变。新逻辑使用独立前缀命名空间，回滚后可重用仍未驱逐的旧缓存。只保留上一个可回退版本。回滚切换进程内的计算库，下次启动默认仍由 build/forward.so 指定。
- 热更仅涵盖前向逻辑与内核。常驻内存布局、量化打包、线程拓扑、Python 服务和协议改动需要重启。相同进程内的原生库崩溃无法靠版本切换恢复。需要隔离时在测试实例验证后再发布。

## 代码入口与验证

- 启动路径为 server.py 的 Service → runtime.py 的 Engine → resident.cpp 的 create/load。state.hpp 定义长驻权重、工作区、状态与线程屏障。token 请求经 Service.generate → Prefix.prefill → Engine.run → forward.cpp 的 Step::run。直接解码以单 token 推进，启用 MTP 后经 Engine.verify 和原生 verify 批量验收，GDN 状态按 value 维切片，注意力按因果边界选最多 512 个四元组及未满尾部。
- `python -B tests/test_prefix.py` 可离线测缓存。`python tests/client.py --input 2048 --output 2048 --repeat 2` 使用正在运行的实例。首个 ID 与首个有效正文分开计时。TTFT 目标以无复用首个有效正文为准，TPOT 以首末生成 ID 的间隔总时长除以间隔数。
- 在私有测试实例运行 `python tests/hot.py`，它会构建另一份前向库、测试错误摘要和旧版本号拒绝、热更新及回滚，并恢复原软链。数值对照需额外安装 numpy。更多用例见 tests/README.md。性能测量仅使用 CPU。
