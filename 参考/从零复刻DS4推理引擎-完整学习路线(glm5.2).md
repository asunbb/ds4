# 从零复刻 DS4 推理引擎 —— 完整学习路线

> 目标读者：具备基础编程能力（会 C/Python，懂基本数据结构与线性代数），但尚未深入
> LLM 推理内部机制的初学者。
>
> 学习对象：本仓库 **DwarfStar 4（ds4）**，antirez 风格的一个 **DeepSeek V4 Flash 专用**
> 原生推理引擎。它不是通用 GGUF runner，也不是对其它运行时的封装，而是从 GGUF 加载、
> Tokenizer、KV Cache、采样、HTTP API 到磁盘 KV 持久化的全自研实现（核心 C + Metal/CUDA）。

---

## 前言

### 0.1 这个项目到底是什么

`ds4` 是一个 **单模型专用推理引擎**，针对 DeepSeek V4 Flash 这一个模型，把"让它在本机
又快又对地跑起来"这件事做到端到端可用。它的特点决定了它是极佳的学习样本：

- **小而完整**：核心逻辑集中在 `ds4.c`（约 1.8 万行），没有 GGML/PyTorch 这类重框架，
  每一步推理都看得见。作者明确要求"把注释写在实现旁边，而不是另写设计文档"（见
  `AGENT.md`），所以代码本身可读性极高。
- **三套后端**：`CPU`（参考实现/正确性校验）、`Metal`（macOS 主力，Objective-C，见
  `ds4_metal.m` + `metal/*.metal`）、`CUDA`（Linux/NVIDIA，见 `ds4_cuda.cu`）。CPU 路径
  最适合学习，因为它把每个算子都写成清晰的标量循环。
- **现代架构全覆盖**：DeepSeek V4 Flash 集中了当前 SOTA 模型的几乎所有关键技术——
  **MLA 低秩注意力、混合专家（MoE）、Hyper-Connection 残差流、压缩 KV + 索引器注意力、
  多种低位量化（Q8_0 / IQ2_XXS / Q2_K）、投机解码（MTP）、1M 长上下文**。
- **工程化完整**：还有 OpenAI/Anthropic 兼容 HTTP server（`ds4_server.c`）、磁盘 KV 缓存、
  工具调用（DSML）、imatrix 量化工具链（`gguf-tools/`）、能力评测（`ds4-eval`）、
  速度基准（`ds4-bench`）。

**一句话**：读透这一个仓库，你就掌握了"一个 LLM 推理引擎从 0 到 1"的全部主干。

### 0.2 仓库代码地图（请反复回看）

| 文件/目录 | 行数/规模 | 职责 | 在本路线中的角色 |
| --- | --- | --- | --- |
| `ds4.h` | 200 行 | 公共引擎/会话 API 边界 | 全程的"接口契约" |
| `ds4.c` | ~18403 行 | 加载、Tokenizer、CPU 参考、Metal 图调度、会话、快照 | **主战场**（绝大部分阶段） |
| `ds4_gpu.h` | 810 行 | GPU 张量/命令/kernel 抽象接口 | GPU 阶段 |
| `ds4_metal.m` | ~14721 行 | Metal 运行时 + kernel 封装 | GPU 阶段（macOS） |
| `metal/*.metal` | 19 个 kernel | Metal 计算内核 | GPU 阶段 |
| `ds4_cuda.cu` | ~10723 行 | CUDA 运行时 + kernel | GPU 阶段（Linux） |
| `ds4_cli.c` | 52KB | 命令行 + REPL | 联调 |
| `ds4_server.c` | ~593KB | HTTP API、流式、工具调用、磁盘 KV 策略 | 服务层阶段 |
| `ds4_bench.c` / `ds4_eval.c` | — | 速度基准 / 能力评测 | 验证 |
| `gguf-tools/` | — | 离线 GGUF 生成、imatrix、量化、质量评测 | 量化阶段 |
| `tests/` | — | 单元/回归/官方向量对齐测试 | 各阶段验证 |
| `rax.c/.h` | — | Radix tree（用于工具 ID 精确回放） | 服务层阶段 |

`ds4.c` 的内部分节（由 `/* ===...=== */` 注释划分，强烈建议记住这些"坐标"）：

```
L1     文件头
L77    Fixed DeepSeek V4 Flash Shape        ← 模型形状常量
L119   GGUF Quant Block Formats              ← 量化块格式
L378   Shared Helpers / Threads / Cursor     ← 工具函数、游标读取
L824   GGUF Parsing and Model Mapping        ← GGUF 解析 + mmap
L1504  Scalar Conversion and Quant Kernels   ← 反量化 / 量化点积（CPU）
L2119  Fixed Weight Binding and Validation   ← 权重绑定与校验
L4246  Hyper-Connection Transforms           ← Hyper-Connection
L4656  Attention Projections, RoPE, Output   ← 注意力投影 + RoPE
L5075  Mixture-of-Experts FFN                ← MoE 前馈
L6144  KV Cache, Compressors, CPU Layer Exec ← KV 缓存 + CPU 层执行
L7527  layer_forward_raw_swa_one             ← 单层前向（CPU 参考）
L15331 generate_raw_swa_cpu                  ← CPU 生成主循环
L14249 Tokenizer and Chat Prompt Encoding    ← BPE 分词
L15088/15237 sample_argmax / sample_top_p_min_p ← 采样
L15616 Engine API and Process Lock           ← 引擎 API
L15736 Session Snapshot Payloads             ← 会话快照序列化
L17778 ds4_session_eval / 投机解码           ← 评估 + 投机解码
```

### 0.3 预备知识清单（动手前自测）

- **C 语言**：指针、`malloc/free`、结构体、位运算、`mmap`。不会 C 也能跟读，但建议先写
  几个小程序熟悉。Python 在"手写验证版"时会用。
- **线性代数**：向量点积、矩阵乘、转置；知道 `y = W·x + b` 是什么。
- **概率**：softmax、对数概率（logits）与概率的换算、温度。
- **Transformer 直觉**：最好读过一遍 "Attention Is All You Need"，知道 self-attention、
  FFN、残差、LayerNorm。不熟没关系，**阶段 4–5 会从零讲透**。

### 0.4 学习方法建议（重要）

1. **CPU 路径优先**。本仓库的 CPU 路径是"参考实现"，标量循环写得极其清楚，是理解一切
   的钥匙。GPU 路径留到最后。
2. **每个阶段先手写一个 100 行的"玩具版"**，再回来读 ds4 的工业实现，对比差异。
3. **用 `--dump-tokens` / `--dump-logprobs` / `--trace` 这三把调试刀**（见 README "Debugging
   Notes"），让你的实现与官方行为对齐。
4. **务必按顺序**。本路线 10 个阶段是严格递进的依赖链，跳阶段会让你在后续阶段卡死。
5. 在每个阶段末尾，**只有能清晰回答自检清单，才进入下一阶段**。

---

## 阶段 1：实现 Byte-Level BPE Tokenizer

> 📌 请务必在完全掌握本阶段后，再继续下一阶段。Tokenizer 是引擎的"入口和出口"，一切
> 推理都建立在"文本 ↔ token id"的正确映射之上。

### 1.1 技术问题描述

模型不认识字符，只认识整数 id（词表里有 129280 个，见 `ds4.c:89` `DS4_N_VOCAB`）。我们需要
一个程序：把任意文本切成一串 id（**编码**），也能把一串 id 还原成文本（**解码**）。

切分要满足两个看似矛盾的要求：①任意字节都能表示（包括换行、空格、控制字符）；
②高频片段（如 "ing"、"http"）尽量合成一个 token，以减少序列长度、提升语义聚合。
DeepSeek V4 Flash 用的是 **GPT-2 风格的 byte-level BPE**，并配了一个叫 **JoyAI** 的
预切分规则。

### 1.2 核心理念讲解

**为什么需要 BPE？** 想象两种极端：①按字符切 → 序列太长，"unbelievable" 要 11 个 token；
②按整词切 → 词表无穷大，遇到生词就 OOV（未登录词）。BPE 是折中：**从一个字节一个 token
开始，反复合并出现频率最高（rank 最小）的相邻字节对，直到无法合并**。这样高频片段自动
变长 token，生词也能由已知子词拼出。

**byte-level 的关键技巧**：GPT-2 不直接用原始字节（0–255），而是通过一张"字节→可见 Unicode
字符"的映射表（`byte_to_unicode`），把所有 256 个字节都映成可打印字符。这样空格变成
`Ġ`（U+0120），换行变成 `Ċ`，token 文本里就不会出现真正的空白与控制符，便于用字符串哈希
做合并表查找。DS4 里这张映射由 `byte_encode()` 实现（`ds4.c` 14249 一节内）。

**rank 表与合并过程**（这是 BPE 的灵魂）：
- 训练时记录了"哪两个符号合并、合并的优先级（rank）"。rank 越小越优先。
- 编码一段文本时：①先按预切分规则（JoyAI）切成若干"片"；②对每片做字节级编码，拆成
  单字符符号序列；③反复扫描所有相邻符号对，找到 rank 最小的那一对合并掉，重复直到没有
 任何对在表里。④把最终符号序列逐一查"符号→token id"表得到 id。

直觉上：BPE 像一个**贪心的、按训练好的优先级不断"粘合"字符**的过程。

**解码**是编码的逆：每个 id 查"token→字节串"表，把字节串拼接，再用 `byte_to_unicode`
的逆映射还原成真实字节，按 UTF-8 解释即可。注意 DS4 的 token 文本可能跨多个 id 拼成一个
UTF-8 字符（server 端有专门处理，见 `ds4_server.c:980`）。

**预切分（pre-tokenization）为什么重要**：BPE 从不在片与片之间合并（例如不会把句末的
句号和下一句首字母合并），所以预切分规则直接决定切分结果。JoyAI 把连续字母、数字、
空白、标点、CJK 等分别归类，`bpe_tokenize_text`（`ds4.c:14708`）里有一段注释专门解释
为什么对 "    int" 这种"缩进+关键字"的切分形状很关键（`ds4.c:14762`）。

### 1.3 权威学习资料

1. **Karpathy 的 `minbpe`**（GitHub: `karpathy/minbpe`）
   — 两个文件、约 200 行 Python，从训练到编码/解码全手写。**最适合初学者第一份资料**，
   读到能自己复现 `BasicTokenizer` 和 `RegexTokenizer` 即可。
2. **Sennrich et al., 2016, "Neural Machine Translation of Rare Words with Subword Units"**
   — BPE 用于 NLP 的原始论文。建议读到能讲清"为什么用 byte 而非 character 做 BPE"。
3. **HuggingFace NLP Course 第 6 章 "Tokenizers" / 博文 "Byte-Pair Encoding tokenization"**
   — 搜 `huggingface bpe tokenization explain`。用来对照理解 `byte_to_unicode` 与
   pre-tokenization，并熟悉工业实现。GPT-2 论文（Radford 2019）附录也给了完整伪代码。

### 1.4 复刻任务

**阅读**：
- `ds4.c` 第 14249–14900 行（"Tokenizer and Chat Prompt Encoding"整节）。
  重点：`byte_encode`、`bpe_rank`（`ds4.c:14516`）、`bpe_emit_piece`（`ds4.c:14533`，
  合并主循环）、`bpe_tokenize_text`（`ds4.c:14708`，预切分 + 编排）、`ds4_tokenize_text`
  （`ds4.c:14863`，对外入口）。
- `ds4.c:14793` 起：GGUF 里 `tokenizer.ggml.tokens` / `tokenizer.ggml.merges` 数组的读取。

**手写（Python 玩具版）**：
1. 实现一张完整的 `byte_to_unicode()`（256 项）及其逆映射。
2. 写 `bpe_encode(text) -> token_ids[]`：含 JoyAI 风格预切分（至少处理字母/数字/空白/标点）。
3. 写 `bpe_decode(token_ids[]) -> text`。
4. 用 `./ds4 --dump-tokens -p "Hello, 世界! 123"` 导出官方结果，让你的实现对齐。

**期望结果**：你的 Python tokenizer 与 `--dump-tokens` 在你自选的 20 条多样化文本上
**逐 token 一致**（含中文、缩进、连续空格、emoji）。

> 提示：不要纠结完美复刻 JoyAI 正则，重点是 byte-level BPE 的合并机制。中文/缩进这类
> 边界 case 对齐了，说明你真正懂了。

### 1.5 自检清单（全答对再走）

1. 为什么 GPT-2 要先做 `byte_to_unicode` 映射？如果直接用原始字节做 BPE 会出什么问题？
2. BPE 编码时，为什么不能"遇到一对能合并就立即合并"，而要"每次找全局 rank 最小的对"？
   举个例子说明贪心顺序错误会导致不同结果。
3. 同一段文本，`" Hello"`（带前导空格）和 `"Hello"` 的切分结果一般不同，为什么？
4. 给定一个 id 序列，解码时为什么可能出现"半个 UTF-8 字符"？DS4 是怎么保证最终文本正确的？

---

## 阶段 2：GGUF 二进制格式解析与 mmap 模型加载

> 📌 上一阶段搞懂了"文本 ↔ id"，本阶段搞懂"id 如何喂给模型 + 权重如何躺在磁盘/内存里"。

### 2.1 技术问题描述

训练好的模型是一堆"张量"（权重矩阵），加上一些元数据（层数、维度、量化类型）。这些要
以一个**确定二进制布局**存在一个文件里，推理时再加载。GGUF 是 llama.cpp/GGML 生态的
标准容器格式。本阶段要解决：①读出 GGUF 的元数据与张量目录；②把几十~上百 GB 的权重
"加载"进来，但**不能傻乎乎地全部读到内存**——DS4 的 q2 量化模型就有 81GB。

### 2.2 核心理念讲解

**GGUF 的结构**（自顶向下）：
```
magic "GGUF" + version
metadata KV 对表      ← 模型名、层数、词表、量化类型...
tensor count + tensor info 数组  ← 每个张量的名字、维度、类型、字节偏移
(padding 对齐)
tensor data 连续区     ← 所有权重字节，按上面的偏移排布
```

读 GGUF 就是顺序解析这个二进制流：先读 KV，再读张量描述，最后得到"每个张量在文件里的
偏移和长度"。

**关键设计：mmap 而非 read。** 一个 81GB 的模型，如果用 `read()` 全读进 RAM，128GB 的
MacBook 直接爆内存。`mmap()` 让你把文件**映射**到虚拟地址空间：操作系统按需把用到的
页从磁盘调入 RAM，用不到的页被换出（demand paging）。对推理来说，这意味着：
- 启动几乎瞬间（不读全量）；
- 内存占用 ≈ 实际访问到的权重页；
- 权重"就在"那个指针后面，推理代码用"基地址 + 偏移"直接读字节，零拷贝。

DS4 的 `ds4.c:824`（"GGUF Parsing and Model Mapping"）和注释 `ds4.c:828` 明确说：
"loader maps the model once ... leaves tensor bytes in place ... accesses weights by
adding tensor offsets to the mapping instead of copying"。

**张量类型与"块"（block）概念**：权重不是一个个 float 存的，而是**量化**成块。GGUF 用
一个 `gguf_type_info` 表描述每种类型：`block_elems`（一块含多少元素）、`block_bytes`
（一块占多少字节）。例如 `ds4.c:857` 起：
```
f32:  1 个元素 4 字节
f16:  1 个元素 2 字节
q8_0: 32 个元素 34 字节   ← 这就是阶段 3 要展开的
```
所以"第 i 个元素的地址"不是简单的 `base + i*sizeof(float)`，而是 `base + (i/32)*block_bytes
+ 块内偏移`。理解"块"是阶段 3 量化点积的前提。

### 2.3 权威学习资料

1. **GGML/GGUF 官方规范** — GitHub `ggml-org/ggml` 仓库的 `docs/gguf.md`。读到能徒手写出
   一个能列出元数据和张量目录的最小解析器。
2. **llama.cpp 源码 `gguf.c` / `ggml.c`** — 工业参考实现。重点看它如何处理类型表与对齐，
   对应到 ds4 的 `gguf_types[]`。
3. **`mmap(2)` 手册 + Drepper "What Every Programmer Should Know About Memory"（第 6 节）**
   — 理解 demand paging、页对齐、为什么大模型推理天生适合 mmap。不必全读，抓"虚拟内存与
   分页"部分。

### 2.4 复刻任务

**阅读**：
- `ds4.c:824–1504`（GGUF 解析与映射整节）：值类型枚举（`ds4.c:834`）、`gguf_types[]`
  （`ds4.c:856`）、游标读取（cursor）、元数据读取、张量目录解析、mmap 落地。
- `ds4.c:378`（"Shared Helpers ... Cursor Reads"）：偏移/边界安全的字节读取原语。
- `ds4.c:2119`（"Fixed Weight Binding and Validation"）：把张量目录"绑定"成有名字的结构体
  指针（如 `layer->ffn_gate_shexp`），并校验维度是否符合 V4 Flash 固定形状（`ds4.c:86`）。

**手写（C 或 Python）**：
1. 一个最小 GGUF 解析器：打开 `ds4flash.gguf`（或任意公开 GGUF），打印所有 metadata KV、
   每个张量的 `name / ndim / dims / type / offset`。
2. 用 `mmap`（C）或 `mmap`（Python `mmap` 模块）映射文件，给定一个张量名，算出它在映射
   区的字节范围并 `hexdump` 前 64 字节。
3.（进阶）实现 `ds4_gpu_set_model_map`（`ds4_gpu.h:39`）的"把映射基址记下来、之后靠偏移
   取权重"这套约定的一个最小 C 版本。

**期望结果**：你的解析器能正确列出官方 GGUF 的全部张量名与维度，与
`ds4_engine_summary`（`ds4.h:97`，运行 `./ds4 --help` 路径会打印）输出一致。

### 2.5 自检清单

1. `mmap` 一个 80GB 文件，进程的 RSS（实际内存）会不会立刻涨到 80GB？为什么？什么操作会
   让它逐步增长？
2. 为什么 GGUF 把"张量描述"和"张量数据"分成两段、中间还要 padding 对齐？
3. 给定一个 `q8_0` 类型的张量，形状 `[4096, 4096]`，它在文件里占多少字节？（用 `gguf_types`
   算）这和全 `f32` 比省了多少？
4. DS4 为什么要"按张量偏移访问权重"而不是把权重 copy 到自己的结构体里？这对 KV cache、
   磁盘快照有什么连带好处？

---

## 阶段 3：量化与量化点积（Q8_0 / IQ2_XXS / Q2_K）

> 📌 本阶段是"为什么 80GB 的 284B 模型能跑进 128GB MacBook"的根本原因，也是后续所有
> matmul 算子的基础。**这个阶段是整个项目最核心的思想之一，花时间弄透它非常值得。**

### 3.1 技术问题描述

一个 284B 参数的模型，全用 `f16` 存要 568GB，根本装不下。**量化**（quantization）就是把
权重（甚至激活）用更少比特表示，换取巨大的内存/带宽节省，同时尽量不掉精度。但量化后的
权重不再是 float，**矩阵乘法不能再直接相乘**，必须设计"量化点积"算法。本阶段要解决：
①理解 ds4 用到的几种量化格式；②实现一个"激活也量化、与量化权重做整数点积"的 matvec。

### 3.2 核心理念讲解

**先建立一个直觉：量化 = 把一个浮点向量压缩成"一个比例因子 + 一串小整数"。**

以 **Q8_0** 为例（`gguf_types[8]`：32 元素 34 字节，`ds4.c:863`）：
- 把权重向量每 32 个一组（一个 block）；
- 算这 32 个数的最大绝对值，得到一个 `f16` 的 scale `s`（2 字节）；
- 把每个数除以 `s`、四舍五入到 `int8`（范围约 [−127,127]），存 32 个 `int8`（32 字节）；
- 一个 block 共 34 字节，比 32 个 `f32`（128 字节）省了 73%。

恢复时：`w_i ≈ s * int8_i`。误差来自 int8 的舍入，但因为 scale 是"局部"每 32 个算一个，
异常大的值不会污染整条向量。

**量化点积的精髓（"双重量化"）**：算 `y = W · x`（W 是量化权重，x 是 float 激活）时，如果
把 x 也量化成 Q8_0，那么：
```
y = Σ (s_w · q_w_i) · (s_x · q_x_i) = (s_w · s_x) · Σ q_w_i · q_x_i
```
后面 `Σ q_w_i · q_x_i` 是**纯整数点积**——CPU/GPU 上整数 SIMD 极快、无浮点开销。
`ds4.c:3574` 的 `cpu_decode_quantize_q8_0` + `matvec_q8_0_prequant` 干的就是这件事：
先把激活 `x` 量化成 Q8_0，再调 `matvec_q8_0_prequant` 做整数点积（见 `ds4.c:3582`）。这就是
为什么 ds4 的 matvec 都叫 "prequant"——预先把激活量化好。

**极低位量化：IQ2_XXS 与 Q2_K（2 比特！）** DeepSeek V4 Flash 最激进的地方：路由专家
（占模型绝大多数体积）只用量化到 **2 比特/权重**。怎么做到？
- **IQ2_XXS**（"importance matrix 2-bit, extra-extra-small"）：不是简单的线性量化。它用一
  张**查找表（lookup table）** + 一个"重要性矩阵（imatrix）"标定：训练时先收集每层权重对
  输出的重要性（imatrix），量化时重要区域给更细的码本。每 32 个权重共用一个"超级块"scale，
  内部再分 8 个一组的子块，用一张 4 项或 16 项的码本查表还原。`ds4_iq2_tables_cuda.inc`
  就是那张码本表。
- **Q2_K**（k-quant 2-bit）：GGML 的 k-quants 家族。把 256 个权重组成一个大块，存一个
  `f16` 的超级 scale + 16 个 `f16` 的子块 scale + 每个权重 2 bit 索引。还原 =
  `super_scale · sub_scale[index] · lookup_2bit[code]`。

**为什么 DS4 用"混合精度"而不是全 2bit？** 读 README "Model Weights"：只有**路由 MoE 专家**
（gate/up 用 IQ2_XXS，down 用 Q2_K）被压到 2bit；而共享专家、所有投影、路由器、归一化层
**保持 Q8_0/F16 不动**（`ds4.c:5121` 校验共享专家是 type 8=Q8_0）。因为这些"骨架"层一旦
精度下降，整体质量塌方式退化；而 MoE 专家有 256 个、每个用得少，2bit 误差被"专家选择"
和"加权求和"稀释掉。这是一种聪明的**精度预算分配**。

**imatrix 是什么、怎么收集？** `gguf-tools/imatrix/` 是一整套工具：用一批校准 prompt 跑
前向，记录每层激活的统计量，得到"哪些权重要、哪些不重要"，再据此量化。这是 llama.cpp 的
做法，DS4 完整搬了过来（`ds4_engine_collect_imatrix`，`ds4.h:114`）。

### 3.3 权威学习资料

1. **llama.cpp 的 k-quants 与 IQ-quants 文档/PR**（GitHub `ggml-org/llama.cpp`，搜
   `k-quants`、`importance matrix`、`IQ2_XXS`）。读到能讲清"块内/超级块两级 scale"和
   "imatrix 重要性"两个机制。这是本阶段**最权威**的一手资料。
2. **Frantar et al., 2022, "GPTQ: Accurate Post-Training Quantization for Generative
   Pre-trained Transformers"** + **Egger et al. "QuIP#" / "GGUF quantization overview" 类博客**
   — 理解 PTQ（训练后量化）与"用校准数据估重要性"的通用思想。
3. **Dettmers et al., 2022, "LLM.int8(): 8-bit Matrix Multiplication for Transformers at
   Scale"** — 量化点积 + 混合精度的经典论文，帮你理解"为什么有些层不能压太狠"。
   （进阶可再读 AWQ、SmoothQuant。）

### 3.4 复刻任务

**阅读**：
- `ds4.c:1504`（"Scalar Conversion and Quantized Tensor Kernels"）：`f16↔f32`、
  `dsv4_e4m3fn_value_cpu`（FP8 还原表，`ds4.c:1590`）、Q8_0/IQ2_XXS/Q2_K 的反量化与点积。
- `ds4.c:3574`：`cpu_decode_quantize_q8_0`、`matvec_q8_0_prequant`、`matvec_q8_0_pair_*`
  （成对 gate/up 一起算，省一次激活量化，`ds4.c:3592`）。
- `ds4.c:5359` 起 `layer_routed_moe_one`：专家用 `matvec_iq2_xxs_experts_mid_prequant`
  + `matvec_q2_k_experts_accum_prequant`（`ds4.c:5395`、`:5408`），看 2bit 点积怎么落地。
- `gguf-tools/deepseek4-quantize.c` + `gguf-tools/imatrix/README.md`：离线量化与 imatrix
  收集的完整流程。
- `ds4_iq2_tables_cuda.inc`：IQ2 码本表。

**手写（C 或 Python + numpy）**：
1. 实现 Q8_0：`quantize_q8_0(float* x, int8_t* q, float* scale, int n)` 与
   `dequantize_q8_0(...)`。验证 `max|原值 − 反量化|` 在合理范围。
2. 实现"双重量化点积"：`dot_q8_0(q_w, s_w, q_x, s_x)` = 整数点积 × 两个 scale。和
   `float` 点积对比相对误差（应 < 1%）。
3.（进阶）实现一个玩具 2-bit 块量化 + 查找表还原，体会 IQ2 思想（不必精确到官方码本）。

**期望结果**：你的 Q8_0 点积对随机 4096 维向量，与 float 参考结果相对误差 < 1%，速度也
不低于朴素 float 版（整数路径）。

### 3.5 自检清单

1. Q8_0 为什么是"每 32 个一组、每组建一个 scale"，而不是整条向量一个 scale？两者误差有何
   区别？
2. 写出"双重量化点积"的完整公式。为什么把激活也量化反而比"激活用 float、权重反量化成
   float 再乘"更快？
3. DS4 为什么只把 MoE 专家压到 2bit，而保留投影层为 Q8_0/F16？如果反过来（投影 2bit、
   专家 F16）会怎样？
4. imatrix 在量化时起了什么作用？没有 imatrix 直接 2bit 量化会有什么后果？

---

## 阶段 4：Transformer 块骨架与 Hyper-Connection 残差流

> 📌 本阶段搭起"一层 Transformer"的整体骨架。注意力与 MoE 的内部留到阶段 5、7，这里先
> 把它们当黑盒，重点搞清**数据怎么在一层里流动、残差流为什么是"4 路"**。

### 4.1 技术问题描述

一个 Transformer = N 个结构相同的"层"串联（DS4 是 43 层，`ds4.c:87` `DS4_N_LAYER`）。每层
吃一个向量，吐一个同维向量。问题是：这一层内部到底做了什么、按什么顺序、怎么和上一层/下一层
衔接？DeepSeek V4 Flash 用了一种新颖的"超连接（Hyper-Connection）"残差结构，必须先理解它
才能读懂后面的任何算子调用顺序。

### 4.2 核心理念讲解

**先复习经典 Transformer 一层**（"Attention Is All You Need"）：
```
x → [RMSNorm → Self-Attention → +残差x] → [RMSNorm → FFN → +残差] → 输出
```
即"归一化 → 子层（注意力/FFN）→ 残差相加"。残差连接（`y = x + Sublayer(x)`）是深层网络
能训练的关键：梯度可以沿"加法分支"直通到底。

**DeepSeek V4 的 Hyper-Connection 改了什么？** 它把"单一残差流"换成 **N_HN=4 路并行残差流**
（`DS4_N_HC=4`，`ds4.c:107`）。可以把每层的隐状态想象成一个 `[4 × 4096]` 的矩阵（4 路 ×
4096 维），而不是单个 4096 向量。

每个子层（注意力 / FFN）前后各有一个**可学习的"门控"**：
- **HC pre**（子层之前）：从一个 `[4×4096]` 的 HC 状态里，用一个学到的权重矩阵把 4 路加权
  求和（reduce）成 1 个 4096 向量，喂给子层。这个加权矩阵不是固定的，而是由一个小的
  "mixer"投影 + **Sinkhorn 归一化**动态算出来的——`hc_split_sinkhorn_one`（`ds4.c:4258`）。
  Sinkhorn 是一种"让矩阵的行和列都归一化为概率分布"的迭代算法（交替行列归一化），这里用
  它保证 4 路之间的混合权重既灵活又稳定（`ds4.c:4316` 的迭代循环）。
- **HC post**（子层之后）：把子层输出 `block_out` 再**展开（expand）**回 4 路 HC 状态，
  用另一组学到的 `post` 门和 `comb` 组合矩阵，加回到残差流里（`hc_expand`）。

**为什么这么设计？** 直觉：单路残差是"一条主干道"，信息只能串行累加；4 路 HC 像"4 条并行
车道 + 可学习的立交桥"，让不同子层可以选择性地从不同车道取信息、写回不同车道。这显著
改善了超深、超大模型（尤其 MoE）的梯度流与表征容量。注释 `ds4.c:4250` 说得很清楚："four
hyper-connection streams per token ... a learned small projection chooses how to reduce the
HC state into the 4096-wide sublayer input ... expand the result back"。

**RMSNorm**：归一化用 RMSNorm 而非 LayerNorm（去掉均值中心化，只按均方根缩放）：
```
RMSNorm(x)_i = x_i / sqrt(mean(x²)+ε) * w_i
```
更省计算（不用算均值），效果相当。DS4 里到处是 `rms_norm_weight`，还专门有
`head_rms_norm_inplace`（对每个 attention head 单独归一化，`ds4.c:4681`）。

**整体一层的数据流**（对应 CPU 参考 `layer_forward_raw_swa_one`，`ds4.c:7527`）：
```
inp_hc[4×4096]
  │ HC pre (split + weighted sum + RMSNorm)  → attn_norm[4096]      [ds4.c:7561]
  │ 【注意力子层，阶段 5 展开】              → heads[64×512]        [ds4.c:7648]
  │ 逆 RoPE + output 投影                    → attn_out[4096]
  │ HC post (expand)                         → after_attn_hc[4×4096]
  │ HC pre (split + RMSNorm)                 → ffn_norm[4096]
  │ 【MoE FFN 子层，阶段 7 展开】            → ffn_out[4096]
  │ HC post (expand)                         → out_hc[4×4096]       ← 交给下一层
```
注意注意力和 FFN **各自**做一次 HC pre/post，所以一层里 HC 出现两次。

### 4.3 权威学习资料

1. **Vaswani et al., 2017, "Attention Is All You Need"** — Transformer 鼻祖。必读，理解
   残差、层归一化、编码器层的标准结构。
2. **DeepSeek-AI, 2024, "DeepSeek-V3 Technical Report"**（arXiv:2412.19437）— 理解 DeepSeek
   系列的总体架构（MLA + MoE + 多 token 预测），它是 V4 Flash 的直接前身。重点读架构章节。
3. **Hyper-Connections 论文**（搜 "Hyper-Connections" 2024，He & Hofmann / 相关工作）+
   **Sinkhorn 归一化**（Sinkhorn 1967 "A relationship between arbitrary positive matrices
   and doubly stochastic matrices"）— 读懂 4 路残差与行列双归一化的数学。如暂时找不到 HC
   论文，先吃透 Sinkhorn 的"交替行列归一化 → 双随机矩阵"思想即可。

### 4.4 复刻任务

**阅读**：
- `ds4.c:86` 模型形状常量（先把 43 层、4096 维、64 头、4 路 HC 等数字记熟）。
- `ds4.c:4246`（"Hyper-Connection Transforms"整节）：`hc_split_sinkhorn_one`（`ds4.c:4258`，
  含 Sinkhorn 迭代）、HC pre/post 各函数。
- `ds4.c:7527` `layer_forward_raw_swa_one`：**完整一层的数据流**，先只看"骨架"（HC pre →
  注意力黑盒 → HC post → HC pre → FFN 黑盒 → HC post），暂时忽略子层内部细节。
- `ds4.c:2119` 权重绑定：看每层绑定了哪些权重（`hc_attn_*`、`attn_*`、`ffn_*`），建立
  "名字 → 作用"映射。

**手写（Python + numpy，玩具版）**：
1. 实现 `rms_norm(x, w, eps)`。
2. 实现一个 `hc_pre(hc_state[4,d], mixer, do_sinkhorn) → x[d]`：4 路加权求和（Sinkhorn 可
   简化为固定权重先跑通，再补 Sinkhorn 迭代）。
3. 实现 `hc_post(block_out[d], hc_state, post, comb) → new_hc[4,d]`。
4. 搭一个"假一层"：注意力/FFN 用随机矩阵乘占位，但 HC pre/post、RMSNorm、残差全真做，
   验证形状能 `[4×4096] → [4×4096]` 跑通 43 次。

**期望结果**：你的玩具"骨架"能对随机输入跑完 43 层不报形状错误，且你能口述每一步数据
从哪来到哪去。

### 4.5 自检清单

1. 经典残差是 `y = x + Sublayer(x)`。Hyper-Connection 把它扩展成 4 路后，"残差"还在吗？
   它体现在 `hc_post` 的哪一步？
2. Sinkhorn 迭代在做什么？为什么 HC 的"混合权重"要经过它，而不能直接用 mixer 投影的原始值？
3. 一层里有两次 HC pre/post（注意力一次、FFN 一次），能不能合并成一次？为什么 DS4 不合并？
4. RMSNorm 相比 LayerNorm 省了哪一步计算？为什么这对大模型有意义？

---

## 阶段 5：MLA 低秩注意力 + Tail-only RoPE + 滑窗 KV Cache + Attention Sink

> 📌 **这是整个项目最核心、最硬核的思想，花时间弄透它非常值得。** 理解了这一层，你就理解
> 了"为什么 DS4 能在 128GB 内存里跑 100 万 token 上下文"。

### 5.1 技术问题描述

注意力是 Transformer 的"记忆机制"：对当前 token，回头看历史 token，加权聚合信息。但朴素
注意力有两个致命问题：①KV cache（存所有历史 key/value）随上下文线性增长，百万 token 直接
爆内存；②每生成一个 token 都要对所有历史做点积，越往后越慢。

DeepSeek V4 Flash 用了一整套组合拳解决：
- **MLA（Multi-head Latent Attention）**：把 KV 压成一个极小的"潜在向量"，KV cache 体积
  暴跌；
- **Tail-only RoPE**：只对向量头部一小段做旋转位置编码，兼顾长位置与压缩；
- **FP8 KV**：KV 用 8 比特浮点存，再省一半；
- **滑窗（SWA）+ Attention Sink**：最近 N 个 token 全保留（滑窗），更早的靠"注意力槽位"兜底；
- （更早的历史靠阶段 6 的"压缩 + 索引器"处理。）

### 5.2 核心理念讲解

**（1）注意力的本质（30 秒回顾）。** 对查询 q，和一组键值对 (K,V)：算 q 与每个 k 的相似度
得分 `s_i`，softmax 成权重，加权求和 v：
```
score_i = q · k_i ;  weight_i = softmax(score_i);  out = Σ weight_i · v_i
```
"多头"就是用 H 组独立的 (q,k,v)（DS4：64 头），各算各的，再拼起来。

**（2）MLA：把 KV 压成潜在向量。** 标准 MHA 每个头都要存自己的 k、v（64 头 × 512 维 × 2 =
65536 浮点/token/层！）。MLA 的洞察：**KV 不必每头独立，可以共用一个被严重压缩的"潜在
表示"**。看 `layer_kv_projection_normed_one`（`ds4.c:4705`）：
```
normed[4096] --attn_kv(Q8_0)--> raw[512] --RMSNorm--> kv[512]
```
**64 个头共用 1 个 512 维的 KV 头**（`DS4_N_HEAD_KV=1`，`ds4.c:91`）。也就是说，无论多少头，
每层每 token 只缓存一个 512 维向量——KV cache 直接小了 64 倍。Q 也类似地低秩压缩
（`ds4.c:4668`）：先投到 1024 维潜在向量、RMSNorm、再投回 64×512。

Q 为什么要"先降再升"？因为 64×512=32768 维太宽，直接从 4096 投影参数量爆炸；中间用 1024
维瓶颈降参。这正是 DeepSeek-V2 论文 MLA 的核心。

**（3）Tail-only RoPE。** 位置编码告诉模型"token 在第几位"。RoPE（旋转位置编码）的做法：
把向量两两配对，按位置 m 旋转一个角度 θ_m：
```
对第 k 对：(x_{2k}, x_{2k+1}) ← R(m·θ_k) · (x_{2k}, x_{2k+1})
```
旋转角度随 k 增大而减小（低频→高频），让模型对不同相对距离有不同分辨率。

DS4 的特别之处（看 `DS4_N_ROT=64`，`ds4.c:94` + `rope_tail_layer_inplace`，`ds4.c:4830`）：
512 维的头**只对前 64 维做 RoPE**（"tail"指这段被旋转的尾巴），后 448 维不旋转。为什么？
因为 KV 是 64 头共用的潜在向量，只有"带位置的尾巴"部分需要每位置不同，其余部分是位置无关
的纯语义压缩——这样既保留了 RoPE 的距离感知，又让大部分 KV 维度可以高效复用/压缩。
注意 `ds4.c:7659` 还对注意力输出 `heads` 做了**逆 RoPE**（`inverse=true`）：把旋转过的部分
转回来，这是 DS4 特有的输出处理。

**（4）FP8 KV 量化。** 那段不被 RoPE 旋转的 KV，进一步用 e4m3 FP8 存
（`dsv4_fp8_kv_quantize_row_inplace_cpu`，`ds4.c:1635`，还原表 `ds4.c:1590`）。4 字节 float
→ 1 字节 FP8，再砍一半。解码时再还原成 f16。

**（5）滑窗 KV Cache + Attention Sink。** `DS4_N_SWA=128`（`ds4.c:103`）：最近 128 个 token
的 KV 全量保存在一个**环形缓冲**（`kv_cache_push_raw`，`ds4.c:6390`，ring buffer）里，新的
顶掉最老的。那被顶掉的"远古 token"就彻底丢了吗？这里有个巧妙设计：**Attention Sink**
（`attn_sinks`，`ds4.c:4976`）。它给每个头预留一个**可学习的"槽位"logit**，作为 softmax 分
母里的一个固定项——即使早期 token 的实际 KV 被滑窗挤掉，sink 充当一个"软占位"，让注意力
分布不会塌缩（这是 StreamingLLM 的关键发现）。看 `ds4.c:4984`：`max_score = sinks[h]`、
`denom = expf(sinks[h]-max)`——sink 直接参与 softmax 归一化。更早的历史则交给阶段 6 的
压缩缓存兜底。

### 5.3 权威学习资料

1. **DeepSeek-AI, 2024, "DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts
   Language Model"**（arXiv:2405.04434）— **MLA 的原始论文**。必读到能讲清"KV 压成潜在向量
   → 缓存骤减"的完整推导。这是本阶段第一权威。
2. **Su et al., 2021, "RoFormer: Enhanced Transformer with Rotary Position Embedding"
   （RoPE）** — 旋转位置编码的出处。读到能写出旋转矩阵公式。再配 DeepSeek 对"部分维度 RoPE"
   的处理（low-rank RoPE）一起理解。
3. **Xiao et al., 2023, "Efficient Streaming Language Models with Attention Sinks"
   （StreamingLLM）**（arXiv:2309.17453）— 滑窗 + attention sink 的出处，解释 `attn_sinks`
   为什么能让长生成不崩溃。

### 5.4 复刻任务

**阅读**：
- `ds4.c:4656`（"Attention Projections, RoPE, and Attention Output"整节）：Q 低秩投影
  （`ds4.c:4668`）、KV 投影（`ds4.c:4705`）、`rope_tail_layer_inplace`（`ds4.c:4830`）。
- `ds4.c:4968` 起 单头注意力（含 sink 的 softmax，`ds4.c:4976`）。
- `ds4.c:6144` KV cache 结构（`ds4_layer_cache`，`ds4.c:6154`）、`kv_cache_push_raw`
  （`ds4.c:6390`，环形缓冲逻辑）。
- `ds4.c:1635` `dsv4_fp8_kv_quantize_row_inplace_cpu` + `ds4.c:1590` FP8 还原表。
- `ds4.c:7570–7660`：`layer_forward_raw_swa_one` 里的注意力段（Q 投影 → KV 投影 → RoPE →
  FP8 量化 → push cache → 注意力求和 → 逆 RoPE → output 投影）。

**手写（Python + numpy，玩具版）**：
1. 标准 MHA：64 头 × 512 维的注意力，配朴素 KV cache（全保留）。先跑通单层单 token。
2. 改造成 MLA：KV 只存 1 个 512 维潜在向量；Q 用"4096→1024→32768"低秩投影。
3. 加 tail-only RoPE（前 64 维旋转）+ attention sink。
4. 把朴素 KV cache 换成"128 滑窗环形 + sink"。验证：生成 200 个 token 时，KV cache 大小
   不再增长（被滑窗封顶）。

**期望结果**：你的玩具版能算出和"朴素全保留 MHA"足够接近的注意力输出（在 128 窗口内），
同时 KV cache 内存随长度增长被严格封顶。理解每一步省了多少内存。

### 5.5 自检清单

1. 标准 MHA 每层每 token 要缓存多少浮点？MLA 呢？省了多少倍？写出计算。
2. 为什么 Q 要"先投到 1024 维、再投回 64×512"，而不直接 4096→32768？
3. Tail-only RoPE 只旋转前 64 维。如果不旋转的那 448 维也想"带位置"，会和"KV 64 头共用"
   产生什么冲突？（提示：共用 KV 要求大部分维度位置无关）
4. 假设生成到第 500 个 token，滑窗只留最近 128 个。第 10 个 token 的信息还能被注意到吗？
   sink 在这里扮演什么角色？

---

## 阶段 6：压缩 KV 缓存 + Ratio-4 索引器（长上下文的真正杀招）

> 📌 上一阶段的滑窗只保留最近 128 个 token。那"1M 上下文"是怎么做到的？答案就在本阶段。
> 这是 ds4 最独特、也最值得深究的长上下文机制。

### 6.1 技术问题描述

滑窗（128）+ sink 解决了"不塌缩"，但模型等于"只看最近 128 个 token"——长文档检索、长对话
就废了。我们需要一种办法：把"滑窗之外的远古历史"**高度压缩**后仍然可被注意力访问，且压缩
后的总量随长度只缓慢增长。DS4 的方案是 **ratio-4 压缩 + 索引器注意力**。

### 6.2 核心理念讲解

**（1）Ratio-N 压缩缓存（compressor）。** 想法：每来 `ratio`（如 4）个新 token，用一个
**学习到的"压缩器"**把它们"池化"成 1 个压缩行存进 `comp_cache`。压缩器不是简单平均，而是
带**可学习门控的加权和**：每个维度配一个 score，用 softmax 决定这 4 个 token 在该维度上各
占多少比重（`ds4.c:6457` 注释："Pool the current compression window with a softmax over
per-dimension scores"）。

看 `compressor_decode_one_decode_scratch`（`ds4.c:7596` 调用）：它维护两个滚动状态
`state_kv` / `state_score`（`ds4.c:6163`），每处理一个 token 更新状态，每攒满 `ratio` 个就
吐出一个压缩行，`kv_cache_push_comp`（`ds4.c:7609`）。压缩行还自带 APE（绝对位置编码）和
RMSNorm，让模型知道这个压缩行大致对应原始哪个位置区间。

于是 KV cache 现在有两部分：①最近的 raw SWA 行（精确，最多 128）；②历史压缩行（粗糙，
约 长度/ratio 个）。注意力对两者都算（`layer_attention_mixed_one`，`ds4.c:7648`）。

**（2）Ratio-4 索引器（indexer）：压缩行还是太多怎么办？** 100 万 token / 4 = 25 万压缩行，
逐个算注意力还是太慢。DS4 再上一招：给压缩行配一个**轻量"索引器"**，用它**挑选**当前
query 最该看的少数压缩行，其余跳过（sparse attention）。

看 `DS4_N_INDEXER_HEAD=64`、`DS4_N_INDEXER_HEAD_DIM=128`、`DS4_N_INDEXER_TOP_K=512`
（`ds4.c:104–106`）：索引器是一组独立的小 head（64 头 × 128 维），它对压缩行打分
（`ds4_gpu_indexer_scores_*`，`ds4_gpu.h:87`），取 top-512 个允许被注意的行，生成一个
`comp_mask`（`indexer_allowed_decode_one`，`ds4.c:7636`）。正式注意力只对这些被选中的压缩行
求和（`ds4.c:7648` 传入 `comp_allowed`）。

直觉：**滑窗看"近处的细节"，压缩行看"远处的梗概"，索引器像图书目录，告诉注意力"哪几页梗概
值得翻"**。三者叠加，既精确（近处）又长远（远处可检索），且计算量被 top-k 钉死，不随长度
爆炸。这就是 1M 上下文的工程密码。

**（3）压缩比为什么是 ratio=4？** `cache->compress_ratio`（`ds4.c:6159`）。4 是该模型训练时
固化的：每 4 个 token 压 1 行。比值小→压缩少、质量高但缓存大；比值大→缓存小但丢信息多。
DS4 的 imatrix + 2bit 让缓存进一步被压到能落盘（README "Disk KV Cache"：1M 上下文约 26GB）。

### 6.3 权威学习资料

1. **DeepSeek-V2 / V3 Technical Report（架构章节）** — 压缩 KV 与 MLA 的官方出处。重点读
   它如何把 KV 压成潜在向量并维持长上下文质量。
2. **SnapKV（Li et al., 2024 "SnapKV: LLM Knows What You are Looking for Before Generation"）
   / H2O（Zhang et al., 2023 "H2O: Heavy-Hitter Oracle for Efficient Generative Inference"）**
   — KV 压缩与"挑选重要 KV"的代表性工作。对照理解 DS4 索引器的"top-k 选择"思想。
3. **YaRN（Peng et al., 2023 "YaRN: Efficient Context Window Extension"）+ RoPE 缩放相关**
   — 理解长上下文下位置编码外推与压缩行的位置表示。也可见 NTK-aware scaling 讨论。

### 6.4 复刻任务

**阅读**：
- `ds4.c:6144` 整节，重点是 `ds4_layer_cache`（raw + comp + index 三套缓存，`ds4.c:6154`）、
  `compressor_decode_one_decode_scratch`、`kv_cache_push_comp`。
- `ds4.c:6457` 池化逻辑（per-dimension softmax 加权）。
- `ds4.c:6940` 起 索引器打分 + top-k 选择（`top_k`，`ds4.c:6955`）。
- `ds4.c:7594–7655`：`layer_forward_raw_swa_one` 里压缩 + 索引器 + 混合注意力的完整编排。
- `ds4_gpu.h:48–125`（"Embeddings and Indexer Helpers"）与 `:304–460`（"KV Compression and
  Attention"）：GPU 侧同名 kernel 接口。

**手写（玩具版，在阶段 5 基础上扩展）**：
1. 给 KV cache 加 `comp_cache`：每 4 个 token 用门控 softmax 池化出 1 个压缩行。压缩器
   gate 先用随机权重，跑通流程。
2. 实现"混合注意力"：对 raw SWA 行 + 全部压缩行都算注意力。
3. 加索引器：用一组小 head 给压缩行打分，取 top-k（如 32）生成 mask，正式注意力只看被选行。
4. 测量：固定 query，逐步把上下文从 128 涨到 4096，记录"注意力计算量"——验证它被 top-k
   钉死、不随长度线性增长。

**期望结果**：玩具版能在 4096 长度下，注意力 FLOPs 远低于"全保留朴素"版本，而 query 对
"远处某个关键 token"仍有响应（用人工埋点验证检索性）。

### 6.5 自检清单

1. 压缩行的"门控 softmax 池化"和简单平均有什么区别？为什么按"每个维度独立算 score"而不是
   一个标量权重？
2. 滑窗、压缩行、索引器，三者各负责"看多远/多细"？如果一个长文档的关键信息在 5000 个
   token 之前，它经过了哪几层机制才能被注意到？
3. 索引器 top-k 为什么能省计算？如果 top-k 设成"全部压缩行"，退化成什么？
4. 1M 上下文下，raw SWA 行、压缩行、索引器分别大约有多少？为什么总缓存能压到约 26GB？

---

## 阶段 7：混合专家 FFN（MoE）—— 路由、Top-K、共享专家、SwiGLU

> 📌 注意力负责"看历史"，FFN 负责"记知识"。MoE 是"用少量参数代价换海量知识容量"的关键。
> 本阶段理解后，整个"一层"的两大子层就都补齐了。

### 7.1 技术问题描述

标准 FFN 是一个固定的两层 MLP（升维 → 激活 → 降维）。容量要大就得升维很多、参数暴涨。
DS4 总参数 284B，但 DeepSeek V4 Flash 的卖点之一是"激活参数少"——靠 MoE：模型里堆 256 个
专家 FFN，但**每个 token 只激活其中 6 个**（`DS4_N_EXPERT=256`、`DS4_N_EXPERT_USED=6`，
`ds4.c:98-99`）。这样总知识容量 ≈ 256 个专家，但每次计算量 ≈ 6 个专家，又快又大。

要解决的问题：①怎么决定"这个 token 该走哪 6 个专家"（路由）；②怎么让 256 个专家不爆内存
（2bit 量化，阶段 3 已铺好）；③怎么训练时让负载均衡（不能所有 token 都挤去同几个专家）。

### 7.2 核心理念讲解

**（1）Router + Top-K 路由。** 每个 token 先过一个小的 `router` 线性层，得到 256 个分数
（每个专家的"契合度"），取分数最高的 6 个（`topk_desc`，`ds4.c:5344`）。被选中的 6 个专家
各跑一遍 FFN，输出按路由分数加权求和（归一化，`ds4.c:5346-5354`）。没选中的 250 个专家
这次完全不计算、不读权重——这就是"稀疏激活"省算力的本质。

**（2）共享专家（shared expert）。** 不是所有 FFN 都稀疏。DS4 每层还有 1 个**始终激活**的
共享专家（`DS4_N_EXPERT_SHARED=1`，`ds4.c:100`），它对每个 token 都跑（`layer_shared_ffn_one`，
`ds4.c:5108`）。直觉：路由专家放"专门化、罕见"的知识，共享专家放"通用、每个 token 都要"
的知识。两者输出相加（`ds4.c:5384` 的 `out` 累加 + 共享专家结果）。

**（3）SwiGLU 激活。** 专家内部不是普通 ReLU FFN，而是 SwiGLU（`swiglu`，`ds4.c:5094`）：
```
FFN(x) = (Swish(gate·x)) ⊙ (up·x) ;  然后 down·(结果)
```
即两条平行投影 gate / up，gate 过 Swish（SiLU）再与 up 逐元素相乘，再降维。GLU 类激活
（Shazeer 2020）比 ReLU 表现更好，已成现代模型标配。DS4 还对 gate/up 做了 `clamp`（
`DS4_SWIGLU_CLAMP_EXP`）防止数值爆炸。

**（4）负载均衡与"无辅助损失"路由。** 经典 MoE 用一个额外的 loss 强制专家负载均衡
（Switch Transformer）。DeepSeek 改成 **auxiliary-loss-free**：给每个专家一个可学习 bias
（`ffn_exp_probs_b`，`ds4.c:5339`），加到路由分数上再 top-k，bias 在训练时被动态调整以平衡
负载——推理时直接用学好的 bias，零额外 loss。`ds4.c:5334` 注释很清楚。

DS4 还支持一种 **hash 路由**（`layer_hash_selected_experts`，`ds4.c:5388`，`DS4_N_HASH_LAYER=3`）：
部分层用 token id 的哈希固定选专家，跳过 router——更省、更确定（用于特定层）。

**（5）专家的 2bit 点积。** 阶段 3 说过：路由专家 gate/up 是 IQ2_XXS、down 是 Q2_K。所以
`layer_routed_moe_one`（`ds4.c:5361`）里调用的是专门的 2bit 点积 kernel：
`matvec_iq2_xxs_experts_mid_prequant`（`ds4.c:5395`）+ `matvec_q2_k_experts_accum_prequant`
（`ds4.c:5408`）。激活先量化成 Q8_K（`ds4_quantize_row_q8_K`，`ds4.c:5385`），再做整数点积。

### 7.3 权威学习资料

1. **Shazeer et al., 2017, "Outrageously Large Neural Networks: The Sparsely-Gated
   Mixture-of-Experts Layer"** — MoE 开山之作，讲 top-k 路由与负载均衡。
2. **Fedus et al., 2022, "Switch Transformers: Scaling to Trillion Parameter Models"**
   + **DeepSeek-V3 Technical Report**（auxiliary-loss-free 负载均衡）— 一个讲清"单专家
   top-1/2 稀疏"，一个讲清 DeepSeek 的"无辅助损失 bias 路由"（本模型直接继承）。
3. **Shazeer, 2020, "GLU Variants Improve Transformer"** — SwiGLU 出处。读到能写出
   SwiGLU 公式并说明为何优于 ReLU FFN。（Mixtral 模型卡也是 MoE+SwiGLU 的好案例。）

### 7.4 复刻任务

**阅读**：
- `ds4.c:5075`（"Mixture-of-Experts FFN"整节）：`swiglu`（`ds4.c:5094`）、共享专家
  （`ds4.c:5108`）、`layer_router_probs_one` / `layer_topk_selected_experts_from_probs`
  （`ds4.c:5329`，含 bias 路由）、`layer_routed_moe_one`（`ds4.c:5361`，2bit 专家点积）。
- `ds4_gpu.h:562–678`（"Router, Shared Expert, and Routed MoE"）：GPU 侧 `ds4_gpu_routed_moe_*`。
- `metal/moe.metal`（1737 行）：Metal 上的 MoE kernel，对照 CPU 理解并行化。

**手写（玩具版）**：
1. 实现一个 dense SwiGLU FFN（gate/up/down 用随机 f16 矩阵）。
2. 扩成 MoE：8 个专家（玩具规模），router 出 8 个分数 → top-2 → 加权求和。
3. 加 1 个共享专家（始终激活）。验证输出 = Σ(路由专家·权重) + 共享专家。
4. 加 router bias，观察：调大某专家 bias 后，它被选中频率上升（模拟负载均衡）。

**期望结果**：玩具 MoE 在"激活参数 ≈ 2 专家 + 1 共享"的前提下，计算量明显小于"8 专家全开
的 dense"版，输出形状正确。

### 7.5 自检清单

1. 256 个专家只激活 6 个，"省"的是计算量还是参数量？模型总参数和"每 token 激活参数"分别
   由什么决定？
2. 共享专家和路由专家为什么不能合并成一个"大 dense FFN"？（提示：容量 vs 计算量权衡）
3. 写出 SwiGLU 公式。如果去掉 Swish、直接 `gate ⊙ up`，会损失什么？
4. DeepSeek 的"无辅助损失 bias 路由"相对 Switch Transformer 的辅助损失，推理时有什么
   好处？

---

## 阶段 8：自回归生成主循环（Prefill + Decode）与采样策略

> 📌 把阶段 1–7 的零件全部组装起来：让引擎真正"生成文本"。这是初学者第一次得到一个
> 完整可跑的推理引擎的里程碑，**强烈建议在本阶段得到一个能在 CPU 上逐 token 吐字的玩具版**。

### 8.1 技术问题描述

LLM 生成是**自回归**的：给一段 prompt，模型预测下一个 token；把新 token 接到末尾，再预测
下一个……如此循环。这里有两个性能截然不同的阶段：
- **Prefill（预填充）**：一次性吃下整个 prompt，并行算出每个位置的 KV。这是"批处理"，吞吐高。
- **Decode（解码）**：每次只算 1 个新 token，复用已算好的 KV cache。这是"逐 token"，吞吐低但
  不可省。

还要解决：①如何避免每步重算全部历史（靠 KV cache）；②预填充太大时如何分块（chunked
prefill）；③从模型输出的 logits（129280 维概率）里"挑"出下一个 token 的采样策略。

### 8.2 核心理念讲解

**（1）Prefill vs Decode 的本质区别。** Prefill 时有 T 个 token 同时算，注意力是 T×T 的
下三角矩阵（每个位置只看它之前的）。Decode 时只有 1 个新 token，注意力是 1×当前长度
（新 query 对所有历史 KV）。两者的算子形状不同，所以 DS4 有两套路径：
`forward_first_token_cpu` / prefill batch（`ds4.c:7980`、`:7784`）与 decode
（`forward_token_raw_swa_cpu_decode_scratch`，`ds4.c:7703`）。

**（2）KV cache 让 decode 不重算。** 关键洞察：decode 时，新 token 只需把自己的 K/V 追加进
cache（`kv_cache_push_raw`），然后只对"新 q × 全部历史 KV"做一次注意力。历史 token 的 KV
已经在 cache 里，绝不再重算它们的前向。这就是阶段 5/6 辛苦维护 cache 的回报。

**（3）Chunked prefill（分块预填充）。** prompt 几万 token 时，一次性 T×T 注意力内存爆炸。
DS4 把 prefill 切成 chunk（默认 2048，`ds4_default_prefill_cap_for_prompt`，`ds4.c:6184`），
一块一块喂，每块产生的 KV 追加进 cache。对外看像一次 prefill，内部是多次小批处理。

**（4）Logits → 概率 → 采样。** 模型最后一层输出 129280 维 `logits`（未归一化分数）。
- **softmax** 转成概率：`p_i = exp(logit_i) / Σexp(logit_j)`。
- **温度 T**：先除以 T 再 softmax。T→0 变尖锐（趋近 argmax），T→∞ 变均匀。直觉：T 控制
  "创造性 vs 确定性"。
- **采样策略**（见 `sample_top_p_min_p`，`ds4.c:15237`）：
  - **argmax（贪心）**：永远选概率最大。确定但重复。`sample_argmax`（`ds4.c:15088`）。
  - **top-k**：只在概率最高的 k 个里采样。
  - **top-p（nucleus）**：选累计概率达到 p 的最小集合，在其中按概率采样（`ds4.c:15287`）。
  - **min-p**：丢弃概率低于"最大概率 × min_p"的 token（`ds4.c:15279`）。DS4 默认 `min_p=0.05`
    （`ds4.h:55`），README 说"以相对概率而非 nucleus 质量过滤"——更稳地砍掉长尾噪声。
- DS4 把这几招**组合**：先 top-k（可选）→ 算概率 → 同时用 top-p 和 min-p 过滤 → 在幸存者里
  按概率采样（`ds4.c:15280-15296`）。

**（5）数值稳定：log-sum-exp。** softmax 不能直接 `exp(logit)`（会溢出）。先减去最大值
`max_logit`：`p_i = exp(logit_i − max) / Σexp(logit_j − max)`。看 `ds4.c:15271-15276`。

**（6）停止条件。** 生成到 EOS（结束符）token、或达到 `n_predict`、或填满 ctx_size 就停
（`ds4.h:147` `ds4_token_eos`）。

**（7）整体生成循环**（`generate_raw_swa_cpu`，`ds4.c:15331`）：
```
tokenize(prompt) → ids[]
prefill: 对 ids 分 chunk 跑前向，每步 push KV cache     [ds4.c:15357+]
循环 n_predict 次:
    用最后位置 logits 采样出 next_token                  [sample_top_p_min_p]
    输出 next_token 的文本（emit 回调）                  [ds4.h:76]
    把 next_token 当新输入，跑一步 decode（push cache）   [forward_token_raw_swa_cpu_decode_scratch]
    若 next_token == EOS 则停
```

### 8.3 权威学习资料

1. **Holtzman et al., 2020, "The Curious Case of Neural Text Degeneration"（nucleus / top-p
   sampling）**（arXiv:1904.09751）— 必读，讲清为什么贪心/beam 会退化、top-p 为何更好。
2. **"min_p" sampling 讨论**（搜 `min_p sampling`，如 MiniMax / NousResearch 博客）+
   **Fan et al., 2018 "Hierarchical Neural Story Generation"（top-k sampling 出处）**
   — 理解 min-p 相对 top-p 的优势，以及 top-k 的局限。
3. **vLLM 博客 / "How to scale LLM serving" 类综述**（搜 `prefill decode disaggregation`、
   `chunked prefill`）— 理解 prefill 与 decode 两个阶段的性能差异、为什么 chunked prefill
   能省内存。（进阶可读 vLLM/PagedAttention 论文，但留到阶段 10。）

### 8.4 复刻任务

**阅读**：
- `ds4.c:15331` `generate_raw_swa_cpu`：**完整生成主循环**，看 prefill chunk + decode 循环。
- `ds4.c:7703` `forward_token_raw_swa_cpu_decode_scratch`：单 token decode（调
  `layer_forward_raw_swa_one` × 43 层 + 末层 logits 投影）。
- `ds4.c:7784` prefill batch：分块预填充逻辑（`ds4.c:7887` chunk 初始化）。
- `ds4.c:15088` `sample_argmax`、`ds4.c:15237` `sample_top_p_min_p`：采样全家族。
- `ds4.h:107` `ds4_engine_generate_argmax`、`ds4.h:174` `ds4_session_sample`：对外 API。
- `ds4_cli.c:528/697`：CLI 怎么把 emit 的 token 拼成文本流式打印。

**手写（玩具版，把阶段 4–7 的玩具层串起来）**：
1. 实现一个"玩具 Transformer"（2 层、小维度、随机权重，但形状流程全真），能做 prefill + decode。
2. 加 KV cache：decode 时不重算历史。验证"带 cache"和"不带 cache（每步全重算）"输出一致。
3. 实现 `sample(logits, temperature, top_p, min_p)`：含 log-sum-exp 数值稳定。
4. 实现完整生成循环：prompt → prefill → 循环 decode+采样 → 遇 EOS 停，边算边打印。
   （权重随机，所以输出是无意义 token，但**流程必须正确**——这是关键里程碑。）

**期望结果**：你的玩具引擎能 `generate("Once upon a time")` 并逐 token 打印，KV cache 命中
正确（带/不带 cache 输出逐位一致），采样参数可调。

> 提示：到这一步你已经拥有一个"结构完整、能跑"的迷你推理引擎了。祝贺！剩下的阶段是
> **让它又对又快**。

### 8.5 自检清单

1. 为什么 prefill 和 decode 要用两套不同形状的算子？能不能用 decode 的"逐 token"方式做
   prefill？代价是什么？
2. 如果 KV cache 实现有 bug（比如漏存了某层），decode 输出会和 prefill 输出在哪里分叉？
   设计一个测试来抓住它。
3. 写出带温度的 softmax，并解释 T=0.1、T=1、T=10 时输出分布的差别。为什么采样前要减
   `max_logit`？
4. DS4 同时用 top-p 和 min-p 过滤。两者各砍掉什么样的 token？只用其中一个会有什么问题？

---

## 阶段 9：GPU 加速 —— 把 CPU 参考移植成 Metal/CUDA 计算图

> 📌 CPU 参考虽正确，但慢（百万 token 要算几小时）。本阶段把每个标量算子换成 GPU kernel。
> 阅读为主、手写门槛高，建议做"伪代码 + 一个 kernel 原型"。

### 9.1 技术问题描述

GPU 有几千个并行核心，要把"逐元素、逐行"的标量循环变成"成千上万线程并行"的 kernel。难点：
①**数据布局**——量化块、KV 行要按 GPU 访存友好的方式排布；②**kernel 编排（计算图）**——43
层 × 几十种算子，要按依赖顺序调度、张量尽量常驻显存；③**精度对齐**——GPU 算的每一步都要和
CPU 参考逐 bit 或近 bit 一致（DS4 有专门的诊断对比，`ds4.c:10196`、`:14196`）。

DS4 的设计哲学（`AGENT.md`）："production path 是 whole-model Metal 图推理；CPU 后端只作参考/
调试"。GPU 是真正生产路径。

### 9.2 核心理念讲解

**（1）为什么 GPU 快？** CPU 几个核心、每核强（低延迟）；GPU 上万核心、每核弱（高吞吐）。
LLM 推理主要是**大量矩阵乘**，天然高度并行。把"4096 维向量点积"拆给几百个线程同时算，能比
CPU 快几十倍。但要注意：①数据要从内存搬到显存（有传输开销）；②kernel 启动有开销，所以要把
小 kernel **融合（fuse）** 成大 kernel。

**（2）抽象：ds4_gpu_tensor 与命令缓冲。** `ds4_gpu.h:16` 定义了一个不透明的 device tensor：
激活、KV 状态、scratch 都**常驻显存**，跨整个 prefill/decode 序列复用。CPU 只在边界（输入
token、输出 logits）做拷贝。命令模型：`ds4_gpu_begin_commands` → 调一堆 kernel →
`ds4_gpu_end_commands`（`ds4_gpu.h:34-37`），把一串算子排进一次提交。

**（3）算子分类（对应 GPU API 分节）。** `ds4_gpu.h` 把 kernel 按职责分块：
- 张量/命令生命周期（`:7`）、embedding/indexer 辅助（`:48`）；
- 稠密投影 / RMSNorm / RoPE / KV 舍入（`:126`）—— 对应阶段 5 的投影；
- KV 压缩与注意力（`:304`）—— 对应阶段 6；
- Router / 共享专家 / 路由 MoE（`:562`）—— 对应阶段 7；
- Hyper-Connection kernel（`:679`）—— 对应阶段 4。

每个 `ds4_gpu_*_tensor` 函数就是"CPU 标量函数的 GPU 版"。例如 `ds4_gpu_routed_moe_one_tensor`
（`ds4_gpu.h:625`）↔ `layer_routed_moe_one`（`ds4.c:5361`）。

**（4）融合 kernel 举例。** `ds4_gpu_hc_split_weighted_sum_norm_tensor`（`ds4_gpu.h:728`）把
"HC split + 加权求和 + RMSNorm"三个小算子合成一个 kernel，省掉中间结果的显存读写。这是
GPU 编程的核心优化手段：**访存往往比计算更贵**，少读写中间张量比少算几个乘加更值。

**（5）FlashAttention 思想。** 朴素注意力要把整个 N×N 的注意力矩阵写回显存，O(N²) 内存。
FlashAttention 把它切成小块在 SRAM（片上高速缓存）里算完、只写最终结果，内存 O(N)。
`metal/flash_attn.metal`（1426 行）就是 DS4 的 flash attention 实现。对 decode（每步只 1 个
query）和 prefill（T 个 query）各有专门 kernel。

**（6）诊断对比（CPU ↔ GPU 对齐）。** GPU kernel 最容易出隐蔽 bug（混叠、舍入、布局错位）。
DS4 有一整套把 GPU 中间张量拷回、和 CPU 参考逐元素比对的代码（`ds4.c:10196`
"Metal Diagnostic Comparisons"、`:14196` imatrix 对比、`:10772` argmax 对比）。这是保证
"快但不能错"的护栏。

### 9.3 权威学习资料

1. **Dao et al., 2022, "FlashAttention: Fast and Memory-Efficient Exact Attention with
   IO-Awareness"**（arXiv:2205.14135）— 必读，讲清"为什么访存比计算贵、tiling/分块怎么省"。
   `metal/flash_attn.metal` 的理论基石。
2. **Apple "Metal Shading Language Specification" + "Metal Best Practices" 官方文档**
   （若用 Metal）/ **NVIDIA "CUDA C++ Programming Guide" + "Optimizing CUDA"**
   （若用 CUDA）— 一手编程模型资料。读到能写一个简单的逐元素 kernel 并理解 grid/block/
   thread、shared memory、barrier。
3. **Milakov & Gimelshein, 2018, "Online normalizer calculation for softmax"** — 在线 softmax
   算法，FlashAttention 的关键技术之一，理解后能自己实现数值稳定的并行 softmax。

### 9.4 复刻任务

**阅读**：
- `ds4_gpu.h` 全文：建立"算子 ↔ GPU API"映射表。
- `ds4.c:8135`（"Metal Release Graph State"）、`:8683`（"Metal Release Graph Allocation"）、
  `:10799`（"Metal Release Decode and Prefill"）：**计算图调度器**——看它怎么按层、按算子顺序
  调 `ds4_gpu_*`，怎么让张量常驻。
- `ds4.c:10196`（"Metal Diagnostic Comparisons"）：CPU↔GPU 对齐机制。
- 选一个 kernel 深读：`metal/dsv4_hc.metal` 或 `metal/moe.metal` 或 `metal/flash_attn.metal`。
- `ds4_cuda.cu` 的同名 CUDA 实现（如 `ds4_gpu_matmul_q8_0_tensor`，`ds4_cuda.cu:5951`），
  对比 Metal/CUDA 两种写法。

**手写（门槛较高，量力而行）**：
1. 写一个最小 Metal/CUDA kernel：向量加法，或 RMSNorm。跑通"提交命令→读回结果"全流程。
2.（伪代码 + 原型）挑一个算子（如 Q8_0 matvec），用伪代码设计它的并行维度（按输出行分线程）、
   shared memory 用法，再实现一个简化版。
3. 给你的玩具引擎（阶段 8）写一个"GPU decode 一层"的原型 kernel，和 CPU 版对比输出。

**期望结果**：能独立读懂 `metal/*.metal` 里至少一个非平凡 kernel，并解释它的并行维度与访存
模式；能手写一个简单 kernel 并正确读回结果。

> 提示：GPU 编程曲线陡，**先吃透一个 kernel 比囫囵看十个强**。从 `metal/norm.metal`（153 行，
> 最简单）开始，再啃 `dsv4_rope.metal` → `dsv4_hc.metal` → `flash_attn.metal`。

### 9.5 自检清单

1. GPU kernel 为什么要把多个小算子融合？融合省的是计算时间还是访存时间？
2. FlashAttention 相对朴素注意力，省的是显存还是计算量？它是"精确"还是"近似"的？
3. 如果一个 GPU kernel 跑得很快但输出和 CPU 参考对不上，DS4 用什么机制抓住它？你会优先
   怀疑哪几类 bug？
4. decode（1 个 query）和 prefill（T 个 query）的注意力 kernel 形状有什么不同？为什么不能
   共用同一个？

---

## 阶段 10：服务层 —— HTTP API、磁盘 KV 持久化、投机解码、工具调用

> 📌 最后一阶段把"能跑的引擎"变成"能用的服务"。完成后你将理解一个完整本地 LLM 产品的全貌。

### 10.1 技术问题描述

一个裸引擎只暴露 C API（`ds4.h`）。但要被 opencode、Claude Code、Codex 这类 agent 用，需要：
①**HTTP API**（OpenAI / Anthropic / Responses 三套兼容协议 + SSE 流式）；②**状态复用**
（agent 每次把整段对话重发，服务器要识别"已算过的前缀"避免重复 prefill）；③**KV 落盘**
（重启后能恢复长上下文 checkpoint）；④**投机解码**（用小草稿模型猜几个 token、大模型一次验证，
提速）；⑤**工具调用**（把模型的 DSML 工具调用文本映射回结构化 JSON）。

### 10.2 核心理念讲解

**（1）OpenAI/Anthropic 兼容 API + 流式。** `ds4_server.c` 实现了 `/v1/chat/completions`、
`/v1/messages`、`/v1/responses` 等。请求解析与 socket 在**客户端线程**，但推理本身通过一个
**单一图工作线程串行化**（README："inference itself is serialized through one graph worker"）。
流式用 SSE（Server-Sent Events），token 一边生成一边推给客户端，体验远好于"全部生成完再返回"。
思考模式下，reasoning 内容按各 API 原生格式单独流式（不混进正文）。

**（2）前缀复用（prefix reuse）。** Agent 客户端是无状态的：每次把整个对话历史重发。但本次
请求的 prompt 往往是上一次的"前缀 + 几个新 token"。`ds4_session_sync`（`ds4.h:166`）会算出
新 prompt 与当前 live checkpoint 的**最长公共前缀**（`ds4_session_common_prefix`，`:171`），
只对**新增后缀**做 prefill，历史 KV 直接复用。这正是阶段 5/6 KV cache 的产品化红利。

**（3）磁盘 KV Cache（重启可恢复）。** 内存里只有**一个** live KV checkpoint（RAM 紧张）。
为了让别的会话、或重启后的会话也能复用，DS4 把 checkpoint 写盘：`<sha1>.kv` 文件（README
"Disk KV Cache"）。文件结构：固定头（KVC magic）+ 渲染文本（人可读 + 当作缓存键）+ DS4 会话
载荷（token id、logits、各层 raw/comp/index KV 行）。用普通 `read/write` 而非 mmap，避免给
已经 mmap 了模型的进程再叠 VM 映射。载荷格式见 `ds4.c:15736`（"Session Snapshot Payloads"）与
README 的字段表。

**（4）投机解码（Speculative Decoding / MTP）。** 大模型 decode 每步只出 1 个 token，GPU 利用
率低。思路：用一个**小草稿模型**（DS4 用 MTP block，`--mtp`）一次性猜 k 个 token，大模型对这
k 个一起验证（一次 prefill k 个位置），接受匹配的最长前缀。命中则等于"一次前进多个 token"，
加速。看 `ds4_session_eval_speculative_argmax`（`ds4.c:17789`）注释里的状态机：提交目标 token →
MTP 递归草拟 → 目标图验证 → 接受前缀、miss 则回滚 Metal 状态。注意：MTP 是**草稿器**，最终
输出流仍由目标模型定义（`ds4.c:17810` 注释）。目前它是 correctness-gated 的轻微加速路径。

**（5）工具调用（DSML）。** DeepSeek 把工具调用编码成 DSML 文本（类似 XML）。挑战：agent
客户端回传的是规范化的 OpenAI/Anthropic JSON 工具对象，**如果服务器重新渲染时和模型当初
采样的字节不完全一致，KV 前缀就对不齐，前缀复用就失效**。两道防线（README "Tool call
handling"）：①**精确回放**——给每个工具调用一个不可猜的 ID，用 radix tree（`rax.c`）记下
"ID → 模型当初采样的 DSML 原文"，下次回传时直接用原文渲染；②**规范化**作后备。生成 DSML
语法时强制 `temperature=0`（保证可解析），但参数载荷用正常采样（避免长代码重复）。

### 10.3 权威学习资料

1. **Leviathan et al., 2023, "Fast Inference from Transformers via Speculative Decoding"
   （投机解码）**（arXiv:2211.17192）+ **Cai et al. "Medusa"** / **Li et al. "EAGLE"**
   — 投机解码的理论与改进。读到能讲清"草稿-验证-接受"循环与接受率/加速比关系。
2. **Kwon et al., 2023, "Efficient Memory Management for Large Language Model Serving with
   PagedAttention"（vLLM, SOSP）** — 生产级 LLM 服务的内存/调度圣经，理解 KV cache 管理、
   continuous batching、前缀复用的工业实践。
3. **OpenAI API Reference**（chat/completions、responses、streaming）+ **Anthropic Messages
   API** — 两套 wire 协议的官方规范，对照 `ds4_server.c` 的实现学。

### 10.4 复刻任务

**阅读**：
- `ds4_server.c`（很大，按主题跳读）：HTTP 解析与路由、`/v1/chat/completions` 处理、SSE 流式
  （搜 `stream`）、worker queue 串行化、前缀复用与缓存决策（README "Disk KV Cache" 涉及的函数）。
- `ds4.c:15736`（"Session Snapshot Payloads"）：`ds4_session_save_payload` /
  `load_payload`、`save_snapshot` / `load_snapshot`。对照 README 的 KVC/DSV4 字段表。
- `ds4.c:17789` `ds4_session_eval_speculative_argmax`：投机解码状态机。
- `ds4.h:166` `ds4_session_sync`、`:171` `ds4_session_common_prefix`、`:168`
  `ds4_session_rewrite_from_common`：前缀复用核心。
- `rax.c`：radix tree（工具 ID 精确回放的底层数据结构）。

**手写（玩具服务，在阶段 8 引擎外加一层）**：
1. 用 Python `http.server`/FastAPI 包一层你的玩具引擎：`POST /v1/chat/completions`（非流式先），
   返回生成文本的 JSON。
2. 加 SSE 流式：逐 token 生成时按 OpenAI `data:` 协议推送 `delta`。
3. 加"内存前缀复用"：维护一个 live session，新请求算公共前缀只 prefill 后缀（验证 token 数
   减少）。
4.（进阶）磁盘 checkpoint：把 session 序列化到文件，重启后能 load 回来。

**期望结果**：你的玩具服务能用 `curl` 发 chat 请求并流式收到逐 token 响应；同一对话第二轮
的 prefill token 数明显少于第一轮（前缀复用生效）。

### 10.5 自检清单

1. 为什么 DS4 server 只用一个 graph worker 串行推理，而不让多个请求并行 batch？
   （提示：RAM、KV cache 份数、实现复杂度权衡）
2. agent 把整段对话每次重发，前缀复用怎么让第二次请求几乎不重算？如果客户端把历史消息
   顺序换了一下，会发生什么？
3. 投机解码在什么条件下能加速？命中率低时它反而会变慢吗？为什么？
4. 工具调用的"精确回放"为什么必须用模型当初采样的 DSML 原文，而不能用 JSON 重新格式化？

---

## 学习路径总图

```
阶段1 BPE Tokenizer ────────┐ (文本↔id，入口出口)
                            │
阶段2 GGUF 解析 + mmap ─────┤ (权重怎么躺在磁盘/内存)
                            │
阶段3 量化 + 量化点积 ──────┤ (Q8_0/IQ2/Q2_K，省内存的根)
   ├────────────────────────┤
   │                        │
阶段4 Transformer 骨架 ────►│ (HC 4路残差、RMSNorm、一层骨架)
   │                        │
   ├─► 阶段5 MLA注意力 ─────┤ (低秩KV / tail-RoPE / FP8 / SWA / sink)
   │       │                │
   │       └─► 阶段6 压缩KV+索引器 ── (ratio-4 / top-k 长上下文)
   │
   └─► 阶段7 MoE FFN ─────── (router top-k / 共享专家 / SwiGLU / 2bit专家)
                │
阶段8 自回归生成+采样 ────── (prefill/decode / KV复用 / top-p/min-p)
        │   ▲
        │   └──── 阶段4-7 的零件在这里组装成"能跑的引擎"
        ▼
阶段9 GPU 加速图 ─────────── (Metal/CUDA kernel / FlashAttention / 融合)
        │
阶段10 服务层 ────────────── (HTTP API / 流式 / 前缀复用 / 磁盘KV / 投机解码 / 工具调用)
```

**依赖关系要点**：
- 1→2→3 是"数据与算子"地基，3 是后续所有 matmul 的前置。
- 4 是"骨架"，5/6（注意力侧）与 7（FFN 侧）各自挂在 4 的一次 HC pre/post 上。
- 8 把 4–7 串成可跑引擎；**8 是分水岭**，前面是"理解零件"，之后是"工程化与加速"。
- 9 把 8 的 CPU 参考换成 GPU 图；10 把 8/9 的引擎包成产品。
- 9 与 10 在依赖上彼此独立，可按兴趣先做任意一个，但**都依赖 8 先完成**。

---

## 进阶方向建议（10 个阶段全部完成后）

当你能独立复刻到这里，已经达到"熟悉一般 LLM 推理引擎技术"的水平。继续深入的方向：

1. **连续批处理（continuous batching）**：当前 server 单 worker 串行、不 batch 多请求。实现
   vLLM 式的"动态拼 batch + iteration-level scheduling"，是吞吐优化的下一个大台阶。读 vLLM
   论文 + PagedAttention。
2. **量化进阶**：研究 Q4_K、FP8（W8A8）、INT4 激活量化、per-channel 量化；试着给 ds4 加一种
   新量化格式（要同时改 CPU 参考 + Metal + CUDA 三处，是很好的系统训练）。
3. **更强的投机解码**：MTP 当前提速有限。实现 EAGLE/Medusa 式的多头草稿、树形验证
   （tree attention），把接受长度从 2 提到 4+。
4. **注意力 kernel 极致优化**：手写一个针对 MLA + 滑窗 + 压缩行的 fused decode kernel，
   挑战 FlashAttention-3 / FlashDecoding 的思想。
5. **多机/分布式**：DeepSeek V4 的 284B 在单机靠 2bit 勉强装下。研究 TP（张量并行）/ PP
   （流水并行）/ EP（专家并行），让大模型跨多 GPU/多机推理。
6. **KV cache 压缩进阶**：实现 H2O / SnapKV / KV-Run 等更激进的"按重要性丢弃"策略，或
   探索把压缩比从 ratio-4 推到 8/16 的可行性。
7. **可观测性与正确性工程**：深入 `tests/test-vectors`（官方 logits 对齐）、`ds4-eval`
   能力回归、imatrix 质量打分这条"正确性工程"链路——这是生产引擎区别于玩具的关键。
8. **端到端产品化**：把你的引擎接入一个真实 agent（opencode / 自写 CLI），跑长会话，体会
   磁盘 KV + 前缀复用 + 工具调用在真实负载下的行为。

> 导师寄语：这份路线的每一阶段都对应着一个真实、硬核的工程问题，而 ds4 这个仓库把它们用
> 极克制的 C 代码串成了一个能跑的产品。**按顺序、不跳步地走完，你会拥有从论文公式到生产
> 代码的完整肌肉记忆**。慢慢来，享受"第一次让模型吐出第一个 token"的成就感——那非常值得。

