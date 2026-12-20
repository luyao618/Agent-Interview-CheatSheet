---
id: engineering-0052
title: 批大小不变性（Batch Invariance）与确定性推理/零失配 RL（固定归约序算子、Fixed Split-Size 注意力与 TII 训练-推理不变性）是如何根治 Temperature=0 输出漂移与重要性采样爆炸的？
category: engineering
tags: [batch-invariance, deterministic-inference, vllm, zero-mismatch-rl, reinforce-zero, numerics]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型推理与 RL 系统面试题库（Question406/LLM-interview-handbook sys-batch-invariance 专题）扩展改编；Defeating Nondeterminism in LLM Inference（Thinking Machines Lab, DOI:10.64434/tml.20250910）、REINFORCE Zero（NVIDIA & Inferact）及 vllm-project/vllm、zero-mismatch-rl 源码核实（见参考）
status: published
updated: 2026-12-21
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-21
    updated: 2026-12-21
---

## 问题

在在线大模型推理服务（如 `vLLM`、`SGLang`）与大规模强化学习后训练（RLVR / Agentic RL）生产集群中，工程师经常遭遇两大顽疾：（a）即便将采样参数设为 `temperature=0` 并固定随机种子，同一条 Prompt 在不同并发负载下仍会生成多达数十种不同的文本结果，导致评测回归与故障回放失真；（b）在异步或分离式 RL 中，即便 Rollout 推理引擎与训练引擎加载完全相同的权重，两侧算出的词元对数概率仍存在剧烈尖峰差异，导致重要性采样（Importance Sampling, IS）比率爆炸与长程训练崩塌。围绕从 **“并发 `atomicAdd` 假说”纠偏与批大小不变性（Batch Invariance）根因剖析 $\to$ `RMSNorm` / `Matmul` / `Attention` / 分布式通信的全链路逐比特不变算子设计 $\to$ 训练-推理不变性（TII / Zero-Mismatch RL）解锁无截断异步 RL** 的完整技术栈，请深入回答以下三个递进问题：

1. **为什么传统“GPU 并发乱序 + `atomicAdd`”假说并不能解释线上大模型推理的 `temperature=0` 非确定性？真实根源“缺乏批大小不变性（Lack of Batch Invariance）”是如何与服务器动态负载复合放大成输出分叉的？** 请区分 **单次运行确定性（Run-to-Run Determinism）** 与 **批大小不变性（Batch Invariance）**，结合 `vLLM` 源码剖析 `RMSNorm` 线程块宽度切换、`Matmul`（cuBLAS / Triton）随批量维度 $M$ 切换的 Tensor Core Tile / `Split-K` / `Stream-K` 归约策略，以及张量并行下 `NCCL AllReduce / ReduceScatter` 消息分块切换为何会让同一 Token 的归约树随同批邻居请求而改变，并给出对应的批不变算子与集合通信改造方案。
2. **在引入 Paged KV Cache、Chunked Prefill 与长上下文解码的注意力层中，为什么“分别归约历史缓存与当前新增 KV”以及传统的“固定切分数（Fixed `#Splits` / FlashDecode）”都会破坏批大小不变性？工业界如何实现逐比特一致的批不变注意力与混合架构（MoE / 线性注意力）前向？** 请用具体的块大小边界算例（如 `block_size=32` 下 `80` 缓存词元 + `48` 新增词元 vs `128` 全量词元）证明预注意力 KV 页表写回的必要性，对比 **固定切分数（Fixed `#Splits`）** 与 **固定切分长度（Fixed Split-Size）** 的归约树差异，并结合 `vllm`（`VLLM_BATCH_INVARIANT=1`）与 `zero-mismatch-rl` 源码说明 `PIECEWISE` CUDA Graph 阈值切换、`torch.compile` `.out` 重载分发、MoE 稳定 Top-K 平局决胜以及 Mamba-2 / GDN 分块边界重放等关键工程契约。
3. **在强化学习后训练中，训练-推理不变性（Trainer–Inference Invariance, TII）如何将策略偏移精确解耦为“核失配（Kernel Mismatch）”与“权重滞后（Weight Lag）”？为什么 `REINFORCE Zero` 消除核失配后，仅靠不加截断与拒绝门控的普通词元级重要性采样（Unclipped Token-IS）就能稳定支撑 20,000 步异步训练？** 请推导采样分布 $q$ 下未校正梯度中的**得分均值漂移（Score-Mean Drift）**，证明为何 **得分中心化（Score Centering）** 仍残留协方差偏置 $\operatorname{Cov}_q(A, s) - \operatorname{Cov}_p(A, s)$ 而无截断 IS 严格无偏，并利用一维高斯目标策略二阶矩递推 $V_{k+1} = \rho V_k + \eta^2 b_\kappa$（$\rho = (1-\eta)^2 + \eta^2 v_\kappa$）定量解释为何微小核失配会使稳定步长上界收缩并引发均方误差指数发散。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-21

**根治大模型线上 `temperature=0` 非确定性与 RL 训推概率尖峰的核心，不在于禁用根本未参与前向计算的 `atomicAdd`，而在于构建贯穿单卡算子、注意力分块、集合通信与编译图调度的“批大小不变性（Batch Invariance）”及“训练-推理逐比特不变性（TII）”契约：（1）在根因诊断与基础算子层（Horace He / Thinking Machines Lab & `vLLM`），标准 LLM 前向传播几乎不含任何 `atomicAdd`，在固定批输入下原本就是单次运行确定（Run-to-Run Deterministic）的；线上非确定性的真正元凶是算子浮点数归约顺序依赖批大小 $M$（Lack of Batch Invariance）与服务端并发请求数随机波动的复合——例如 `RMSNorm` 在 `num_tokens >= 256` 时缩窄线程块宽度、`cuBLAS` 在小 $M$ 时切向 `Split-K` / 非 Tensor Core 指令、`NCCL` 按消息字节数动态切换 Ring/Tree 通道分块。工业解法是锁定每行固定归约宽度（如 `BLOCK_SIZE=1024`）、使用固定 `BLOCK_SIZE_K` 顺序累加的持久化矩阵乘（并同时注册 ATen 默认与 `.out` 编译重载），以及将跨卡 `AllReduce` / `ReduceScatter` 改写为纯数据搬运的 `AllGather` / `AllToAll` 加固定 Rank 升序 `FP32` 累加核；（2）在注意力与复杂模型执行层，分离计算缓存 KV 与新增 KV 会在块边界处制造多余掩码半块（如 `80+48` 拆成 `5` 块而非 `128` 的 `4` 块），而按空闲 SM 数平分序列的 `Fixed #Splits` 会让切分点随同批查询数漂移；必须先原位更新 KV 页表再统一扫描，并将长序列解码改为与批大小无关的“固定切分长度（Fixed Split-Size，如每片固定 `256` 或 `640` 个键）”，同时堵住 `PIECEWISE` 图回退 Eager、MoE Top-K 同分乱序及线性注意力（Mamba-2 / KDA / GDN）逐词递推与分块矩阵乘舍入路径分叉；（3）在异步 RL 理论与工程闭环层（`REINFORCE Zero` & `zero-mismatch-rl`），对数概率比可严格分解为平滑的“权重滞后”与尖锐的“核失配”（标准核下 IS 诊断量 $D_3$ 峰中比高达 `442.54x`，对齐核骤降至 `1.50x`）；TII 令同权重核失配恒等于 `0`，消除了令二阶误差放大因子 $\rho = (1-\eta)^2 + \eta^2 v_\kappa > 1$ 的二阶矩噪声，使无需 PPO 裁剪与拒绝采样门的极简无偏词元级 IS 在 `20,000` 步异步更新下保持平稳收敛并取得 `2.40x` 训练步吞吐。**

在展开源码与数学推导前，建议结合题库内已有相关题目串联完整知识链路：关于贪心解码与采样基础以及非确定性 Agent 运行时的回放测试挑战，请参阅 [llm-0012](llm-0012-decoding-sampling-beam.md) 与 [engineering-0035](engineering-0035-nondeterministic-agent-testing.md)；关于分块预填充（Chunked Prefill）、FlashInfer 级联注意力与双模式 CUDA Graph 调度，以及 FlashAttention-3/4 硬件流水线与反向传播确定性设计，请参阅 [llm-0047](llm-0047-chunked-prefill-prefix-caching-radix-attention.md)、[engineering-0049](engineering-0049-flashinfer-cudagraph-sorting-free-sampling.md) 与 [engineering-0050](engineering-0050-flashattention-3-4-asymmetric-scaling-pipelining.md)；关于 MLA 矩阵吸收、FP8/NVFP4 微缩放浮点、Gated DeltaNet 分块并行变换与分布式张量/序列并行，请参阅 [llm-0034](llm-0034-mla-multi-head-latent-attention-rope-absorption.md)、[llm-0048](llm-0048-fp8-nvfp4-mxfp4-microscaling-training-inference.md)、[llm-0051](llm-0051-gated-deltanet-wy-chunkwise-kimi-linear.md) 与 [engineering-0048](engineering-0048-zero-fsdp2-megatron-tp-sp-selective-recomp.md)；关于异步 RL 训推不一致的三策略软校正（Decoupled PPO / $K_3$-RS）与策略梯度裁剪变体（GSPO / CISPO），请参阅 [engineering-0046](engineering-0046-rl-post-training-infra-hybridflow-mismatch-async.md) 与 [llm-0056](llm-0056-rl-policy-optimization-gspo-cispo-sapo-kl.md)。

---

### 1. 破除“并发原子加”迷思：批大小不变性（Batch Invariance）与单卡/跨卡固定归约序算子

#### 1.1 为什么没有 `atomicAdd` 的确定性前向内核，在线上推理中依然表现为非确定性？

长期以来，社区常把大模型 API 在 `temperature=0` 下的输出随机归咎于“GPU 多线程并发竞争 + `atomicAdd` 乱序 + 浮点数非结合律 $(a+b)+c \neq a+(b+c)$”。Horace He 与 Thinking Machines Lab（*Defeating Nondeterminism in LLM Inference*, 2025, `DOI:10.64434/tml.20250910`）通过实证直接推翻了这一解释：
- **单次运行确定性（Run-to-Run Determinism）已成立**：在标准 Transformer 的**前向传播（Forward Pass）**中，沿批次、头或输出通道的并行度通常充足，即便切分归约维也会采用确定性树归约或信号量保序（典型 LLM 中唯一重度依赖全局 `atomicAdd` 的是训练反向传播累加 $\mathbf{dQ}$ 的 FlashAttention Backward）。因此在单卡上用固定输入张量重复执行 1,000 次 `torch.mm(A, B)` 或整网前向，结果 `100%` 逐比特恒等（Bitwise Identical）。
- **批大小敏感性 $\circ$ 动态并发负载 = 用户视角的系统非确定性**：虽然给定完全相同的批张量 $X \in \mathbb{R}^{B \times D}$，算子映射 $F(X)$ 是确定性的，但主流高性能算子普遍**不满足批大小不变性（Batch Invariance）**——即把同一条请求 $x_0$ 单独送入（$B=1$）与拼入大批量送入（$B=2048$）时，第 $0$ 行的计算结果并不相等：
  $$\big[F([x_0])\big]_0 \neq \big[F([x_0, x_1, \dots, x_{B-1}])\big]_0$$
  在连续批处理（Continuous Batching）服务端，任意时刻同机并行的其他用户请求数量、排队到达时刻与 Chunked Prefill 剩余预算是随机波动的。**将一个对批大小 $B$ 敏感的确定性核函数，与一个随机变化的批大小 $B(t)$ 复合，对单个请求而言就彻底退化成了不可复现的非确定性系统！** 实测在 `Qwen3-235B-A22B-Instruct` 上以 `temperature=0` 对同一提示词采样 1,000 次（长 1,000 词元），默认 `vLLM` 竟分化出 **80 种完全不同的生成文本**（前 102 个词元完全一致，第 103 个词元因逐层累积的尾数舍入翻转分裂为 `"Queens, New York"` 与 `"New York City"`）；开启批不变算子后，1,000 次输出坍缩回唯一的 `1` 种结果。

#### 1.2 从 `RMSNorm`、`Matmul` 到分布式集合通信的源码级批不变改造

逐元素算子（Pointwise Ops）天然批不变（除极少数随起始地址对齐情况切换向量化分支的实现外），真正随批大小改变浮点归约树拓扑的是以下四类核心归约路径（核实自 `vllm/csrc/layernorm_kernels.cu` 与 `vllm/model_executor/determinism/batch_invariant.py`）：

| 归约算子层 | 默认高性能路径为何丧失批大小不变性（`BI=0`） | 源码级批大小不变改造（`VLLM_BATCH_INVARIANT=1`） | 性能代价与硬件边界 |
| :--- | :--- | :--- | :--- |
| **1. `RMSNorm` / `LayerNorm` / `LogSoftmax`** | 当行数极少时用大线程块（或跨 SM 切分归约维）；当 `num_tokens >= 256` 时，`layernorm_kernels.cu` 将 `max_block_size` 从 `1024` 缩至 `256` 以提升 SM 驻留率，同时根据输入张量首地址是否 16B 对齐动态切换向量化路径 `LAUNCH_FUSED_ADD_RMS_NORM(8)` vs `(0)` | 强制**一行固定绑定一个 CTA（Data-Parallel per Row）**，锁死 `max_block_size = 1024` 且禁用依赖运行时指针偏移对齐的动态分支；`FP32` 按固定 `BLOCK_SIZE=1024` 步长顺序累加平方和；采样端 `logprobs` 统一由连续 `FP32` logits 经批不变 `log_softmax` 算出 | 极大批量下轻微损失延迟隐藏，极小批量（如 $B=1$）无法打满百余个 SM，但由于访存量极小，绝对耗时增量在微秒级 |
| **2. 稠密与量化矩阵乘（`Matmul` / `LoRA`）** | ① $M$ 较小时切换更窄的 Tensor Core 指令（如 `wgmma` 不同 Tile 内部累加树不同，甚至 $M=1$ 退回非 Tensor Core SIMT 核）；② 小 $M$ 触发动态 **Split-K**（跨多核分段归约再合并）；③ **Stream-K** 按 SM 均衡切分 $K$，甚至连**批内位置不变性（Batch-Position Invariance）**都一并破坏（同一批内换一行结果就变） | 禁用 `TF32`（设 `fp32_precision="ieee"`），采用持久化 Triton 核 `matmul_kernel_persistent` 或调优表固定 `BLOCK_SIZE_K`（如 `64`），令每个输出 Tile 在单 CTA 内沿 $K$ 轴以恒定步长顺序累加至 `FP32`；LoRA Shrink 弃用原子加，改为固定 8 段 $K$ 切片顺序求和；GPTQ 弃用按词元数切分的 Marlin 核而先反量化走批不变 GEMM | 极小批量受限于大指令 Tile 填充浪费，随 $M$ 增长呈现 Tile/Wave 量化锯齿曲线；在 `batch_invariant_ops` 未引入 TMA 前较 cuBLAS 慢约 `~20%`，经 Hopper/Blackwell 调优后端到端 Rollout 损耗压至 `2.3%~12.5%` |
| **3. 编译分发边界（`torch.compile` / Inductor）** | PyTorch `Inductor` 会将 `mm / addmm / bmm` 降级为 `extern_kernels.<op>(..., out=buf)`，命中 ATen 的 **`.out` 重载**而非默认算子；若仅覆盖 `aten::mm` 而漏注册 `aten::mm.out` / `addmm.out` / `bmm.out`，编译图会静默回退至厂商非不变 cuBLAS 核 | 通过 `torch.library.Library("aten", "IMPL")` 同时拦截默认算子与全部 `.out` 重载（对 `torch 2.12+` 内置 `bmm` 显式加 `allow_override=True`），并设 `inductor_config.batch_invariant = True` | 零额外算术开销，消除 Eager 与 Compiled 图之间的隐式核分叉 |
| **4. 张量并行集合通信（`AllReduce` / `ReduceScatter`）** | `NCCL` / `RCCL` 根据总消息字节数（正比于批词元数 `num_tokens`）自动切换 Ring / Tree 协议、通道数与分块边界，改变跨卡部分和的浮点相加顺序；同时禁用 FlashInfer / QuickReduce 自定义归约 | `all_reduce_batch_invariant` 先做纯数据搬运的 **`all_gather_into_tensor`**（任意分块均逐比特无损），再调 `_fixed_order_sum_kernel` 按 `r = 0 ... WORLD_SIZE-1` 编译期静态升序在 `FP32` 累加并单次舍入；`reduce_scatter_batch_invariant` 同理拆为 **`all_to_all_single` + 固定 Rank 序 `FP32` 求和** | 相比环状原地归约增加显存暂存与两阶段带宽，但彻底切断集合通信拓扑与消息长度（批大小）的耦合 |

---

### 2. 批大小不变注意力（Batch-Invariant Attention）与复杂架构（MoE / 混合线性注意力 / 图捕获）契约

#### 2.1 KV Cache 分块边界错位陷阱与“固定切分长度（Fixed Split-Size）”定律

相比仅沿特征维归约的 `RMSNorm` 与 `Matmul`，自注意力同时跨越特征维与序列维归约，且在线推理引擎中存在 Prefix Caching、Chunked Prefill 与 Paged Decode 三种截然不同的切片形态。要达到真正的请求级确定性，**第 $t$ 个词元的注意力归约树不仅不能随并发请求数改变，还必须与“当前序列中有多少历史词元已在 KV Cache、本步一次送入多少查询词元”完全无关**（Prefill-Decode / Chunk-Size Invariance）：

1. **分离处理缓存 KV 与当前 KV 的边界陷阱（`80 + 48` vs `128` 算例）**：
   早期部分推理核（如旧版 Triton Attention）习惯分成两路独立循环：先遍历历史 `KV Cache` 算部分状态 $P_{\text{cache}}$，再对当前步新算出的未入库 $K_{\text{cur}}, V_{\text{cur}}$ 算部分状态 $P_{\text{cur}}$ 后做 Online Softmax 合并。假设块大小 `BLOCK_N = 32`：
   - **冷启动全量 Prefill（`0` 缓存 + `128` 新增）**：序列连续对齐切分为 $128 / 32 = \mathbf{4}$ 个满载块 `[32, 32, 32, 32]`，执行 4 步递推缩放累加；
   - **命中前缀或分块续算（`80` 缓存 + `48` 新增）**：历史 `80` 词元需切为 **3 块** `[32, 32, 16(尾块掩码)]`，当前 `48` 词元又切为 **2 块** `[32, 16(尾块掩码)]`——明明总长仍是 `128`，却平白裂变成 **5 个归约分块**，Online Softmax 局部最大值重缩放次数与指数和舍入路径彻底改变！
   - **工程根治**：**必须在启动 Attention 内核之前，先将当前步新生成的 $K, V$ 写入物理 KV Cache 并完成页表（Page Table）更新**，令注意力核永远只面对一张连续逻辑编址的统一 KV 视图，无论分几轮 Chunked Prefill 到达第 128 个词元，分块边界恒定为 `[0:32, 32:64, 64:96, 96:128]`。
2. **为什么传统的 `Fixed #Splits`（FlashDecode）与动态负载均衡调度会破坏不变性？**
   在解码阶段（查询长度 $T_q = 1$），单请求仅靠查询行与头维度远不足以喂饱上百个 SM，必须沿序列归约维切分（Split-KV）。但两类主流方案均违反批不变性：
   - **固定切分数（Fixed `#Splits`）**：若规定总切分数固定为 $S=4$，当 $L_{kv}=1000$ 时每片分得 $250$ 个词元；但在混合批次或动态并发下，内核常根据当前批次总查询数推算还缺多少并行度再决定切几份（例如 $B=1$ 切 $4$ 份每份 $250$，$B=8$ 切 $2$ 份每份 $500$），归约边界直接随同批负载漂移；同理，FlashInfer 默认的负载均衡调度器按 $L_{kv} = \lceil \sum_i l_{kv}(i) / \#\text{CTA} \rceil$ 动态计算最大切片长度，虽然单步内确定，却天然随同批邻居请求长度而变。
   - **固定切分长度（Fixed Split-Size）准则**：批不变注意力**固定每个切片的词元跨度 $S_{\text{size}}$（如恒取 `256` 或 FA-4 `FlashAttnFixedSplit` 的 `640`），让切分片数 $N_{\text{splits}} = \lceil L_{kv} / S_{\text{size}} \rceil$ 随序列自身长度自然浮动**！例如 $L_{kv}=1000, S_{\text{size}}=256$ 时，无论当前批内只有 1 条解码请求还是混杂了 64 条长短请求，该序列永远确定性地切为 `[256, 256, 256, 232]` 四片并按固定片序做 `FP32 LSE` 归约。

#### 2.2 生产级大模型（MoE、混合线性注意力与 CUDA Graph）的四大隐蔽失配源

对照 `vllm-project/zero-mismatch-rl` 在 `DeepSeek-V4-Flash`、`Kimi-K3.1`、`Nemotron-3.5` 与 `Qwen4-35B-A3B` 上的实战对齐档案，要实现推理内部批不变乃至训推逐比特零失配，还必须锁死四个极易漏检的离散/编译边界：

1. **离散路由与采样截断集的平局决胜（Discrete Tie-Breaking Contract）**：
   浮点尾数 1 ULP 的扰动一旦穿过 MoE Router Top-$K$、稀疏注意力 Indexer（如 DeepSeek NSA / QSA）或采样器 `Top-K / Top-P` 阈值，就会翻转离散集合并引发下游巨大跳变。即便两组候选得分完全相等（Tie），若不稳定排序交换了相等专家的槽位顺序，后续合并加权求和的浮点顺序也会改变！因此必须采用**按请求局部索引（Request-Local Index，严禁用随批次偏移变化的全局平铺索引）决胜的确定性基数/归并 Top-$K$**。
2. **混合架构中的状态空间 / 线性注意力分块重放（Mamba-2 / KDA / GDN Chunk Replay）**：
   训练与 Prefill 采用分块矩阵乘（如 `chunk_size=64` 的 Tensor Core SSD / WY 变换），而常规 Decode 采用逐词元状态递推 $S_t = \alpha_t S_{t-1} + \dots$——两者代数等价但舍入路径完全不同！`zero-mismatch-rl` 在前缀缓存块边界导出 `FP32` 精确检查点，并在 Decode 阶段**从当前分块入口状态重放分块表达式的对应行（Partial-Chunk Decode Replay）**，彻底统一 Prefill 与 Decode 数值轨迹。
3. **`PIECEWISE` CUDA Graph 的“图 vs Eager”阈值跳变陷阱**：
   即便单张图内部和 Eager 路径各自满足批不变，`torch.compile` 生成的融合图内核与未捕获 Eager 内核之间往往并不逐比特相等！当批总词元数跨越 `max_cudagraph_capture_size` 导致某一步从 Graph 跌落回 Eager 时就会引入负载相关漂移，故严格对齐常将解码锁定于覆盖全并发范围的 `FULL` 图或受控可打断图（Breakable CUDA Graph）。
4. **Autograd 设备的线程局部确定性漏洞（Thread-Local Inductor Flag）**：
   在 PyTorch 2.x 中，`torch.use_deterministic_algorithms(True)` 仅修改主线程的 `ContextVar`；反向传播首次触发 `torch.compile` 时运行在 C++ Autograd 设备线程中，默认看到 `deterministic=False` 并启用计时竞速选块（`dynamic_scale_rblock`），导致第 0 步反向梯度不可复现，必须同时显式注入环境变量 `TORCHINDUCTOR_DETERMINISTIC=1`。

---

### 3. 训练-推理不变性（TII）与 `REINFORCE Zero`：为什么消除核失配能解锁无截断异步 RL？

#### 3.1 策略偏移精确分解：尖峰“核失配” vs 平滑“权重滞后”

在分离式异步 RL 中，设当前学习器参数版本为 $\theta_k$，采集某条轨迹时的快照版本为 $\theta_v$（版本滞后步数 $k - v \ge 0$），训练器前向评估分布记为 $\pi_\theta$，而推理引擎实际采样分布记为 $\mu_v$。对任意固定历史 $h$ 与动作词元 $a$，真实对数重要性比率可恒等拆解为两项（Hu et al., *REINFORCE Zero: Kernel Alignment Unlocks Stable Asynchronous RL with Importance Sampling*, NVIDIA & Inferact）：
$$\log \frac{\pi_{\theta_k}(a \mid h)}{\mu_v(a \mid h)} = \underbrace{\log \frac{\pi_{\theta_k}(a \mid h)}{\pi_{\theta_v}(a \mid h)}}_{\text{权重滞后 (Weight Lag: 平滑演化)}} + \underbrace{\log \frac{\pi_{\theta_v}(a \mid h)}{\mu_v(a \mid h)}}_{\text{核失配 (Kernel Mismatch: 尖峰噪声)}}$$
传统观念认为异步 RL 必须依赖繁重的双边 PPO Clip、序列级重要性截断或硬信任域拒绝门控（如 `Geo-RS` / $K_3$-RS），否则重要性权重必然爆炸。`REINFORCE Zero` 的大尺度对照实验揭示了一个颠覆性事实：用动作词元上的逆向 KL 诊断量 $D_3 = \text{mean}(w - 1 - \log w)$ 衡量权重离散度，在标准非对齐内核下，$D_3$ 的**峰值与中位数之比（Peak-to-Median Ratio）高达 `442.54`**，且哪怕在刚同步完同版本权重（$k=v$）的瞬间，训推 Bernoulli KL 已达 $2 \times 10^{-4}$ 并随训练推进恶化 6 倍；而一旦引入 **训练-推理不变性（TII，即推理端批不变 + 训推两侧共享完全对齐的前向算子契约）**，同权重核失配项严格归零（$\log(\pi_{\theta_v}/\mu_v) \equiv 0$），异步训练下 $D_3$ 峰中比瞬间压扁至 **`1.50`**！

#### 3.2 一阶无偏性证明与二阶高斯稳定性边界定理

为什么消除核失配后，连 PPO Clip 都无需保留，直接优化最朴素的**无截断词元级重要性采样 REINFORCE 目标**：
$$\widehat{\mathcal{L}}_{\text{RZ}}(\theta) = -\frac{1}{B}\sum_{i=1}^{B}\frac{1}{T_i}\sum_{t=1}^{T_i} \operatorname{sg}\!\left(\frac{\pi_\theta(a_{it} \mid h_{it})}{\mu_i(a_{it} \mid h_{it})}\right) A_i \log \pi_\theta(a_{it} \mid h_{it}), \qquad A_i = R_i - \frac{1}{G}\sum_{j \in \mathcal{G}(i)} R_j$$
反而能稳定跑通 20,000 步异步更新（平均策略滞后约 $10.5$ 步、长尾达 $36\sim 38$ 步）并获得 $2.40\times$ 吞吐？这可从一阶均值恒等式与二阶方差动力学严格证明：

1. **一阶梯度：为什么 Score Centering 不够，而无截断 IS 严格恢复目标协方差？**
   固定历史并简记目标策略 $p = \pi_\theta$、采样策略 $q = \mu$、得分函数 $s(a) = \nabla_\theta \log p(a)$。由概率归一性恒有 $\mathbb{E}_p[s] = 0$，故理想同策略梯度为纯协方差 $g^\star = \mathbb{E}_p[A s] = \operatorname{Cov}_p(A, s)$。当直接在异策略 $q$ 下采样而不做 IS 校正时，$\mathbb{E}_q[s] \neq 0$，梯度分裂为：
   $$\mathbb{E}_q[A s] = \operatorname{Cov}_q(A, s) + \underbrace{\mathbb{E}_q[A]\,\mathbb{E}_q[s]}_{\text{得分均值漂移 (Score-Mean Drift)}}$$
   若仅做得分中心化 $g_{\text{SC}} = \mathbb{E}_q\big[A(s - \mathbb{E}_q[s])\big] = \operatorname{Cov}_q(A, s)$，虽消除了漂移项，却仍残留协方差分布偏差 $\operatorname{Cov}_q(A, s) - \operatorname{Cov}_p(A, s)$；而采用**无截断重要性权重 $w(a) = p(a)/q(a)$** 时，同时满足 $\mathbb{E}_q[w s] = \mathbb{E}_p[s] = 0$ 与 $g_{\text{IS}} = \mathbb{E}_q[w A s] = \mathbb{E}_p[A s] = \operatorname{Cov}_p(A, s) = g^\star$（相反，人为施加 Clip 截断会重新破坏测度变换恒等式并引入渐近偏置）。
2. **二阶矩稳定性：核失配如何击穿临界学习率？**
   一阶无偏并不保证迭代收敛！单样本更新 $g = w A s$ 的二阶矩 $\mathbb{E}_q[\|g\|^2] = \int \frac{p(a)^2}{q(a)} A(a)^2 \|s(a)\|^2 da$ 对尾部微小失配呈指数级敏感。考察论文给出的精确解析高斯模型：目标策略 $p_\theta = \mathcal{N}(\theta, \sigma^2)$，二次奖励 $R(a) = -(a - a_\star)^2 / 2$（配脱离梯度的期望基线），采样策略存在幅度为 $\pm \kappa \sigma$ 的核失配均值扰动（从而 $\mathbb{E}_q[w^2] = e^{\kappa^2}$）。记参数误差 $x_k = \theta_k - a_\star$，批大小 $M$ 的无截断 IS 平均梯度满足 $\mathbb{E}_k[\bar{g}_k] = -x_k$，但条件方差膨胀为 $\operatorname{Var}_k(\bar{g}_k) = v_\kappa x_k^2 + b_\kappa$（其中 $M=1$ 时 $v_\kappa = e^{\kappa^2}(3 + 6\kappa^2 + \kappa^4) - 1$）。在学习率 $\eta$ 下，均方误差 $V_k = \mathbb{E}[x_k^2]$ 满足精确线性递推：
   $$V_{k+1} = \rho V_k + \eta^2 b_\kappa, \qquad \rho = (1 - \eta)^2 + \eta^2 v_\kappa \quad \Longrightarrow \quad \text{稳定充要条件 } 0 < \eta < \eta_{\max}(\kappa) = \frac{2}{1 + v_\kappa}$$
   代入论文数值（$\sigma = 0.2, M = 1, \eta = 0.6$）：
   - **TII 对齐核（$\kappa = 0$）**：$v_0 = 2$，临界步长上界 $\eta_{\max}(0) = 2/3 \approx \mathbf{0.6667} > 0.6$，收缩率 $\rho = (0.4)^2 + 0.36 \times 2 = \mathbf{0.88} < 1$，均方误差单调收敛至有界稳态噪底 $\frac{\eta^2 b_0}{1 - \rho} = \mathbf{0.30}$；
   - **存在轻微核失配（$\kappa = 0.2$）**：尽管一阶均值误差依然按 $\mathbb{E}[x_k] = 0.4^k \to 0$ 衰减，但方差系数跃升至 $v_{0.2} \approx 2.3739$，将稳定步长阈值压低至 $\eta_{\max}(0.2) \approx \mathbf{0.5928} < 0.6$，放大率 $\rho \approx \mathbf{1.0146} > 1$，均方参数误差呈指数级爆炸！

```text
大模型批大小不变性（Batch Invariance）与零失配异步 RL（TII）全栈架构：

  [动态并发推理请求 / 异步多版本 Rollout Worker]
         │
         ▼  1. 预注意力统一布局与固定分块 (Layout & Attention Layer)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ • 启动 Attention 前原位写入 KV Cache 并刷新页表（消除 80+48 5块边界裂变）│
  │ • 弃用随并发浮动的 Fixed #Splits，改用固定切分跨度 Fixed Split-Size     │
  │ • Mamba-2 / KDA / GDN 导出块边界 FP32 状态，解码重放分块表达式对应行    │
  └──────────────────────────────────┬──────────────────────────────────────┘
                                     ▼
         2. 算子、编译与集合通信固定归约树 (Kernel & Collective Layer)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ • RMSNorm/LogSoftmax: 一行一 CTA + 锁定 BLOCK_SIZE=1024 + FP32 顺序累加 │
  │ • Matmul/LoRA: 禁 TF32 与动态 Split-K/Stream-K，注册 ATen 默认及 .out   │
  │ • TP 通信: AllGather / AllToAll 纯搬运 + 固定 Rank 升序 FP32 求和核     │
  │ • 离散决策: MoE / Top-K 按请求内局部下标确定性平局决胜 + 锁死图捕获路径 │
  └──────────────────────────────────┬──────────────────────────────────────┘
                                     ▼
         3. 训练-推理逐比特对齐解锁极简异步 RL (Zero-Mismatch RL Layer)
  ┌─────────────────────────────────────────────────────────────────────────┐
  │ • log(π_k / μ_v) = log(π_k / π_v)[权重滞后] + 0 [TII 彻底清零核失配尖峰]│
  │ • D_3 峰中比 442.54x ──► 1.50x，维持二阶放大率 ρ < 1，免裁剪稳定训 2 万步│
  └─────────────────────────────────────────────────────────────────────────┘
```

---

### 4. 可运行 Python 3 标准库仿真：IEEE-754 FP32 归约宽度与 Split-K、注意力分块边界及 REINFORCE Zero 稳定性

下面的零依赖 Python 3 标准库脚本利用 `struct.pack('<f', ...)` 精确模拟硬件单精度 `IEEE-754 float32` 逐次舍入，对三大核心结论进行端到端仿真与断言验证：（1）复现 `vLLM` `RMSNorm` 在 `num_tokens >= 256` 缩窄线程块宽度（`1024 -> 256`）及动态 `Split-K` 引发的浮点归约漂移，验证锁定宽度与顺序累加实现严格 `0.0` 差异；（2）复现注意力层分离处理历史缓存与新增词元（`80 + 48` 裂变为 `5` 个分块 vs `128` 全量 `4` 个分块）以及 `Fixed #Splits` 的边界漂移，验证预写 KV 页表与 `Fixed Split-Size = 256` 在任意并发下保持 `0.0` 差异；（3）验证 `REINFORCE Zero` 中得分中心化（Score Centering）残留的协方差偏置、无截断 IS 的精确零偏置，以及一维高斯模型在 $\eta = 0.6$ 下对齐核（$\kappa = 0, \rho = 0.88$）有界收敛至 `0.3000` 而轻微核失配（$\kappa = 0.2, \rho = 1.0146 > 1$）发散至 `9.5813`：

```python
import math
import random
import struct
from typing import Dict, List, Tuple


def f32(x: float) -> float:
    """Round a Python IEEE-754 float64 to single-precision IEEE-754 float32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def reduce_tree_f32(vals: List[float], width: int) -> float:
    """Simulate a GPU threadblock reduction of given width in IEEE-754 float32."""
    acc = [f32(0.0) for _ in range(width)]
    for i, v in enumerate(vals):
        lane = i % width
        acc[lane] = f32(acc[lane] + f32(v))
    # Pairwise warp/block tree reduction across lanes
    cur = acc
    while len(cur) > 1:
        nxt = [f32(cur[2 * j] + cur[2 * j + 1]) for j in range(len(cur) // 2)]
        if len(cur) % 2 == 1:
            nxt.append(cur[-1])
        cur = nxt
    return cur[0]


def verify_reduction_and_splitk_batch_invariance() -> Dict[str, float]:
    """Verify RMSNorm block-width switching & Matmul dynamic Split-K vs persistent fixed-tile invariance."""
    rng = random.Random(20261221)
    # 1) RMSNorm (vllm/csrc/layernorm_kernels.cu lines 255-257):
    # BI=0 uses block width 1024 when num_tokens < 256, and shrinks to 256 when num_tokens >= 256!
    # With residual outlier channel token0[0]=600 (sq=3.6e5) and small channels ~0.01..0.2:
    # width=256 accumulates sq[256], sq[512], sq[768] sequentially onto lane 0's huge sq[0] (swamping mantissa bits),
    # whereas width=1024 reduces lanes 256/512/768 in separate subtrees before meeting lane 0!
    hidden = 2048
    token0 = [f32(600.0 if i == 0 else rng.uniform(0.01, 0.2)) for i in range(hidden)]
    sq0 = [f32(x * x) for x in token0]
    sum_bi0_bs1 = reduce_tree_f32(sq0, width=1024)
    sum_bi0_bs300 = reduce_tree_f32(sq0, width=256)
    sum_bi1_bs1 = sum_bi0_bs1
    sum_bi1_bs300 = reduce_tree_f32(sq0, width=1024)

    # 2) Linear / Matmul K-reduction (vllm batch_invariant.py):
    # Dynamic Split-K uses split_k=4 at M=1 (small batch) and split_k=1 at M=256 (large batch);
    # Batch-invariant persistent matmul fixes BLOCK_SIZE_K=64 and sequential K-tile accumulation across all M.
    k_dim = 512
    a_row = [f32(rng.gauss(0.0, 1.0) * (30.0 if i % 17 == 0 else 0.1)) for i in range(k_dim)]
    w_col = [f32(rng.gauss(0.0, 0.5)) for _ in range(k_dim)]
    prods = [f32(a * b) for a, b in zip(a_row, w_col)]

    def dot_split_k(vals: List[float], tile_k: int, splits: int) -> float:
        # splits=1 accumulates all elements sequentially left-to-right in one CTA;
        # splits=4 divides K into 4 parallel CTAs [0..128), [128..256), [256..384), [384..512) and sums the 4 partials!
        chunk_len = len(vals) // splits
        partial = []
        for s in range(splits):
            acc = f32(0.0)
            for v in vals[s * chunk_len : (s + 1) * chunk_len]:
                acc = f32(acc + v)
            partial.append(acc)
        total = f32(0.0)
        for p in partial:
            total = f32(total + p)
        return total

    mm_dyn_m1 = dot_split_k(prods, tile_k=64, splits=4)
    mm_dyn_m256 = dot_split_k(prods, tile_k=64, splits=1)
    mm_bi_m1 = dot_split_k(prods, tile_k=64, splits=1)
    mm_bi_m256 = dot_split_k(prods, tile_k=64, splits=1)

    return {
        "rms_bi0_diff": abs(sum_bi0_bs1 - sum_bi0_bs300),
        "rms_bi1_diff": abs(sum_bi1_bs1 - sum_bi1_bs300),
        "mm_dyn_diff": abs(mm_dyn_m1 - mm_dyn_m256),
        "mm_bi_diff": abs(mm_bi_m1 - mm_bi_m256),
    }


def online_softmax_merge_f32(chunks: List[List[Tuple[float, float]]]) -> float:
    """Exact 1D FlashAttention online-softmax state merge in IEEE-754 float32."""
    partials: List[Tuple[float, float, float]] = []
    for ch in chunks:
        m = -math.inf
        d = f32(0.0)
        acc = f32(0.0)
        for score, val in ch:
            s32, v32 = f32(score), f32(val)
            m_new = max(m, s32)
            scale = f32(math.exp(f32(m - m_new))) if m != -math.inf else f32(0.0)
            e_cur = f32(math.exp(f32(s32 - m_new)))
            d = f32(f32(d * scale) + e_cur)
            acc = f32(f32(acc * scale) + f32(e_cur * v32))
            m = m_new
        out_ch = f32(acc / d)
        lse_ch = f32(m + f32(math.log(d)))
        partials.append((out_ch, lse_ch, d))

    # Sequential deterministic state merge across splits
    o_cur, lse_cur, _ = partials[0]
    for o_nxt, lse_nxt, _ in partials[1:]:
        m_max = max(lse_cur, lse_nxt)
        w1 = f32(math.exp(f32(lse_cur - m_max)))
        w2 = f32(math.exp(f32(lse_nxt - m_max)))
        denom = f32(w1 + w2)
        o_cur = f32(f32(f32(w1 * o_cur) + f32(w2 * o_nxt)) / denom)
        lse_cur = f32(m_max + f32(math.log(denom)))
    return o_cur


def verify_attention_cache_boundary_and_fixed_split_size() -> Dict[str, float]:
    """Verify Horace He's 80+48=128 boundary trap & Fixed Split-Count vs Fixed Split-Size."""
    rng = random.Random(20261222)
    block_c = 32
    kv_128 = [(rng.uniform(-2.5, 2.5), rng.uniform(-5.0, 5.0)) for _ in range(128)]

    # 1) Boundary condition trap (80 cached + 48 new tokens vs 128 uncached tokens, block_size=32):
    # Separate P_cache / P_new produces 5 tiles: [32, 32, 16] + [32, 16]!
    full_prefill_tiles = [kv_128[i : i + block_c] for i in range(0, 128, block_c)]  # 4 tiles: [32,32,32,32]
    separate_cache_tiles = (
        [kv_128[0:32], kv_128[32:64], kv_128[64:80]] + [kv_128[80:112], kv_128[112:128]]
    )  # 5 tiles!
    unified_page_table_tiles = [kv_128[i : i + block_c] for i in range(0, 128, block_c)]  # write KV before attn -> 4 tiles

    out_full_128 = online_softmax_merge_f32(full_prefill_tiles)
    out_sep_80_48 = online_softmax_merge_f32(separate_cache_tiles)
    out_unified_80_48 = online_softmax_merge_f32(unified_page_table_tiles)

    # 2) Long-context Split-KV (L_kv = 1000):
    # Dynamic balanced / fixed-# splits: batch=1 uses 4 even splits (250 each), batch=8 uses 2 even splits (500 each);
    # Batch-invariant Fixed Split-Size (S_kv = 256) ALWAYS splits 1000 into [256, 256, 256, 232] regardless of batch!
    kv_1000 = [(rng.uniform(-3.0, 3.0), rng.uniform(-4.0, 4.0)) for _ in range(1000)]
    fixed_num_bs1 = [kv_1000[i : i + 250] for i in range(0, 1000, 250)]
    fixed_num_bs8 = [kv_1000[i : i + 500] for i in range(0, 1000, 500)]
    fixed_size_bs1 = [kv_1000[i : i + 256] for i in range(0, 1000, 256)]
    fixed_size_bs8 = [kv_1000[i : i + 256] for i in range(0, 1000, 256)]

    return {
        "sep_cache_diff": abs(out_full_128 - out_sep_80_48),
        "unified_cache_diff": abs(out_full_128 - out_unified_80_48),
        "fixed_count_diff": abs(online_softmax_merge_f32(fixed_num_bs1) - online_softmax_merge_f32(fixed_num_bs8)),
        "fixed_size_diff": abs(online_softmax_merge_f32(fixed_size_bs1) - online_softmax_merge_f32(fixed_size_bs8)),
    }


def verify_reinforce_zero_is_and_stability() -> Dict[str, float]:
    """Verify REINFORCE Zero Score-Centering covariance bias & Gaussian IS stability theorem."""
    # 1) Discrete 3-action MDP check: Score Centering vs Unclipped IS (REINFORCE Zero §Why TII unlocks IS)
    p = [0.50, 0.30, 0.20]
    q = [0.20, 0.50, 0.30]
    adv = [1.50, -0.20, -1.80]
    # Score s(a) = d/dtheta log p_theta(a) satisfying E_p[s] = 0:
    scores = [0.60, -0.60, -0.60]
    assert abs(sum(pi * si for pi, si in zip(p, scores))) < 1e-12

    g_star = sum(pi * ai * si for pi, ai, si in zip(p, adv, scores))
    g_uncorr = sum(qi * ai * si for qi, ai, si in zip(q, adv, scores))
    eq_s = sum(qi * si for qi, si in zip(q, scores))
    g_sc = sum(qi * ai * (si - eq_s) for qi, ai, si in zip(q, adv, scores))
    g_is = sum(qi * (pi / qi) * ai * si for pi, qi, ai, si in zip(p, q, adv, scores))

    # 2) Gaussian analytical second-moment stability (ALGORITHM.md Figure 3: eta=0.6, M=1, sigma=0.2, x0=1.0)
    def gaussian_dynamics(kappa: float, eta: float = 0.6, sigma: float = 0.2, steps: int = 80) -> Tuple[float, float, float]:
        v_k = math.exp(kappa**2) * (3.0 + 6.0 * kappa**2 + kappa**4) - 1.0
        m2 = 1.0 + kappa**2
        m4 = 3.0 + 6.0 * kappa**2 + kappa**4
        m6 = 15.0 + 45.0 * kappa**2 + 15.0 * kappa**4 + kappa**6
        b_k = 0.25 * (sigma**2) * math.exp(kappa**2) * (m6 - 2.0 * m4 + m2)
        eta_crit = 2.0 / (1.0 + v_k)
        rho = (1.0 - eta) ** 2 + (eta**2) * v_k
        v_err = 1.0
        for _ in range(steps):
            v_err = rho * v_err + (eta**2) * b_k
        return eta_crit, rho, v_err

    eta_crit_0, rho_0, v80_0 = gaussian_dynamics(kappa=0.0)
    eta_crit_m, rho_m, v80_m = gaussian_dynamics(kappa=0.2)

    return {
        "g_star": g_star,
        "err_uncorr": abs(g_uncorr - g_star),
        "err_sc": abs(g_sc - g_star),
        "err_is": abs(g_is - g_star),
        "eta_crit_0": eta_crit_0,
        "rho_0": rho_0,
        "v80_0": v80_0,
        "eta_crit_m": eta_crit_m,
        "rho_m": rho_m,
        "v80_m": v80_m,
    }


if __name__ == "__main__":
    r = verify_reduction_and_splitk_batch_invariance()
    assert r["rms_bi0_diff"] > 0.0 and r["rms_bi1_diff"] == 0.0, "Locked RMSNorm block width must be bitwise invariant!"
    assert r["mm_dyn_diff"] > 0.0 and r["mm_bi_diff"] == 0.0, "Fixed-tile persistent GEMM must eliminate Split-K drift!"

    a = verify_attention_cache_boundary_and_fixed_split_size()
    assert a["sep_cache_diff"] > 0.0 and a["unified_cache_diff"] == 0.0, "Pre-attention KV page update fixes boundary drift!"
    assert a["fixed_count_diff"] > 0.0 and a["fixed_size_diff"] == 0.0, "Fixed split-size preserves Split-KV invariance!"

    z = verify_reinforce_zero_is_and_stability()
    assert z["err_uncorr"] > 0.05 and z["err_sc"] > 0.05 and z["err_is"] < 1e-12
    assert abs(z["eta_crit_0"] - 2.0 / 3.0) < 1e-9 and abs(z["rho_0"] - 0.88) < 1e-9
    assert abs(z["eta_crit_m"] - 0.5928) < 1e-4 and abs(z["rho_m"] - 1.0146) < 1e-4
    assert z["v80_0"] < 0.35 and z["v80_m"] > 3.5, "Kernel mismatch destabilizes unbiased IS while TII stays bounded!"

    print(
        f"[Kernel Invariance] RMSNorm_f32_diff: BI0={r['rms_bi0_diff']:.3e} -> BI1={r['rms_bi1_diff']:.1e}; "
        f"Matmul_SplitK_diff: dynamic={r['mm_dyn_diff']:.3e} -> persistent_BI={r['mm_bi_diff']:.1e}"
    )
    print(
        f"[Attention Invariance] KV_boundary(80+48 vs 128): separate={a['sep_cache_diff']:.3e} -> "
        f"unified_KV={a['unified_cache_diff']:.1e}; SplitKV(L=1000): fixed_count={a['fixed_count_diff']:.3e} -> "
        f"fixed_size_256={a['fixed_size_diff']:.1e}"
    )
    print(
        f"[REINFORCE Zero & TII] grad_bias: uncorr={z['err_uncorr']:.4f}, score_center={z['err_sc']:.4f}, "
        f"unclipped_IS={z['err_is']:.1e}; Gaussian(eta=0.6): TII(eta_max={z['eta_crit_0']:.4f}, rho={z['rho_0']:.4f}, "
        f"V80={z['v80_0']:.4f}) vs Mismatch(eta_max={z['eta_crit_m']:.4f}, rho={z['rho_m']:.4f}, V80={z['v80_m']:.4f})"
    )
```

运行输出：

```text
[Kernel Invariance] RMSNorm_f32_diff: BI0=3.125e-02 -> BI1=0.0e+00; Matmul_SplitK_diff: dynamic=5.341e-05 -> persistent_BI=0.0e+00
[Attention Invariance] KV_boundary(80+48 vs 128): separate=1.676e-07 -> unified_KV=0.0e+00; SplitKV(L=1000): fixed_count=2.980e-08 -> fixed_size_256=0.0e+00
[REINFORCE Zero & TII] grad_bias: uncorr=0.1380, score_center=0.2604, unclipped_IS=0.0e+00; Gaussian(eta=0.6): TII(eta_max=0.6667, rho=0.8800, V80=0.3000) vs Mismatch(eta_max=0.5928, rho=1.0146, V80=9.5813)
```

## 延伸 / 追问

**追问 1：如果在异构算力池（例如 Blackwell `GB200` 训练 + Hopper `H200` 推理采样）上无法做到跨架构逐比特相等，或者在未开启 `VLLM_BATCH_INVARIANT=1` 的 MoE 模型上采用 `R3`（Rollout Routing Replay，重放推理采样专家索引）缓解训推失配，工程上会遇到什么隐藏的性能反噬与语义边界？**

两类方案各有严格边界：① **跨代 GPU 前向逐比特对齐的代价**：对照 `zero-mismatch-rl` 在 `DeepSeek-V4.1-Flash`（552B MoE）上的 `GB200 <-> H200` 跨架构实验（`VLLM_BI_CROSS_ARCH=1`），由于必须放弃 Blackwell 专属 `tcgen05` / FP8 特化硬件指令去迁就双端公共 IEEE 归约契约，虽然能够达成 `101/101` 算子摘要与全词表 `FP32` 零差异，但单步解码延迟（TPOT）会付出 **`+52% ~ +148%`** 的高昂代价（同架构 `GB200` 内开启 `BI=1` 仅损失 `2.3% ~ 8.7%`）；② **`R3` 路由重放的控制面序列化瓶颈**：在 `Nemotron-3.5`（52 层 Top-6 MoE）100 步实测中，未开批不变但开启 `R3` 的 `BI=0` 组吞吐竟然反过来比无须 `R3` 的 `BI=1` 组慢 `13%`（`22,611` vs `25,931 tok/s`）！源码火焰图（`cases/nemotron/r3-return-path.md`）揭示真凶并非 GPU 内核，而是每词元 `52 x 6 = 312 B` 的 `uint8` 专家数组跨过了 `VLLM_MSGPACK_ZERO_COPY_THRESHOLD=256`，导致 EngineCore 每步为每个请求单独生成零拷贝 ZMQ 帧，前端进程堆积数百万个 `memoryview/ndarray` 碎片耗光 `86%` CPU；必须改为**仅在请求完成时一次性打包回传（Finish-Only Packed IPC）**才能消除该瓶颈，且需注意 `R3` 只能掩盖专家集合翻转而无法消除专家内部 GEMM 的数值核失配。

**追问 2：在具备前缀缓存（Prefix Caching）的混合架构模型（如包含 Mamba-2 / Gated DeltaNet 线性注意力层的 `Qwen3.5/4`、`Nemotron-H`、`Kimi-K3.1`）中，开启批大小不变模式（`BI=1`）为什么极易出现静默算错？该如何验证？**

纯自注意力层的每个词元 KV 槽位相互独立，前缀命中只需拼接块表；而状态空间与线性注意力层依赖**沿序列传递的循环状态（Recurrent / Conv State）**。`zero-mismatch-rl` 实战踩坑记录揭示了三处高危静默错误：① **状态声明漏拷**：Mamba-2 在对齐模式下共声明 `5` 份状态（1 个卷积滑窗 `conv_state` + 4 个时序块状态），早期缓存器仅拷贝了其中 `2` 份，导致凡是超过一个缓存块的长提示词命中后全部静默算错（GSM8K 从 `432/500` 暴跌至 `4/500`）；② **投机解码拓宽缓存后的尾部对齐错位**：卷积窗口若按 `conv_state.size(-1)` 尾部对齐写入而内核固定从 `[0, kernel_size - 1)` 读取，一旦开启 MTP 投机解码拓宽缓存槽就会读错历史帧；③ **预算截断块漏导出检查点**：Chunked Prefill 被单步 Token 预算截断在半块时，也必须强制导出末尾 `FP32` 边界检查点。验收时绝不能只跑短 Prompt 单测，必须构造**跨块边界长度、多请求邻居混排、Prefix Cache 命中与未命中对照、CUDA Graph 重放与 Eager 对照**的四维矩阵门禁。

**追问 3：既然 `VLLM_BATCH_INVARIANT=1` 会有约 `5% ~ 15%` 的推理吞吐损耗，线上生产服务与 RL 训练集群应该按什么准则决定开启还是关闭？**

应按业务对“数值可复现性 vs 极致单卡成本”的敏感度分级决策：① **必须强制开启（`BI=1` + TII）的场景**：大规模异步/分离式 RL 后训练（消除核失配尖峰后省去复杂裁剪调参，且异步流水带来的 `2.4x` 步吞吐收益远超单卡 `~8%` 核损耗）、金融/医疗合规审计回放、底层推理框架算子级二分排障（Bisect Debugging）以及高精度基准回归评测；② **可保持关闭（`BI=0`）的场景**：面向公网海量 C 端用户的常规高并发对话 API（`temperature > 0` 本就引入随机采样，最大化 Token/$ 吞吐与最小化 TTFT 优先级更高）。即便在关闭 `BI=0` 的集群上，也必须在启动前通过 `nsys` 核查未误链接批不变慢路径动态库。

## 常见误区

- **误区一：认为大模型在 `temperature=0` 下每次请求结果不同，是因为前向 GPU 内核里使用了非确定性的并发 `atomicAdd`，或者只要调一次 `torch.manual_seed(42)` 就能固定输出**。标准 LLM 前向传播几乎不含 `atomicAdd`，给定完全相同的批张量反复运行 `1,000` 次结果逐比特一致；随机种子仅控制采样随机数生成器，无法阻止 `RMSNorm`、`cuBLAS Matmul`、注意力切分与 `NCCL AllReduce` 随服务端并发批大小切换浮点归约顺序（缺乏 Batch Invariance）。
- **误区二：认为只要把解码 Split-KV 的切分份数固定为常数（如 `num_splits = 4`），或者在 `torch.library` 中只替换 `aten::mm` / `aten::addmm`，就能保证注意力与编译图满足批大小不变性**。注意力若分开归约历史缓存与新增词元会在非整块边界（如 `80 + 48`）多裂变出掩码半块，且动态并发下必须固定**每片词元长度（Fixed Split-Size）**而非总份数；同时 `torch.compile`（Inductor）会将矩阵乘降级为 `extern_kernels` 的 `.out` 重载，漏注册 `mm.out / addmm.out / bmm.out` 会使编译路径静默退回非不变厂商核。
- **误区三：认为在异策略或异步 RL 中，重要性采样比率爆炸完全是由策略版本陈旧（Weight Lag）引起的，或者用得分中心化（Score Centering）就能替代重要性采样实现无偏更新**。实验表明标准内核下高达 `442.54x` 峰中比的极端权重尖峰源自同权重下的**核失配（Kernel Mismatch）**；且得分中心化仅能消除一阶得分均值漂移 $\mathbb{E}_q[A]\mathbb{E}_q[s]$，无法修正协方差分布偏差 $\operatorname{Cov}_q(A, s) - \operatorname{Cov}_p(A, s)$，唯有“TII 核对齐控方差 + 无截断词元级 IS 保无偏”才能兼顾精确均值与有界二阶矩。

## 参考

- [Question406/LLM-interview-handbook — `questions/systems/sys-batch-invariance.md` & `questions/posttrain/pt-r3-routing-replay.md`（Pinned Commit `ff48b0cc`）](https://github.com/Question406/LLM-interview-handbook/blob/ff48b0ccb31c5361ff54cdc5f7b0ca13479e5952/content/handbooks/llm-interview/questions/systems/sys-batch-invariance.md)（公开面试题线索来源：涵盖 Batch Invariance 定义、`atomicAdd` 辨析与 MoE R3 路由重放对比；核实日期：2026-12-21）
- [Horace He & Thinking Machines Lab, *Defeating Nondeterminism in LLM Inference* (Connectionism, Sep 2025, DOI: `10.64434/tml.20250910`)](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) 与官方算子库 [thinking-machines-lab/batch_invariant_ops（Pinned Commit `f22b1fbe`）](https://github.com/thinking-machines-lab/batch_invariant_ops/tree/f22b1fbe534b1fe045080f44a970a441caaf3c4f)
- [Hu et al., *REINFORCE Zero: Kernel Alignment Unlocks Stable Asynchronous RL with Importance Sampling* (NVIDIA & Inferact)](https://github.com/hijkzzz/REINFORCE-Zero/blob/9fb4913f4b1e4a92a559850d3f08af31a0153e3c/ALGORITHM.md)（Pinned Commit `9fb4913f`：包含 TII 分解、Score Centering 协方差偏置恒等式与高斯二阶矩稳定性解析推导）
- [vllm-project/vllm — `vllm/model_executor/determinism/batch_invariant.py`、`csrc/layernorm_kernels.cu` & `docs/features/batch_invariance.md`（Pinned Commit `dd32042a`）](https://github.com/vllm-project/vllm/blob/dd32042a1eaee37a59056c49033ba84fb7de9552/vllm/model_executor/determinism/batch_invariant.py)
- [vllm-project/zero-mismatch-rl — `skill/numerical-contracts.md`、`appendix-bi-kernels.md` & `cases/nemotron/r3-return-path.md`（Pinned Commit `23659c18`）](https://github.com/vllm-project/zero-mismatch-rl/tree/23659c1857ea8d15952d4b1397a8835f42833b6f)
