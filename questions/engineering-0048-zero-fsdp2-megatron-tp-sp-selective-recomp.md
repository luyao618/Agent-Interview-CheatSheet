---
id: engineering-0048
title: 分布式训练状态分片与张量并行演进（ZeRO-1/2/3、PyTorch FSDP2、Megatron TP+SP 与选择性激活重计算）是如何协同消除显存冗余、分配器跨流膨胀与通信瓶颈的？
category: engineering
tags: [zero, fsdp2, dtensor, tensor-parallelism, sequence-parallelism, activation-checkpointing]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型系统与分布式训练面试题库（Question406/LLM-interview-handbook sys-zero-stages / nvidia-tensor-parallel 与 adongwanai/AgentGuide AI Infra 专题）扩展改编；ZeRO（arXiv:1910.02054）、ZeRO++（arXiv:2306.10209）、PyTorch FSDP（arXiv:2304.11277）、Megatron SP & Selective Recomputation（arXiv:2205.05198）及 PyTorch v2.6 FSDP2 / TorchTitan 官方源码核实（见参考）
status: published
updated: 2026-12-07
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-07
    updated: 2026-12-07
---

## 问题

在百亿至万亿参数大模型的预训练与长上下文微调中，单卡显存同时承受着**模型静态状态（参数、梯度、优化器状态）**与**动态中间激活（Activations）**的双重挤压，而跨机低带宽网络（RDMA/InfiniBand）与机内高带宽互联（NVLink/NVSwitch）又相差近一个数量级。围绕从 **数据并行状态分片（DDP $\to$ ZeRO-1/2/3 $\to$ ZeRO++ / HSDP）$\to$ PyTorch FSDP1 到 FSDP2 的底层内存与张量抽象重构 $\to$ Megatron 张量并行（TP）、经典序列并行（SP）与选择性激活重计算（Selective Activation Recomputation）** 的核心系统演进，请回答以下三个递进问题：

1. **ZeRO-1/2/3 状态显存账本与通信原语拆解，以及跨机低带宽下的 HSDP / ZeRO++ 优化**：在混合精度 AdamW 训练（参数量 $\Psi$，数据并行度 $N_d$）下，为什么 DDP 稳态模型状态需要 $16\Psi$ 字节，而 ZeRO-1、ZeRO-2、ZeRO-3 的稳态显存与每步集合通信量分别是多少？为什么 ZeRO-1/2 在消减 $4\times / 8\times$ 状态显存的同时**没有增加任何总通信字节数**，而 ZeRO-3 仅增加 $1.5\times$ 通信却在实际 `nvidia-smi` 中观测到显著高于 $\frac{16\Psi}{N_d}$ 的峰值显存？在跨机低带宽集群上，**HSDP（2D 混合分片）** 与 **ZeRO++（`qwZ`、`hpZ`、`qgZ`）** 是如何将跨节点通信量压缩 $4\times$ 乃至限制在节点内部的？
2. **为什么 PyTorch 要废弃基于 `FlatParameter` 的 FSDP1 并全面转向基于 `DTensor` 的 FSDP2（`fully_shard`）？** 请从底层参数表示、多维并行组合性（如冻结部分参数、逐层异构混合精度、免通信分片 Checkpoint）以及 **CUDA 缓存分配器（Caching Allocator）跨流生命周期管理** 剖析 FSDP1 的痛点：为什么 FSDP1 依赖 `recordStream` 会在快 CPU 线程下触发流间内存池失控膨胀与阻塞式 `cudaMalloc retry`（被迫引入 CPU 限速器），而 FSDP2 如何通过流间显式 `CUDA Event` 队列与 `untyped_storage().resize_(0)` 实现零 `recordStream`、零 CPU 同步的确定性峰值显存？
3. **Megatron 张量并行（TP）为什么要与经典序列并行（SP）及选择性激活重计算（Selective Recomputation）联合设计？** 请推导单层 Transformer 的精确激活显存公式 $sbh\left(34 + \frac{5as}{h}\right)$：为什么纯 TP（列并行接行并行）每层前反向各需 2 次 `All-Reduce`，却把 LayerNorm 与 Dropout 的 $10sbh$ 激活留作未分片冗余？结合共轭算子 $(g, \bar{g})$ 证明 **TP + SP 将 `All-Reduce` 拆解为 `All-Gather + Reduce-Scatter` 后为何通信字节数完全不变却把非矩阵乘激活砍掉 $t$ 倍**，并对比全量重计算、经典选择性重计算与现代 **TorchTitan `torch_remat` 区域策略（如 MoE `w13` 重算）** 的算力-显存权衡。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-07

**大规模分布式训练消除显存墙与通信墙的核心工程脉络，是“按数据生命周期拆解集合通信、用逐参数 `DTensor` 与显式存储缩放取代扁平拼接缓冲、并将激活张量按‘字节/FLOPs 比值’做精准分片或重算”：（1）在模型状态轴上，混合精度 AdamW 每参数占 $2\text{B}\text{（BF16 权重）}+2\text{B}\text{（BF16 梯度）}+12\text{B}\text{（FP32 主权重与一二阶矩 }m,v\text{）}=16\Psi$ 字节；将 Ring `All-Reduce`（通信量 $2M=4\Psi$ 字节，$M=2\Psi$）拆解为等价的 `Reduce-Scatter`（$M$）与 `All-Gather`（$M$）两半后，ZeRO-1/2 借“只归约本卡负责更新的分片、更新后再聚合权重”在不增加哪怕 1 字节总通信量（仍为 $2M$）的前提下将稳态压至 $(4+\frac{12}{N_d})\Psi$ 与 $(2+\frac{14}{N_d})\Psi$，ZeRO-3 进一步在每次前向和反向按层动态 `All-Gather` 权重并用完即弃，以 $3M$（$1.5\times$ DDP）通信换取 $\frac{16\Psi}{N_d}$ 线性缩放（峰值需额外计入双缓冲在途完整层参数与单层完整梯度桶），跨机场景则通过 HSDP 2D 网格（机内分片、机间复制）或 ZeRO++（INT8 前向权重 `qwZ` + 机内二级副本免跨机反向 `hpZ` + INT4 两跳 `All-to-All` 精确梯度归约 `qgZ`）把跨节点流量从 $3M$ 压至 $0.75M$；（2）在框架演进轴上，FSDP1 将多参数强行拍平拼接为 `FlatParameter` 破坏了逐参数冻结/量化与多维并行正交性，且在通信流生产、默认计算流消费的模型下依赖 `recordStream`——当快 CPU 线程超前发射内核时，生产者流专属缓存池无法及时回收复用，诱发严重的虚高预留显存乃至全局阻塞的 `cudaMalloc retry`；PyTorch FSDP2（`fully_shard`）改用第 0 维分片的原生 `DTensor`，在默认流上通过 `untyped_storage().resize_(full/0)` 原地伸缩生命周期，并用 `AllGatherState` 单槽位 `CUDA Event` 衔接替代 `recordStream` 与 CPU 限速器，达成更低且完全确定的显存上界；（3）在激活与层内并行轴上，单层激活 $sbh(34 + 5as/h)$ 中纯 TP 无法切分逐元素区间的 $10sbh$，Megatron 序列并行（SP）利用 `All-Reduce = Reduce-Scatter + All-Gather` 的带宽等价性让激活在 LayerNorm/Dropout 区间沿序列维切分为 $s/t$，零额外通信即将激活压至 $\frac{sbh}{t}(34 + 5as/h)$；再叠加仅重算“高显存占比、低计算量”注意力分数的选择性重计算（或 FlashAttention / TorchTitan MoE `w13` 区域重算），仅付约 $2\%\sim 4\%$ 算力代价即可削减逾 $5\times$ 激活显存。**

在深入推导之前，建议结合题库内已有相关题目串联完整的分布式系统知识图谱：关于跨节点深度切分的流水线并行（GPipe、1F1B、Zero Bubble 与双向重叠 DualPipe），请参阅 [llm-0049](llm-0049-pipeline-parallelism-1f1b-zero-bubble-dualpipe.md)；关于超长上下文在注意力内部沿序列切分的 Ring Attention、DeepSpeed-Ulysses 与 2D 混合序列并行（USP，即 Context Parallelism），请参阅 [llm-0033](llm-0033-ring-attention-ulysses-sequence-parallelism.md)；关于细粒度 MoE 模型的专家并行（EP、DeepEP 与 EPLB）及 `EP × FSDP2` 正交梯度边界，请参阅 [engineering-0047](engineering-0047-moe-expert-parallelism-deepep-eplb.md)；关于矩阵正交化优化器 Muon 在 ZeRO-1 下的聚合机制、微缩放低比特浮点（FP8 / NVFP4）与推理静态显存预算，请参阅 [llm-0050](llm-0050-muon-newton-schulz-muonclip-optimizer.md)、[llm-0048](llm-0048-fp8-nvfp4-mxfp4-microscaling-training-inference.md) 与 [llm-0016](llm-0016-quantization-local-memory-budget.md)；关于 RL 后训练中 FSDP 训练态向 TP 推理态共卡重分片（3D-HybridEngine），请参阅 [engineering-0046](engineering-0046-rl-post-training-infra-hybridflow-mismatch-async.md)。

---

### 1. ZeRO-1/2/3、HSDP 与 ZeRO++：状态显存账本与集合通信原语拆解

#### 1.1 为什么混合精度训练是 $16\Psi$，以及为什么拆开 `All-Reduce` 就能白省 $8\times$ 显存？

设模型参数总量为 $\Psi$，前反向计算采用 `BF16/FP16`（单元素 $2\text{ B}$，整套半精度模型体积记为 $M = 2\Psi$ 字节），优化器采用标准混合精度 AdamW（Rajbhandari et al., `arXiv:1910.02054`）：为了防止极小学习率更新量 $\Delta w = -\eta \frac{\hat{m}}{\sqrt{\hat{v}}+\epsilon}$ 在半精度尾数下发生下溢归零（Swamping），必须维护 `FP32` 主权重副本（$4\Psi$）、`FP32` 一阶动量 $m$（$4\Psi$）与 `FP32` 二阶方差 $v$（$4\Psi$），合计优化器状态 $K\Psi = 12\Psi$ 字节，加上 `BF16` 参数（$2\Psi$）与 `BF16` 梯度（$2\Psi$），单卡完整副本共需 **$2\Psi + 2\Psi + 12\Psi = 16\Psi$ 字节**。

理解 ZeRO 通信效率的第一性原理在于：**带宽最优的 Ring `All-Reduce` 在物理实现上本就是由 1 次 `Reduce-Scatter`（每卡收发 $\frac{N_d-1}{N_d}M \approx M$ 字节，使 Rank $i$ 拿到第 $i$ 片的完整全局规约和）紧接 1 次 `All-Gather`（每卡再收发 $\approx M$ 字节拼回全量）串联而成，总通信体积为 $2\frac{N_d-1}{N_d}M \approx 2M$（即 $4\Psi$ 字节）**。普通 DDP 因为每张卡都要各自冗余更新全量参数，被迫在梯度阶段跑完整个 `All-Reduce`；而一旦按 DP Rank 分片优化器责任，通信时序即可无损重排：

| 策略阶段 | 分片对象 | 单卡稳态显存（字节） | 单卡真实峰值状态显存（含瞬态缓冲） | 每步单卡通信原语拆解（以 $M=2\Psi$ 计，渐近值） |
| :--- | :--- | :--- | :--- | :--- |
| **标准 DDP** | 无（全量复制） | $16\Psi$ | $16\Psi + B_{\text{bucket}}$ | 反向梯度 `All-Reduce` = **$2M$**（$4\Psi\text{ B}$） |
| **ZeRO-1 ($P_{os}$)** | 优化器状态（$12\Psi$） | $\left(4 + \frac{12}{N_d}\right)\Psi \approx 4\Psi$ | $\left(4 + \frac{12}{N_d}\right)\Psi$ | 反向梯度 `Reduce-Scatter`（$M$）+ 更新后参数 `All-Gather`（$M$）= **$2M$（$1.0\times$）** |
| **ZeRO-2 ($P_{os+g}$)** | 优化器 + 梯度（$14\Psi$） | $\left(2 + \frac{14}{N_d}\right)\Psi \approx 2\Psi$ | $\left(2 + \frac{14}{N_d}\right)\Psi + M_{\text{layer}}$ | 反向逐层梯度算完即 `Reduce-Scatter` 后释放（$M$）+ 更新后参数 `All-Gather`（$M$）= **$2M$（$1.0\times$）** |
| **ZeRO-3 / FSDP ($P_{os+g+p}$)** | 全部三态（$16\Psi$） | $\frac{16}{N_d}\Psi$ | $\frac{16}{N_d}\Psi + k_{\text{pre}} M_{\text{layer}} + M_{\text{grad\_layer}}$ | 前向权重 `All-Gather`（$M$）+ 反向权重 `All-Gather`（$M$）+ 反向梯度 `Reduce-Scatter`（$M$）= **$3M$（$1.5\times$）** |
| **ZeRO++**（跨机维度） | 三态 + 机内二级副本 `hpZ` | $\left(\frac{16}{N_d} + \frac{2}{G_{\text{intra}}}\right)\Psi$ | 同上 + 量化重排临时缓冲 | `qwZ` 前向 INT8 `AG`（$0.5M$）+ `hpZ` 反向跨机 `AG`（**$0$**）+ `qgZ` INT4 `A2A`（$0.25M$）= **$0.75M$（省 $4\times$）** |

1. **面试必答陷阱：为什么 `nvidia-smi` 看到的 ZeRO-3 / FSDP 峰值显存远高于纸面稳态 $\frac{16\Psi}{N_d}$？**
   稳态公式只统计了 Step 间隔期的静态分片。在热路径执行某层（参数体积 $M_{\text{layer}}$）时，为了掩盖通信延迟必须开启预取（Prefetching，$k_{\text{pre}}=2$ 即当前层计算缓冲区 + 下一层在途 `All-Gather` 缓冲区），反向时还要同时驻留当前层未分片的完整梯度等待 `Reduce-Scatter`，外加激活显存、NCCL 通信通道缓冲区以及 CUDA 缓存分配器块对齐碎片。若包装粒度过粗（如把整个 Embedding + LM Head 或数个巨型层打成一个单元），瞬态工作区 $3 M_{\text{unit}}$ 就会直接撑爆 HBM。
2. **跨机带宽墙治理：HSDP（2D Hybrid Sharding）与 ZeRO++ 三剑客**：
   当集群扩展到数百张卡、单卡微批次被迫变小时，ZeRO-3 每层横跨低速机间网络（IB/RoCE）的 2 次权重 `All-Gather` 难以被计算完全掩盖：
   - **HSDP（2D `DeviceMesh(dp_replicate, dp_shard)`）**：顺应物理拓扑，仅在节点内（如 $G_{\text{intra}}=8$ 张 NVSwitch 互联 GPU）执行 `ZeRO-3` 分片（`All-Gather` 与 `Reduce-Scatter` 全锁死在机内高带宽域），跨节点仅在每次梯度累积的**最后一个微批次**于独立 `all_reduce_stream` 上做一次分片梯度的跨机 `All-Reduce`（代价是模型须放进单机 8 卡总显存）。
   - **ZeRO++（Wang et al., `arXiv:2306.10209`）**：当超大模型单机放不下必须跨机 ZeRO-3 时，针对三次集合通信逐一击破：① **`qwZ`（前向权重 INT8 分块量化）**：将前向 `All-Gather` 压缩为 `INT8`（$M \to 0.5M$）；② **`hpZ`（层级权重分区，对应 FSDP2 的 `reshard_after_forward: int = 8`）**：前向算完后不切回全局 $1/N_d$，而是保留单机内完整的二级分区（每卡多花 $2\Psi/8$ 显存），使反向传播权重 `All-Gather` 100% 转化为机内 NVLink 通信（跨机流量 **$M \to 0$**）；③ **`qgZ`（基于两跳 All-to-All 的 INT4 量化梯度通信）**：若直接在树/环状 `Reduce-Scatter` 中做 `INT4` 逐跳累加，多次“量化 $\to$ 求和 $\to$ 再量化”会严重放大舍入误差导致训练发散；`qgZ` 改为先在机内 NVLink 做高精度归约，再通过切片重排与单次跨机 `INT4 All-to-All` 直达目标节点，在目标卡反量化回高精度后再求和，零多跳误差累积地将跨机梯度流量压至 **$0.25M$**，实现 $3M \to 0.75M$ 的 **$4\times$ 跨机流量削减**。

---

### 2. 从 FSDP1 到 PyTorch FSDP2（`fully_shard`）：`DTensor` 重构与零 `recordStream` 确定性显存

Meta 在 PyTorch 2.4~2.6 与官方预训练框架 `TorchTitan` 中彻底重写了 FSDP 架构（FSDP2：`torch.distributed.fsdp.fully_shard`）。两代架构的核心工程差异直击大模型系统的底层痛点：

```text
FSDP1 (FlatParameter + recordStream 隐患):
  多个 nn.Parameter ──► 强行拍平拼接为 1D FlatParameter (破坏逐参数冻结/LoRA/FP8 异构属性，Checkpoint 需额外通信拆拼)
  AllGather 通信流分配块 B ──► 计算流消费 B (打上 recordStream) ──► 快 CPU 线程连跑 8 层后 GPU 才算完第 1 层！
  └─► 通信流专属内存池无法复用旧块被迫狂调新块 ──► 抢光计算流激活显存 ──► 触发全局同步阻塞的 cudaMalloc retry!

FSDP2 (Per-Parameter DTensor + Resize + 显式 CUDA Event 队列):
  每个 nn.Parameter 独立表示为 dim-0 Shard(0) 的 DTensor (动态类交换 FSDPModule，免通信 Sharded State Dict)
  AllGather 仅维护固定槽位缓冲 (prev_all_gather_state.event 门控复用，零 recordStream、零 CPU 同步阻塞！)
  └─► copy_out 拷入默认流 unsharded_param [storage.resize_(full)] ──► 前向算完默认流立即 storage.resize_(0) 确定性归零!
```

1. **告别 `FlatParameter`：为什么逐参数 `DTensor` 对现代训练至关重要？**
   - **FSDP1 的刚性束缚**：FSDP1 将包装单元内所有参数拍平拼接成单一一维 `FlatParameter` 以合并通信。这导致同一单元内**无法优雅混用冻结参数与可训练参数**（如多模态冻结 ViT 部分层或 DoRA/LoRA 微调）、无法对不同参数施加异构量化/精度策略（如线性层用微缩放 `FP8/MXFP8` 而归一化层用 `FP32`），且保存/加载 `state_dict` 与接入 `Tensor Parallel` 时的 2D 分片切片逻辑高达数千行脆弱代码。
   - **FSDP2 的组合式契约（`@contract` + 动态子类化）**：对照 `pytorch/pytorch` 的 `_fully_shard` 源码，`fully_shard(module)` 不再包裹一层多余的 `nn.Module` 外壳（保持 `named_parameters()` 参数名丝毫不变），而是动态构造继承自 `(FSDPModule, type(module))` 的新类替换 `module.__class__`，并将每个参数独立表示为沿第 0 维分片的 `DTensor(..., placements=[Shard(0)])`。通信合并改由 `_fsdp_collectives.py` 中的 `torch._foreach_copy_` 将一组 `DTensor` 本地分片批量拷入单块连续缓冲区完成：既保住了单次大包 `all_gather_into_tensor` 的带宽效率，又天然支持无损挂载 `Meta-Device` 延迟初始化（先在 `meta` 设备零显存建图并完成 `fully_shard` 分片，再调 `model.to_empty(device="cuda")` 仅分配本卡 $1/N_d$ 显存）、免通信直接存取分布式 Checkpoint（DCP），以及与 `TP / EP / CP` 在多维 `DeviceMesh` 上任意正交组合。
2. **根治 CUDA Caching Allocator 跨流显存虚胖与 `cudaMalloc retry`**：
   - **FSDP1 的跨流生命周期灾难（Zhao et al., `arXiv:2304.11277` §3.4）**：PyTorch 缓存分配器在 **CPU 线程发起分配请求的瞬间**就必须决定复用哪个空闲内存块，且内存池严格按 Stream 隔离。FSDP1 在独立的生产者流（`all_gather` 流）分配完整权重张量，交给默认计算流消费并调用 `tensor.record_stream(compute_stream)` 防止提前踩踏。当 Python/CPU 线程远快于 GPU 矩阵计算超前入队（Run-ahead）时，GPU 尚未跑完前几层，生产者流此前分配的所有块都因 `recordStream` 未到期而禁止复用，被迫不断向驱动申请新显存块；更致命的是，这些块日后即便释放也归属于生产者流内存池，默认计算流分配激活时根本拿不到，最终触发极其昂贵的全设备同步清空缓存（`cudaFree` + `cudaMalloc retry`），吞吐断崖式暴跌！FSDP1 被迫引入 `limit_all_gathers` 在 CPU 侧强行同步阻塞线程以限速（最多允许 2 个在途 All-Gather）。
   - **FSDP2 的零 `recordStream`、零 CPU 同步设计**：对照 `_fsdp_param_group.py` 与 `_fsdp_param.py`，FSDP2 将“跨流通信缓冲”与“默认流模型参数”彻底解耦：① 通信侧通过 `FSDPCommContext.all_gather_state` 保存上一层 `AllGatherResult` 引用及其 `copy_out` 完成事件 `event`，下一层发起预取前由通信流在 GPU 侧执行 `wait_event(prev_event)` 后安全释放复用旧缓冲，全程最多同时存活 2 块通信缓冲，**既不需要 `recordStream` 也不阻塞任何 CPU 线程（对 `CUDA Graph` 与 `torch.compile` 极其友好）**；② 参数侧在默认流中通过 `untyped_storage().resize_(full_size)` 动态注水承载 `copy_out` 数据，本层前向一结束立即在默认流同步调用 `untyped_storage().resize_(0)` 原地归零释放回默认流内存池供下一层激活无缝复用（在 `TorchTitan` Llama-7B 8xH100 实测中，FSDP2 比 FSDP1 峰值显存再降 $7\%$ 且获得更高 MFU）。
   - **统一 `BACKWARD_PRE` 预取修复嵌套死锁**：FSDP1 曾提供 `BACKWARD_POST` 选项但会在嵌套模块场景下因反向钩子顺序错乱导致预取错位；FSDP2 直接移除该选项，基于前向真实执行轨迹记录 `post_forward_order` 栈，强制采用唯一正确的 `BACKWARD_PRE` 反向预取重叠上一层 `Reduce-Scatter` 与下一层 `All-Gather`。

---

### 3. Megatron TP + 经典序列并行（SP）+ 选择性激活重计算：激活显存的精确手术刀

#### 3.1 单层激活公式 $sbh(34 + 5as/h)$ 精确账本与为什么纯 TP 留了 $10sbh$ 尾巴

ZeRO / FSDP 只切分与输入长度无关的模型参数状态，**完全不减少随微批次 $b$、序列长度 $s$、隐藏维 $h$、注意力头数 $a$ 暴涨的前向保存激活（Saved Tensors for Backward）**。按照 Korthikanti et al.（Megatron-LM SP 论文，`arXiv:2205.05198` §4.1）在 16-bit 精度（每元素 $2\text{ B}$，Dropout 掩码每元素 $1\text{ B}$）下的严格推导，单层标准 Transformer 为反向传播必须驻留的激活由三部分相加而成：
1. **Attention 块（共 $11sbh + 5as^2b$ 字节）**：QKV 共享输入（$2sbh$）+ $QK^\top$ 所需的 $Q, K$（$4sbh$）+ Softmax 输出概率矩阵（$2as^2b$）+ Attention Dropout 掩码（$1as^2b$）+ 乘以 $V$ 所需的 Dropout 输出（$2as^2b$）与 $V$ 张量（$2sbh$）+ 输出投影输入（$2sbh$）+ 残差 Dropout 掩码（$1sbh$）。
2. **MLP 块（共 $19sbh$ 字节）**：第一线性层 $h \to 4h$ 输入（$2sbh$）+ 激活函数 GeLU 输入（$8sbh$）+ 第二线性层 $4h \to h$ 输入（$8sbh$）+ 残差 Dropout 掩码（$1sbh$）（注：若为现代 Llama/Qwen 的 SwiGLU，门控双支路会令 MLP 激活系数进一步升高）。
3. **两个 LayerNorm / RMSNorm（共 $4sbh$ 字节）**：每个归一化层各自保存其输入张量 $2sbh$。

三项合计得到著名的无并行单层激活基准：**$M_{\text{act}} = sbh\left(34 + \frac{5as}{h}\right)$ 字节**。当引入并行度为 $t$ 的标准 **Megatron 张量并行（Pure TP：QKV 与 MLP 上投影按列切分无通信，Attention 输出投影与 MLP 下投影按行切分并在出口做 `All-Reduce`）** 时：Attention 与 MLP 内部的矩阵乘及分数项被均摊为 $\frac{1}{t}$，但处于两个 `All-Reduce` 之间的 **2 个 LayerNorm（$4sbh$）、2 个残差 Dropout 掩码（$2sbh$）以及 Attention/MLP 入口在 `All-Reduce` 后各卡完全相同的输入副本（$4sbh$），合计整整 $10sbh$ 字节在 $t$ 张卡上完全重复存储**，单层激活停滞在 $sbh\left(10 + \frac{24}{t} + \frac{5as}{ht}\right)$！当 $t=8$ 时，$10sbh$ 顽固下界直接占了除注意力分数外激活总量的 $10 / (10 + 3) = \mathbf{76.9\%}$。

#### 3.2 序列并行（SP）的共轭算子 $(g, \bar{g})$ 带宽守恒与选择性重计算演进

1. **为什么 TP + SP 不多花 1 字节通信就能把 $10sbh$ 也除以 $t$？**
   既然 LayerNorm、残差相加与 Dropout 在序列位置 $s$ 上彼此完全独立（逐词元操作），完全没必要在行并行层出口做完整的 `All-Reduce` 还原出 $[b, s, h]$！Megatron **Sequence Parallelism（SP）** 在 TP 组内将非 TP 区间的激活沿序列维切分为 $[b, s/t, h]$，并引入一对互为反向传播共轭的通信算子 $(g, \bar{g})$：
   - **进入列并行层前（算子 $g$）**：前向执行 **`All-Gather`**（拼回完整 $[b, s, h]$ 喂给列并行 GEMM，且利用重叠技术无需额外保存完整副本），反向传播自动对应 **`Reduce-Scatter`**（汇总各卡对输入的梯度分片）；
   - **离开行并行层后（算子 $\bar{g}$）**：前向不再做 `All-Reduce`，而是只做一半——执行 **`Reduce-Scatter`** 直接产出序列分片 $[b, s/t, h]$ 交给本地 LayerNorm 与 Dropout，反向传播自动对应 **`All-Gather`**。
   - **通信带宽严格等价证明**：在纯 TP 中，单层正反向共有 4 次 Ring `All-Reduce`（前向 2 次、反向 2 次），每次通信量 $2\frac{t-1}{t}sbh$，总计 $8\frac{t-1}{t}sbh$；在 `TP + SP` 中，4 次 `All-Reduce` 恰好被一对一拆解为 **4 次 `All-Gather` + 4 次 `Reduce-Scatter`**，每次通信量均为 $\frac{t-1}{t}sbh$，总字节数依然精确等于 **$8\frac{t-1}{t}sbh$（零额外带宽开销！）**，同时 LayerNorm 与 Dropout 计算量也降为 $1/t$，单层激活彻底降为 $\frac{sbh}{t}\left(34 + \frac{5as}{h}\right)$！（注：切勿将此处配合 TP 切分逐元素层的经典 Megatron `SP` 与切分注意力内部 $QK^\top V$ 的长上下文 `Context Parallelism` [llm-0033](llm-0033-ring-attention-ulysses-sequence-parallelism.md) 混为一谈，二者在现代 5D 并行中互补共存。）
2. **从经典选择性重计算到 FlashAttention 与 TorchTitan `torch_remat` 区域策略**：
   全量激活重计算（Full Checkpointing）虽然把单层激活压到仅存层输入 $\frac{2sbh}{t}$，但反向传播要整层重跑一遍全部线性大矩阵乘，白白增加 **$30\%\sim 39\%$ 的额外 FLOPs 开销**。系统优化的黄金准则是**按“节省显存字节 / 重算 FLOPs 比值”排序，只重算高显存、低算力的算子**：

| 激活内存优化配置（以 GPT-3 $h=12288, a=96, s=2048, t=8$ 为例，此时 $\frac{5as}{h}=80$） | 单层激活显存闭式公式（字节） | GPT-3 单层系数（$\times sbh$） | 反向重算额外 FLOPs 代价 | 现代演进与工程落点 |
| :--- | :--- | :---: | :---: | :--- |
| **Pure TP（无重算）** | $sbh\left(10 + \frac{24}{t} + \frac{5as}{ht}\right)$ | $23.00$ | $0\%$ | $10sbh$ 未分片 + $O(s^2)$ 分数矩阵迅速 OOM |
| **TP + SP（无重算）** | $\frac{sbh}{t}\left(34 + \frac{5as}{h}\right)$ | $14.25$ | $0\%$ | 零通信增量消除了 $10sbh$ 冗余，但长序列下 $\frac{5as}{ht}$ 仍占 $70\%$ |
| **TP + SP + 选择性重计算（Selective AC）** | **$\frac{34 sbh}{t}$** | **$4.25$（省 $5.41\times$）** | **仅 $\approx 2.7\%$** | 仅丢弃并重算 $QK^\top \to \text{Softmax} \to \text{Dropout} \to \cdot V$，显存彻底与 $s$ 呈线性且与头数 $a$ 解耦（现代直接由 **FlashAttention** 片上 SRAM 在线重算原生融合实现！） |
| **TP + SP + 全量重计算（Full AC）** | $\frac{2 sbh}{t}$（对应 ZeRO-R $P_a$） | $0.25$ | 高达 $33\%\sim 39\%$ | 重算全部 QKV/MLP 巨型 GEMM，严重拉低集群 MFU，仅在极限显存急救时按层开启 |
| **TorchTitan `DefaultActivationRematConfig`** | 语义区域级精确控权 + `block_overrides` | 按需裁剪峰值块 | 最小化按层按算子损耗 | FlashAttention 已消去 $5as^2b$ 后，MoE 路由专家 `w13` 分组投影（随 Top-$K$ 膨胀）成为新大头；默认仅重算 `*routed_experts.w13.*` 而保留 `w2` 与 `All-to-All` 通信输出，并支持仅对少数层开重算或异步 `CPU Offload`（末层留 GPU 防同步气泡） |

---

### 4. 可运行 Python 3 标准库仿真：ZeRO/FSDP2 显存通信账本、跨流分配器生命周期与 TP+SP 数值等价验证

以下脚本仅使用 Python 3 标准库（`typing`），端到端复现并断言核验了：（1）`DDP / ZeRO-1/2/3 / FSDP2 / ZeRO++` 在 7.5B 模型 64 卡下的精确稳态/峰值显存与通信倍数；（2）快 CPU 超前入队时 FSDP1 无同步限速下的流内存池失控膨胀 vs FSDP2 基于 `AllGatherState` 事件门控与 `resize_(0)` 的确定性显存上界；（3）Korthikanti et al. 在 GPT-3 175B 配置下各并行与选择性重计算组合的精确激活缩减倍数；（4）纯 TP（`All-Reduce`）与 `TP + SP`（`All-Gather + Reduce-Scatter`）在分片矩阵前向传播上的严格数值等价与通信元素数守恒：

```python
from typing import Dict, List, Tuple


def zero_state_and_comm_budget(
    num_params: int,
    dp_degree: int,
    layer_params: int = 0,
    inflight_all_gathers: int = 2,
    bytes_per_elem: int = 2,
) -> Dict[str, Dict[str, float]]:
    """Compute steady-state & peak model-state memory (bytes) and per-step comm volume (bytes).

    Follows Rajbhandari et al. (ZeRO, arXiv:1910.02054) mixed-precision Adam accounting:
    2B param + 2B grad + 12B FP32 master weight & moments (m, v) = 16 * Psi bytes,
    plus ZeRO++ (Wang et al., arXiv:2306.10209 Table 1) cross-node communication breakdown.
    """
    assert num_params > 0 and dp_degree >= 1 and bytes_per_elem == 2
    psi = float(num_params)
    rf = (dp_degree - 1.0) / dp_degree  # exact ring collective factor (N-1)/N
    model_bytes = bytes_per_elem * psi  # M = 2 * Psi bytes for BF16/FP16 weights

    # Transient workspace for ZeRO-3 / FSDP2: inflight unsharded layer params + 1 layer unsharded grad
    fsdp_workspace = inflight_all_gathers * (bytes_per_elem * layer_params) + bytes_per_elem * layer_params

    return {
        "DDP": {
            "steady_bytes": 16.0 * psi,
            "peak_state_bytes": 16.0 * psi,
            "comm_bytes_asymptotic": 2.0 * model_bytes,       # 2 * M = 4 * Psi bytes
            "comm_bytes_exact_ring": 2.0 * rf * model_bytes,  # RS + AG
        },
        "ZeRO-1": {
            "steady_bytes": (4.0 + 12.0 / dp_degree) * psi,
            "peak_state_bytes": (4.0 + 12.0 / dp_degree) * psi,
            "comm_bytes_asymptotic": 2.0 * model_bytes,
            "comm_bytes_exact_ring": 2.0 * rf * model_bytes,  # Grad AR (or RS + Param AG)
        },
        "ZeRO-2": {
            "steady_bytes": (2.0 + 14.0 / dp_degree) * psi,
            "peak_state_bytes": (2.0 + 14.0 / dp_degree) * psi + bytes_per_elem * layer_params,
            "comm_bytes_asymptotic": 2.0 * model_bytes,
            "comm_bytes_exact_ring": 2.0 * rf * model_bytes,  # Grad RS + Updated-Param AG
        },
        "ZeRO-3_FSDP2": {
            "steady_bytes": (16.0 / dp_degree) * psi,
            "peak_state_bytes": (16.0 / dp_degree) * psi + fsdp_workspace,
            "comm_bytes_asymptotic": 3.0 * model_bytes,       # 1.5x DDP: Fwd AG + Bwd AG + Grad RS
            "comm_bytes_exact_ring": 3.0 * rf * model_bytes,
        },
        "ZeRO++": {
            # Secondary intra-node partition (hpZ) adds 2*Psi / intra_node_gpus; cross-node comm drops 4x:
            # 0.5M (INT8 Fwd AG: qwZ) + 0 (intra-node Bwd AG: hpZ) + 0.25M (INT4 2-hop All-to-All: qgZ) = 0.75M
            "steady_bytes": (16.0 / dp_degree + 2.0 / min(dp_degree, 8)) * psi,
            "peak_state_bytes": (16.0 / dp_degree + 2.0 / min(dp_degree, 8)) * psi + fsdp_workspace,
            "comm_bytes_asymptotic": 0.75 * model_bytes,
            "comm_bytes_exact_ring": 0.75 * rf * model_bytes,
        },
    }


def simulate_allocator_lifetime(
    num_layers: int,
    layer_param_mb: int,
    cpu_ahead_steps: int,
    mode: str,
) -> Dict[str, int]:
    """Contrast FSDP1 multi-stream recordStream hazard vs FSDP2 deterministic event-queue free.

    cpu_ahead_steps: how many layers CPU enqueue runs ahead before GPU compute finishes a layer.
    """
    assert mode in ("fsdp1_no_limiter", "fsdp2_deterministic")
    all_gather_pool_free: List[int] = []
    in_use_ag_blocks: List[Tuple[int, int]] = []  # (gpu_finish_step, size_mb)
    unsharded_param_live_mb = 0
    peak_reserved_mb = 0
    total_allocated_from_cuda_mb = 0

    for cpu_step in range(num_layers):
        gpu_done_step = cpu_step - cpu_ahead_steps
        # Reclaim blocks whose GPU consumer events have completed
        still_busy: List[Tuple[int, int]] = []
        for finish_step, sz in in_use_ag_blocks:
            if finish_step <= gpu_done_step:
                all_gather_pool_free.append(sz)
            else:
                still_busy.append((finish_step, sz))
        in_use_ag_blocks = still_busy

        if mode == "fsdp1_no_limiter":
            # CPU races ahead without blocking on copy_out event: every layer grabs a fresh AG block
            # while recordStream prevents immediate reuse until GPU catches up cpu_ahead_steps later!
            if all_gather_pool_free:
                block_mb = all_gather_pool_free.pop()
            else:
                block_mb = layer_param_mb
                total_allocated_from_cuda_mb += block_mb
            in_use_ag_blocks.append((cpu_step, block_mb))
            live_mb = sum(sz for _, sz in in_use_ag_blocks) + sum(all_gather_pool_free)
            peak_reserved_mb = max(peak_reserved_mb, live_mb)
        else:
            # FSDP2 (_fsdp_param_group.py): holds at most 1 current + 1 prefetched AllGatherState,
            # waits on prev_all_gather_state.event before reusing buffer (zero recordStream / CPU sync),
            # and frees unsharded_param deterministically on default stream via storage.resize_(0)!
            max_ag_buffers = 2
            while len(in_use_ag_blocks) >= max_ag_buffers:
                _, freed = in_use_ag_blocks.pop(0)
                all_gather_pool_free.append(freed)
            if not all_gather_pool_free:
                total_allocated_from_cuda_mb += layer_param_mb
                all_gather_pool_free.append(layer_param_mb)
            block_mb = all_gather_pool_free.pop()
            in_use_ag_blocks.append((cpu_step, block_mb))
            # Default stream resize_(full) -> compute -> resize_(0): 1 active layer param at a time
            unsharded_param_live_mb = layer_param_mb
            live_mb = total_allocated_from_cuda_mb + unsharded_param_live_mb
            peak_reserved_mb = max(peak_reserved_mb, live_mb)

    return {
        "peak_reserved_mb": peak_reserved_mb,
        "cuda_malloc_pool_mb": total_allocated_from_cuda_mb,
    }


def megatron_layer_activation_bytes(
    seq_len: int,
    micro_batch: int,
    hidden_dim: int,
    num_heads: int,
    tp_degree: int = 1,
    sequence_parallel: bool = False,
    recompute_mode: str = "none",
) -> float:
    """Exact per-layer Transformer activation formulas from Korthikanti et al. (arXiv:2205.05198 Table 2)."""
    assert recompute_mode in ("none", "selective", "full")
    sbh = float(seq_len * micro_batch * hidden_dim)
    attn_score_ratio = 5.0 * num_heads * seq_len / hidden_dim  # 5 * a * s / h

    if recompute_mode == "full":
        # Store only layer input hidden state: 2*s*b*h (or 2*s*b*h/t with Sequence Parallelism / ZeRO-R P_a)
        return (2.0 * sbh / tp_degree) if sequence_parallel else (2.0 * sbh)

    if tp_degree == 1:
        return sbh * 34.0 if recompute_mode == "selective" else sbh * (34.0 + attn_score_ratio)

    if not sequence_parallel:
        # Pure TP leaves LayerNorms & Dropouts (10*s*b*h) unsharded!
        if recompute_mode == "none":
            return sbh * (10.0 + 24.0 / tp_degree + attn_score_ratio / tp_degree)
        return sbh * (10.0 + 24.0 / tp_degree)

    # TP + Sequence Parallelism: splits the remaining 10*s*b*h along sequence dimension s/t
    if recompute_mode == "none":
        return sbh * (34.0 + attn_score_ratio) / tp_degree
    return sbh * (34.0 / tp_degree)


def verify_tp_sp_numerical_equivalence(
    x: List[List[float]],
    w_col: List[List[float]],
    w_row: List[List[float]],
    tp_degree: int = 2,
) -> Tuple[List[List[float]], List[List[float]], int, int]:
    """Verify exact equivalence of Pure TP (All-Reduce) vs TP+SP (All-Gather + Reduce-Scatter) on MLP."""
    seq_len = len(x)
    hidden = len(x[0])
    ffn_dim = len(w_col[0])
    assert seq_len % tp_degree == 0 and ffn_dim % tp_degree == 0

    def matmul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
        m, k, n = len(a), len(a[0]), len(b[0])
        return [[sum(a[i][p] * b[p][j] for p in range(k)) for j in range(n)] for i in range(m)]

    def relu_sq(mat: List[List[float]]) -> List[List[float]]:
        return [[max(0.0, v) ** 2 for v in row] for row in mat]

    # 1) Pure TP: each rank holds full sequence X [S, H], shards W_col by columns and W_row by rows
    ffn_chunk = ffn_dim // tp_degree
    pure_tp_partials: List[List[List[float]]] = []
    pure_tp_comm_elems = 0
    for r in range(tp_degree):
        w_c_shard = [row[r * ffn_chunk : (r + 1) * ffn_chunk] for row in w_col]
        w_r_shard = w_row[r * ffn_chunk : (r + 1) * ffn_chunk]
        u_local = relu_sq(matmul(x, w_c_shard))
        y_partial = matmul(u_local, w_r_shard)  # [S, H]
        pure_tp_partials.append(y_partial)
        # Ring All-Reduce on [S, H]: 2 * (t - 1) / t * S * H elements moved per rank
        pure_tp_comm_elems += int(round(2 * (tp_degree - 1) / tp_degree * seq_len * hidden))

    y_pure_tp = [
        [sum(pure_tp_partials[r][i][j] for r in range(tp_degree)) for j in range(hidden)]
        for i in range(seq_len)
    ]

    # 2) TP + SP: each rank holds sequence shard X_r [S/t, H];
    # Forward: g = All-Gather(X_r) -> ColParallel -> ReLU^2 -> RowParallel -> g_bar = Reduce-Scatter(Y_partial)
    seq_chunk = seq_len // tp_degree
    x_seq_shards = [x[r * seq_chunk : (r + 1) * seq_chunk] for r in range(tp_degree)]
    tp_sp_comm_elems = 0
    sp_partials: List[List[List[float]]] = []
    for r in range(tp_degree):
        # All-Gather reconstructs full X [S, H]; moves (t - 1)/t * S * H elements per rank
        x_gathered = [row for shard in x_seq_shards for row in shard]
        tp_sp_comm_elems += int(round((tp_degree - 1) / tp_degree * seq_len * hidden))
        w_c_shard = [row[r * ffn_chunk : (r + 1) * ffn_chunk] for row in w_col]
        w_r_shard = w_row[r * ffn_chunk : (r + 1) * ffn_chunk]
        sp_partials.append(matmul(relu_sq(matmul(x_gathered, w_c_shard)), w_r_shard))

    # Reduce-Scatter sums partials and keeps sequence slice r on rank r; moves (t - 1)/t * S * H per rank
    y_sp_shards: List[List[List[float]]] = []
    for r in range(tp_degree):
        tp_sp_comm_elems += int(round((tp_degree - 1) / tp_degree * seq_len * hidden))
        shard_out = [
            [sum(sp_partials[src][r * seq_chunk + si][j] for src in range(tp_degree)) for j in range(hidden)]
            for si in range(seq_chunk)
        ]
        y_sp_shards.append(shard_out)

    y_tp_sp = [row for shard in y_sp_shards for row in shard]
    return y_pure_tp, y_tp_sp, pure_tp_comm_elems, tp_sp_comm_elems


# --- Verification 1: ZeRO-1/2/3, FSDP2 & ZeRO++ Memory and Communication Ledger ---
# 7.5B model across N_d = 64 GPUs (matches Rajbhandari et al. Figure 1 benchmark: 120 GB -> 1.875 GB)
z_7_5b = zero_state_and_comm_budget(num_params=7_500_000_000, dp_degree=64, layer_params=200_000_000)
gb = 1e9
assert abs(z_7_5b["DDP"]["steady_bytes"] / gb - 120.0) < 1e-6
assert abs(z_7_5b["ZeRO-1"]["steady_bytes"] / gb - 31.40625) < 1e-6
assert abs(z_7_5b["ZeRO-2"]["steady_bytes"] / gb - 16.640625) < 1e-6
assert abs(z_7_5b["ZeRO-3_FSDP2"]["steady_bytes"] / gb - 1.875) < 1e-6
# Peak state exceeds steady 16*Psi/N_d due to inflight All-Gather + unsharded gradient workspace
assert z_7_5b["ZeRO-3_FSDP2"]["peak_state_bytes"] > z_7_5b["ZeRO-3_FSDP2"]["steady_bytes"]
# Communication ratios: ZeRO-1 == ZeRO-2 == DDP (2M); ZeRO-3 == 1.5x DDP (3M); ZeRO++ == 0.25x ZeRO-3 (0.75M)
assert z_7_5b["ZeRO-1"]["comm_bytes_asymptotic"] == z_7_5b["DDP"]["comm_bytes_asymptotic"]
assert z_7_5b["ZeRO-2"]["comm_bytes_asymptotic"] == z_7_5b["DDP"]["comm_bytes_asymptotic"]
assert abs(z_7_5b["ZeRO-3_FSDP2"]["comm_bytes_asymptotic"] / z_7_5b["DDP"]["comm_bytes_asymptotic"] - 1.5) < 1e-9
assert abs(z_7_5b["ZeRO++"]["comm_bytes_asymptotic"] / z_7_5b["ZeRO-3_FSDP2"]["comm_bytes_asymptotic"] - 0.25) < 1e-9

# --- Verification 2: FSDP1 CPU Run-Ahead Memory Bloat vs FSDP2 Deterministic Storage Resize ---
sim_fsdp1 = simulate_allocator_lifetime(num_layers=32, layer_param_mb=512, cpu_ahead_steps=8, mode="fsdp1_no_limiter")
sim_fsdp2 = simulate_allocator_lifetime(num_layers=32, layer_param_mb=512, cpu_ahead_steps=8, mode="fsdp2_deterministic")
assert sim_fsdp1["peak_reserved_mb"] == 8 * 512  # 4096 MB bloated pool due to CPU +8 run-ahead!
assert sim_fsdp2["peak_reserved_mb"] == 3 * 512  # 1536 MB deterministic bound (2 AG buffers + 1 unsharded param)

# --- Verification 3: GPT-3 175B Activation Memory Reduction (Korthikanti et al. arXiv:2205.05198 Sec 5) ---
# GPT-3 config from paper: a=96, s=2048, b=1, h=12288, t=8 -> 5*a*s/h = 5*96*2048/12288 = 80.0
act_no_mp = megatron_layer_activation_bytes(2048, 1, 12288, 96, tp_degree=1, sequence_parallel=False, recompute_mode="none")
act_tp = megatron_layer_activation_bytes(2048, 1, 12288, 96, tp_degree=8, sequence_parallel=False, recompute_mode="none")
act_tp_sp = megatron_layer_activation_bytes(2048, 1, 12288, 96, tp_degree=8, sequence_parallel=True, recompute_mode="none")
act_tp_sel = megatron_layer_activation_bytes(2048, 1, 12288, 96, tp_degree=8, sequence_parallel=False, recompute_mode="selective")
act_tp_sp_sel = megatron_layer_activation_bytes(2048, 1, 12288, 96, tp_degree=8, sequence_parallel=True, recompute_mode="selective")
act_tp_sp_full = megatron_layer_activation_bytes(2048, 1, 12288, 96, tp_degree=8, sequence_parallel=True, recompute_mode="full")

# Verify exact coefficient factors per s*b*h: no_mp=114, tp=23, tp+sp=14.25, tp+sel=13, tp+sp+sel=4.25, tp+sp+full=0.25
sbh_gpt3 = 2048 * 1 * 12288
assert abs(act_no_mp / sbh_gpt3 - 114.0) < 1e-9
assert abs(act_tp / sbh_gpt3 - 23.0) < 1e-9
assert abs(act_tp_sp / sbh_gpt3 - 14.25) < 1e-9
assert abs(act_tp_sel / sbh_gpt3 - 13.0) < 1e-9
assert abs(act_tp_sp_sel / sbh_gpt3 - 4.25) < 1e-9
assert abs(act_tp_sp_full / sbh_gpt3 - 0.25) < 1e-9
# TP + SP + Selective Recomputation slashes activation memory by >5.4x vs Pure TP (23.0 -> 4.25)!
assert (act_tp / act_tp_sp_sel) > 5.4

# --- Verification 4: Numerical & Bandwidth Equivalence of Pure TP vs TP + Sequence Parallelism ---
x_demo = [[0.5, -0.3, 0.8, 0.2], [-0.4, 0.9, 0.1, -0.6], [0.7, 0.2, -0.5, 0.4], [-0.2, -0.7, 0.6, 0.3]]
w_col_demo = [
    [0.4, -0.2, 0.5, 0.1, -0.3, 0.6],
    [-0.5, 0.7, -0.1, 0.3, 0.2, -0.4],
    [0.3, 0.1, -0.6, 0.8, -0.2, 0.5],
    [0.2, -0.4, 0.3, -0.5, 0.7, 0.1],
]
w_row_demo = [
    [0.6, -0.1, 0.2, 0.4],
    [-0.3, 0.5, 0.7, -0.2],
    [0.2, -0.6, 0.4, 0.3],
    [0.5, 0.2, -0.3, -0.4],
    [-0.4, 0.3, 0.1, 0.6],
    [0.1, -0.5, -0.2, 0.7],
]
y_tp, y_sp, comm_tp, comm_sp = verify_tp_sp_numerical_equivalence(x_demo, w_col_demo, w_row_demo, tp_degree=2)
max_diff = max(abs(a - b) for row_a, row_b in zip(y_tp, y_sp) for a, b in zip(row_a, row_b))
assert max_diff < 1e-12 and comm_tp == comm_sp

print(
    f"7.5B (N_d=64) Steady State GB: DDP={z_7_5b['DDP']['steady_bytes']/gb:.2f}, "
    f"ZeRO-1={z_7_5b['ZeRO-1']['steady_bytes']/gb:.3f}, ZeRO-2={z_7_5b['ZeRO-2']['steady_bytes']/gb:.3f}, "
    f"ZeRO-3/FSDP2={z_7_5b['ZeRO-3_FSDP2']['steady_bytes']/gb:.3f} (Peak={z_7_5b['ZeRO-3_FSDP2']['peak_state_bytes']/gb:.3f})"
)
print(
    f"Step Comm Volume (vs DDP=1.00x): ZeRO-1={z_7_5b['ZeRO-1']['comm_bytes_asymptotic']/z_7_5b['DDP']['comm_bytes_asymptotic']:.2f}x, "
    f"ZeRO-2={z_7_5b['ZeRO-2']['comm_bytes_asymptotic']/z_7_5b['DDP']['comm_bytes_asymptotic']:.2f}x, "
    f"ZeRO-3/FSDP2={z_7_5b['ZeRO-3_FSDP2']['comm_bytes_asymptotic']/z_7_5b['DDP']['comm_bytes_asymptotic']:.2f}x, "
    f"ZeRO++={z_7_5b['ZeRO++']['comm_bytes_asymptotic']/z_7_5b['DDP']['comm_bytes_asymptotic']:.3f}x"
)
print(
    f"Allocator Peak Reserved (32 layers x 512MB, CPU +8 ahead): "
    f"FSDP1_NoLimiter={sim_fsdp1['peak_reserved_mb']}MB vs FSDP2_Deterministic={sim_fsdp2['peak_reserved_mb']}MB"
)
print(
    f"GPT-3 Layer Activation (MB, s=2048, h=12288, t=8): PureTP={act_tp/1e6:.1f} -> "
    f"TP+SP={act_tp_sp/1e6:.1f} -> TP+SP+Selective={act_tp_sp_sel/1e6:.1f} ({act_tp/act_tp_sp_sel:.2f}x saving)"
)
print(
    f"TP vs TP+SP Equivalence: max_diff={max_diff:.2e}, per_rank_comm_elems={comm_tp} == {comm_sp}"
)
print("All ZeRO/FSDP2 memory-comm, allocator lifetime, TP+SP equivalence, and selective recomputation checks passed.")
```

```text
7.5B (N_d=64) Steady State GB: DDP=120.00, ZeRO-1=31.406, ZeRO-2=16.641, ZeRO-3/FSDP2=1.875 (Peak=3.075)
Step Comm Volume (vs DDP=1.00x): ZeRO-1=1.00x, ZeRO-2=1.00x, ZeRO-3/FSDP2=1.50x, ZeRO++=0.375x
Allocator Peak Reserved (32 layers x 512MB, CPU +8 ahead): FSDP1_NoLimiter=4096MB vs FSDP2_Deterministic=1536MB
GPT-3 Layer Activation (MB, s=2048, h=12288, t=8): PureTP=578.8 -> TP+SP=358.6 -> TP+SP+Selective=107.0 (5.41x saving)
TP vs TP+SP Equivalence: max_diff=0.00e+00, per_rank_comm_elems=32 == 32
All ZeRO/FSDP2 memory-comm, allocator lifetime, TP+SP equivalence, and selective recomputation checks passed.
```

---

## 延伸 / 追问

**追问 1：为什么在千卡级 3D/4D 并行（`TP × PP × DP`）预训练稠密百亿/千亿模型时，通常只把 `TP` 锁死在单机 8 卡 NVLink 域内，且在开启 `PP` 时优先搭配 `ZeRO-1` 而非无脑全开 `ZeRO-3 / FSDP`？**
1. **TP 的关键路径阻塞与算术强度红线**：`TP` 每层正反向共有 4 次位于计算关键路径上的集合通信（无法像 `DP` 梯度归约那样轻易藏在反向尾部），计算与通信耗时比约为 $\frac{T_{\text{GEMM}}}{T_{\text{comm}}} \propto \frac{h}{\text{TP}} \cdot \frac{B_{\text{link}}}{\text{Peak FLOPs}}$（微批次 $b$ 与序列长度 $s$ 在分子分母同阶相消，拉长序列救不了跨机 TP！）。一旦 `TP` 跨出单机 NVSwitch 落到慢一个数量级的机间 IB 网络，或 `TP` 过大把矩阵维度 $h/\text{TP}$ 切得太碎喂不饱 Tensor Core，MFU 会立即雪崩。虽然现代异步张量并行（`Async-TP` / `TransformerEngine Userbuffers`）通过将 `All-Gather / Reduce-Scatter` 与分块 GEMM 流水融合隐藏了机内通信，但仍强依赖高带宽低延迟的 NVLink/NVSwitch 支撑。
2. **PP 微批次累加与 ZeRO-3 的通信乘数冲突**：当开启流水线并行（`PP`）并切分为 $M$ 个微批次（如 $M=32$ 或 $64$ 以压低气泡）时，`ZeRO-1` 整个 Step 仅在全部 $M$ 个微批次跑完后做一次跨 DP 归约/同步（通信量与 $M$ 无关）；若直接全开朴素 `ZeRO-3`，默认每个微批次前反向都要重新跨网 `All-Gather` 权重，通信量瞬间暴涨 $M$ 倍！若确需 `PP + FSDP2` 组合，必须关闭微批次间的重复分片（`reshard_after_forward=False` 或仅在首个微批次 `unshard`、末个微批次 `reshard` 并结合 `HSDP` 限制在机内分片）。

**追问 2：当 GPU 显存实在放不下时，把状态卸载到主机内存（`ZeRO-Offload` 优化器卸载 vs 参数卸载 vs `TorchTitan` 激活异步 CPU Offload）各自的吞吐悬崖在哪里？**
1. **优化器卸载（Optimizer Offload）与参数卸载（Parameter Offload）的天壤之别**：PCIe Gen4/Gen5 带宽（约 $32\sim 64\text{ GB/s}$，Grace-Hopper NVLink-C2C 除外）比 HBM3（$3.35\text{ TB/s}$）低近两个数量级。`ZeRO-Offload` 仅将 $12\Psi$ 优化器状态与梯度更新放在 CPU（配合 SIMD `DeepSpeedCPUAdam`），**每整个优化器 Step（含梯度累积 $G_{\text{acc}}$ 步）才走一次 PCIe 搬运**，只要调大梯度累积步数即可将 PCIe 耗时摊薄到可忽略；反之，若开启**参数级 Offload**，每层每个微批次的前反向都要走 PCIe 搬运权重，极易彻底沦为 PCIe 带宽受限（GPU 利用率跌至个位数）。
2. **激活值异步卸载（Activation Offloading）的最后一块（Last Block）陷阱**：对照 `TorchTitan` 的 `ACTIVATION_OFFLOAD.md`，利用独立 H2D/D2H CUDA Stream 与 `saved_tensors_hooks` 在前向后台将保留激活拷入 Pinned CPU DRAM、反向提前预取回 GPU，可在不付 $33\%$ 重算算力的前提下削减峰值显存。但**整个模型（或每个 PP Stage）最后执行的那一层绝对不能开激活卸载**——因为前向一结束立刻紧接该层的反向传播，时间线上没有任何中间计算可掩盖往返 PCIe 拷贝，强行卸载末层只会凭空制造一段纯 PCIe 阻塞气泡（故需通过 `block_overrides` 显式将末层保留在 GPU 上）。

**追问 3：在集成多维并行（如 `TP + CP + EP + FSDP2`）时，优化器梯度裁剪（`clip_grad_norm_`）与分布式随机数种子（RNG）有哪些极易踩坑的正确性不变量？**
1. **多维分片下的全局梯度 L2 范数去重归约**：计算全局梯度裁剪系数 $\text{total\_norm} = \sqrt{\sum_p \|g_p\|_2^2}$ 时，若某参数同时沿 `TP`（列/行切分）和 `FSDP2`（`Shard(0)`）分片，各卡持有的本地梯度互不重叠，必须先在 `FSDP` 域和 `TP` 域分别做平方和 `All-Reduce`；但对于未按 `TP` 切分的复制参数（如传统未开 SP 的 LayerNorm 权重，或 `HSDP` 的跨机复制维 `dp_replicate`），其梯度在复制组内完全相同，**绝不能在复制维重复求和**！FSDP2 借助 `DTensor` 的 `placements` 元数据（`Shard` vs `Replicate`）让 `torch.nn.utils.clip_grad_norm_` 自动推导正确的跨轴归约域，而 MoE 场景还须额外汇总 `EP` 域内各专有路由专家的梯度范数。
2. **不同并行轴的 RNG 状态隔离**：`Dropout` 掩码与权重初始化对随机数流有截然相反的契约——在纯 `TP` 重复区间内各 TP Rank 必须使用**相同**种子以保持残差分支一致；而在 `TP` 分片注意力头内部、以及开启 `SP / CP / DP` 切分不同样本或不同序列片段时，各 Rank 必须维护**互异**的偏移种子（否则不同序列切片会采样出完全雷同的 Dropout 模式，破坏正则化独立性）。

---

## 常见误区

- **误区一：“ZeRO-1、ZeRO-2、ZeRO-3 用通信换显存，因此从 DDP 切到 ZeRO-1 或 ZeRO-2 也会显著增加每步的总通信字节数。”**
  事实：**在带宽最优的 Ring 集合通信下，ZeRO-1 与 ZeRO-2 的每步总通信量与标准 DDP 完全相等（均为 $2M = 4\Psi$ 字节）！** DDP 执行一次完整的梯度 `All-Reduce`（等价于 `Reduce-Scatter` + `All-Gather` 共 $2M$）；ZeRO-1/2 只是把后半段无用的“梯度 `All-Gather`”省掉，改成了优化器各自原地更新 $1/N_d$ 参数分片后的“权重 `All-Gather`”，总字节数分毫不差却白省了 $4\times \sim 8\times$ 状态显存。只有到了连静态参数都切碎的 **ZeRO-3 / FSDP**，才因前反向都需动态聚合权重而将总通信量提升至 $3M$（即 DDP 的 $1.5\times$）。
- **误区二：“既然我的 70B 模型参数按 ZeRO-3 稳态公式 $\frac{16\Psi}{N_d}$ 算出来每张 80GB 显卡只占不到 18GB，为什么把输入序列长度从 4K 拉到 32K 后还是立刻报 CUDA OOM？再加大 DP 卡数分片就能解决吧？”**
  事实：**ZeRO-1/2/3 与 FSDP 分片的仅仅是与序列长度无关的“模型静态状态”，完全不会分片随序列长度 $s$ 增长的“中间激活显存”！** 当序列长度拉大 8 倍时，OOM 的元凶是单层激活项 $sbh(34 + 5as/h)$（或 MoE 路由专家扩展激活）的暴涨以及跨流碎片，单纯增加普通 DP 卡数对单卡单样本激活峰值毫无帮助。正确的解法是启用 **FlashAttention + 选择性激活重计算（Selective AC）**、在机内打开 **TP + 序列并行（SP）**，并在超长上下文（如 $\ge 32\text{K}\sim 128\text{K}$）下引入跨卡切分序列的 **Context Parallelism（Ring Attention / Ulysses）**。
- **误区三：“PyTorch FSDP2 只是把 FSDP1 换了个更简洁的装饰器 API，底层显存占用和基于 `FlatParameter` 的 FSDP1 没有本质区别。”**
  事实：**FSDP2 是从张量抽象到流内存管理器的彻底重构！** FSDP1 的一维拼接 `FlatParameter` 不仅令逐参数冻结、LoRA 与异构量化举步维艰，更因跨流依赖 `recordStream` 在 CPU 快速超前调度时引发严重的缓存分配器内存池膨胀与全局卡顿的 `cudaMalloc retry`；FSDP2 改用逐参数 `DTensor` 结合默认流 `untyped_storage().resize_(0)` 与 GPU 侧 `AllGatherState` 事件门控，在不引入任何 CPU 同步阻塞的前提下彻底消灭了 `recordStream`，实现了更低、无抖动的确定性显存占用及免通信分布式 Checkpoint。

---

## 参考

- 选题线索：[Question406/LLM-interview-handbook（`sys-zero-stages.md` / `sys-allreduce-reducescatter.md` / `nvidia-tensor-parallel.md`）](https://github.com/Question406/LLM-interview-handbook/blob/ff48b0ccb31c5361ff54cdc5f7b0ca13479e5952/content/handbooks/us-tech/questions/systems/sys-zero-stages.md)（固定 commit `ff48b0cc`）与 [adongwanai/AgentGuide（`docs/04-interview/23-frontier-interview-guides/ai-infra.md`）](https://github.com/adongwanai/AgentGuide/blob/50d80d9a31cabc2d9238757a445cf6ff9a41a9fc/docs/04-interview/23-frontier-interview-guides/ai-infra.md)（固定 commit `50d80d9a`），结合原论文与官方开源源码核实扩展。
- ZeRO 与 ZeRO++ 通信压缩：Rajbhandari et al., [ZeRO: Memory Optimizations Toward Training Trillion Parameter Models](https://arxiv.org/abs/1910.02054)（SC 2020，`arXiv:1910.02054`）；Ren et al., [ZeRO-Offload: Democratizing Billion-Scale Model Training](https://arxiv.org/abs/2101.06840)（USENIX ATC 2021，`arXiv:2101.06840`）；Wang et al., [ZeRO++: Extremely Efficient Collective Communication for Giant Model Training](https://arxiv.org/abs/2306.10209)（`arXiv:2306.10209`）。
- PyTorch FSDP1 与 FSDP2 / TorchTitan 官方源码：Zhao et al., [PyTorch FSDP: Experiences on Scaling Fully Sharded Data Parallel](https://arxiv.org/abs/2304.11277)（VLDB 2023，`arXiv:2304.11277`）；PyTorch v2.6 FSDP2 实现 [pytorch/pytorch (`_fsdp_param_group.py` & `_fsdp_param.py`)](https://github.com/pytorch/pytorch/blob/1eba9b3aa3c43f86f4a2c807ac8e12c4a7767340/torch/distributed/fsdp/_fully_shard/_fsdp_param_group.py)（固定 tag/commit `1eba9b3a`）；Meta 官方预训练框架 [pytorch/torchtitan (`FSDP.md` / `PARALLELISM_CONTEXT.md` / `ACTIVATION_REMAT.md`)](https://github.com/pytorch/torchtitan/blob/0421ac3f16f8f7efa9923dfaf76d5bbae84fd639/torchtitan/distributed/FSDP.md)（固定 commit `0421ac3f`）。
- Megatron 张量并行、序列并行与选择性激活重计算：Shoeybi et al., [Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism](https://arxiv.org/abs/1909.08053)（`arXiv:1909.08053`）；Korthikanti et al., [Reducing Activation Recomputation in Large Transformer Models](https://arxiv.org/abs/2205.05198)（MLSys 2023，`arXiv:2205.05198`）（核查日期：2026-12-07）。
