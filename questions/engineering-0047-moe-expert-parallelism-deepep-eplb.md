---
id: engineering-0047
title: 大规模 MoE 专家并行基础设施（Expert Parallelism、DeepEP 与 EPLB）是如何协同解决跨机 All-to-All 通信瓶颈、计算通信重叠与动态热点专家倾斜的？
category: engineering
tags: [moe, expert-parallelism, deepep, eplb, all-to-all, two-batch-overlap]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型推理与系统面试题库（MarsChange/Learning-For-LLM-Intern 与 zhaochenyang20/Awesome-ML-SYS-Tutorial MoE/EP 专题）扩展改编；DeepSeek-V3 技术报告（arXiv:2412.19437）、UltraEP（arXiv:2606.04101）及 deepseek-ai/DeepEP、deepseek-ai/EPLB、MoonshotAI/MoonEP 官方源码核实（见参考）
status: published
updated: 2026-12-05
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-05
    updated: 2026-12-05
---

## 问题

在百亿至万亿参数的细粒度混合专家模型（如 **DeepSeek-V3/R1**、**Qwen3-MoE**、**Kimi-K2**）训练与在线推理中，虽然每个词元仅稀疏激活极少数专家，但在分布式集群上却把算力瓶颈转化为了严苛的**跨机稀疏通信与木桶负载偏斜问题**。围绕从 **并行拓扑选择（EP vs TP & DP Attention）$\to$ 跨机异构 All-to-All 内核（DeepEP）$\to$ 冗余专家负载均衡（EPLB）与双微批通信隐藏（TBO）** 的端到端系统设计，请深入回答以下三个递进问题：

1. **细粒度 MoE 为什么必须用专家并行（EP）替代大尺度张量并行（TP），且常配对数据并行注意力（DP Attention）？** 请定量推导在 $N$ 卡集群、Top-$K$ 激活下纯 TP（Ring All-Reduce）与纯 EP（Dispatch + Combine 双次 All-to-All）的单卡通信字节数与单专家矩阵乘法（Grouped GEMM）形状变化，说明为什么细粒度专家（如 $d_{ff}=2048$）做跨机 TP 会遭遇通信量锁定与 Tensor Core 算力崩塌双重困境，并解释训练期反向传播中 Dispatch 与 Combine 的算子对偶关系及 EP$\times$FSDP 梯度归约边界。
2. **DeepEP 是如何针对训练/预填充（高吞吐 Normal 模式）与解码（低延迟 Pure-RDMA / IBGDA 模式）分别定制异构通信内核的？** 针对机间 InfiniBand（约 $50\text{ GB/s}$）与机内 NVLink（约 $160\text{ GB/s}$）达 $3.2:1$ 的非对称带宽，DeepEP 如何协同节点受限路由（Node-Limited Routing, $M=4$）实现“同轨 IB 去重投递 + NVLink 机内扇出流水线”及 Warp Specialization SM 精确控权？在解码期小 Batch 下，为什么 Normal 模式的动态接收计数同步会破坏 `CUDA Graph`，而低延迟模式如何通过预分配对称缓冲、GPU 直驱网卡（IBGDA / NCCL Gin）与零 SM 接收钩子（Recv Hook）配合**双微批重叠（TBO）**隐藏通信延迟？
3. **在线流量偏斜下，EPLB（专家并行负载均衡器）与新一代实时均衡器（MoonEP / UltraEP）是如何消除最慢卡木桶效应的？** 请完整剖析 `deepseek-ai/EPLB` 的三步启发式算法——如何用受基数约束的最长处理时间装箱（Cardinality-Constrained LPT）将专家组映射到节点、用贪心最大商法（$\arg\max_e w_e / c_e$）分配冗余专家副本、再将物理副本均衡装箱到单卡？为什么预填充（如 EP32）优先选**分层策略（Hierarchical）**，而大 EP 解码（如 EP320 一卡一专家）改用**全局策略（Global）**？

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-05

**大规模细粒度 MoE 系统的核心工程哲学，是“保住完整专家矩阵算力密度、顺应机间/机内非对称网络拓扑削减跨机字节、并用物理副本与双批流水抹平热点木桶效应”：（1）并行范式上，对总词元 $T$、隐藏维 $H$、激活专家数 $K$ 与 $N$ 卡集群，纯 TP 每层需执行与稀疏度无关的 Ring All-Reduce（单卡通信量约 $2TH$ 元素）并将单专家中间维切碎至 $d_{ff}/N$（如 $2048/64=32$，彻底击穿 Tensor Core タイル效率），而“DP Attention + EP MoE”令每卡仅对本地 $T/N$ 词元做 Dispatch/Combine All-to-All（单卡通信量约 $\frac{N-1}{N}\frac{2K}{N}TH$，当 $K \ll N$ 且配合 FP8 Dispatch 时通信量锐减逾 $10\times$）并保持完整 $d_{ff}$ 矩阵形状，反向传播中更严格满足 $\nabla\text{Dispatch}=\text{Combine}$ 与 $\nabla\text{Combine}=\text{Dispatch}$ 对偶复用；（2）通信内核上，DeepEP 区分吞吐受限与延迟受限两套数据面——训练与预填充采用非对称域转发（借 $M=4$ 节点受限路由先向目标节点同本地序号 GPU 发送唯一一份 FP8 词元，再经 $3.2\times$ 带宽的 NVLink 机内扇出，仅占约 $20$ 个 Warp-Specialized SM 即跑满双域带宽），解码期则采用容量对齐的 `do_cpu_sync=False` 静态形状与 IBGDA / NCCL Gin GPU 直驱 RDMA，根除 CPU 等待计数栅栏以兼容 `CUDA Graph`，并用零 SM 占用的后台 RDMA 钩子驱动双微批重叠（TBO，微批 A 跑 MLA 注意力时并发掩盖微批 B 的 `Dispatch+MoE+Combine`）；（3）负载治理上，`EPLB` 基于滑动窗口负载统计周期性重排物理映射表 `phy2log / log2phy`，预填充小 EP 采用“节点装箱专家组 $\to$ 机内贪心复制重负载专家（每次选 $w_e/c_e$ 最大者）$\to$ 卡级等槽位 LPT 装箱”的分层策略守住跨机流量上限，解码大 EP（如 EP320）采用全局跨机复制实现“一卡一物理专家”，而在训练与非平稳流量下更演进出 `DeepEP V2.5+` / `MoonEP` 机内 NVLink 在线权重预取与 FP32 梯度归约的实时零拷贝均衡。**

在展开底层通信协议与装箱算法前，建议结合题库内已有相关题目对照阅读：关于 MoE 模型显存预算为什么取决于总参数量而非激活参数量，请参阅 [llm-0016](llm-0016-quantization-local-memory-budget.md)；关于与 EP 深度协同的多头潜在注意力（MLA）、FP8 微缩放块量化以及 DualPipe 双向训练流水线重叠，请参阅 [llm-0034](llm-0034-mla-multi-head-latent-attention-rope-absorption.md)、[llm-0048](llm-0048-fp8-nvfp4-mxfp4-microscaling-training-inference.md) 与 [llm-0049](llm-0049-pipeline-parallelism-1f1b-zero-bubble-dualpipe.md)；关于 RL 后训练中训推重分片及 MoE Top-$K$ 路由跳变导致的离线分布偏移校正，请参阅 [engineering-0046](engineering-0046-rl-post-training-infra-hybridflow-mismatch-async.md)。

---

### 1. 并行拓扑权衡：为什么细粒度 MoE 必须用“DP Attention + EP”取代大尺度 TP？

#### 1.1 通信字节数与 Grouped GEMM 算术强度的定量对决

设单步全局批次词元总数为 $T = B \times L$，隐藏维度为 $H$，专家总数 $E$，每词元稀疏路由激活 Top-$K$ 个专家（以 DeepSeek-V3 为例：$H=7168$，$E=256$ 个路由专家 + $1$ 个共享专家，$K=8$，单专家 SwiGLU 中间维仅 $d_{ff}=2048$），并行域包含 $N$ 张 GPU（假设 $K < N \le E$）：

| 评估维度 | 纯张量并行（Pure TP across $N$ GPUs） | 专家并行 + 数据并行注意力（DP Attention + EP$N$） | 细粒度 MoE（如 $N=64, K=8, d_{ff}=2048$）下的工程影响 |
| :--- | :--- | :--- | :--- |
| **权重切分轴** | 切分每个专家内部矩阵列/行：$[H, d_{ff}/N]$ 与 $[d_{ff}/N, H]$ | 切分第 $0$ 维专家集合：每卡驻留完整专家 $[E/N, H, d_{ff}]$ | TP 将 $d_{ff}$ 切碎至 $2048/64 = \mathbf{32}$，无法填满 Hopper WGMMA $N\ge 64/128$ 硬件流水线；EP 保留完整 $d_{ff}=\mathbf{2048}$ |
| **注意力层协同** | Attention 同样跨 $N$ 卡做 TP，KV 头不足时需被迫复制 KV Cache | **DP Attention**（或机内小 TP4 + 跨机 DP）：各 DP 副本独立处理 $T/N$ 词元，消除跨机 Attention All-Reduce | MLA 仅含 $1$ 个共享压缩潜向量 $\mathbf{c}_t^{KV}$，若强开大 TP 会导致 KV Cache 在多卡重复存储，DP Attention 实现零冗余 |
| **MoE 层单卡通信量** | $W_{\text{down}}$ 后 Ring All-Reduce：$\frac{2(N-1)}{N} T H b_{\text{bf16}} \approx \mathbf{2TH b_{\text{bf16}}}$（与 $K$ 无关！） | 本地 $T/N$ 词元做 Dispatch + Combine：$\frac{N-1}{N} \frac{T}{N} K H (b_{\text{disp}} + b_{\text{comb}}) \approx \mathbf{\frac{K}{N} TH (b_{\text{disp}} + b_{\text{comb}})}$ | 当 $N=64, K=8$ 且采用 **FP8 Dispatch**（$b_{\text{disp}}\approx 1.03\text{ B}$）+ BF16 Combine（$2\text{ B}$）时，EP 单卡通信量仅为纯 TP 的 **$1 / 10.56$** |
| **单卡并发解码访存** | 每步必须从 HBM 读取**被全批次激活的专家并集**对应的全部分片 | 大 EP 解码（如 EP320）每卡仅驻留 $1$ 个物理专家，HBM 权重读取固定为单专家体积 | 并发批量增大至 $64$ 时激活专家并集逼近 $E$，小并行度下全量读权重令延迟暴增；大 EP 彻底锁死单卡 HBM 带宽开销 |

需要注意的是：**EP 虽然大幅降低了总传输字节数，却把规整的机内 NVLink 环状归约变成了跨机 RDMA 上的不规则稀疏 $N \times N$ 全交换（All-to-All）**——不仅机间网卡带宽（H800 配 CX7 400Gb/s 约 $50\text{ GB/s}$）比机内 NVLink（约 $160\sim 450\text{ GB/s}$）低一个数量级，且一旦某个热门专家所在 GPU 涌入超额词元，全集群都必须同步等待该“最慢卡（Straggler）”。这正是 DeepEP 与 EPLB 诞生的根本动因。

#### 1.2 训练期反向传播的 Dispatch/Combine 算子对偶与 EP$\times$FSDP 梯度边界

在分布式训练框架（如 Megatron-Core、TorchTitan、VeOmni）中集成 EP 时，有两个极易在面试中踩坑的数学与系统不变量：
1. **前反向通信原语严格对偶（无需额外编写反向通信核）**：前向 **Dispatch** 本质上是从序列位置空间到专家槽位空间的稀疏拷贝路由矩阵 $\mathbf{P} \in \{0, 1\}^{M_{\text{recv}} \times T_{\text{local}}}$（$\mathbf{X}_{\text{recv}} = \mathbf{P}\mathbf{X}$），其雅可比转置 $\mathbf{P}^\top$ 恰好是将同一词元发往 $K$ 个专家的梯度回传并累加——因此**前向 Dispatch 的反向传播就是一个 Combine**（同时顺带算出路由门控权重 `topk_weights` 的内积梯度），而**前向 Combine 的反向传播就是一个复用前向路由句柄 `EPHandle` 的 Dispatch**！训练期缓存前向 `handle` 即可跳过反向阶段的接收计数重同步。
2. **EP 域与 FSDP 域的正交梯度归约**：当单机 EP 之外再套一层专家数据并行（EDP / FSDP2，常见做法是 EP 切第 $0$ 维专家数、FSDP2 切第 $1$ 维隐藏维）时，反向传播中专家权重的 `Reduce-Scatter` **仅在持有同一专家副本的 EDP 组内执行**，不同专家所在的 EP Rank 之间**绝对不做专家权重梯度聚合**（但计算全局梯度范数裁剪 `clip_grad_norm_` 时，必须先把 EP 域内各专有专家的参数平方和做一次跨 EP `All-Reduce`，否则会因漏计异卡专家梯度而导致学习率等效放大）。

---

### 2. DeepEP 异构通信架构：非对称域转发、低延迟直驱与双微批重叠（TBO）

#### 2.1 高吞吐 Normal 内核：协同节点受限路由的“IB 同轨去重 + NVLink 机内扇出”

在预训练与长上下文 Prefill 阶段，单卡词元数高达 $4096$，瓶颈在于跨机 InfiniBand 带宽与通信内核抢占计算 SM。DeepSeek-V3 与 `DeepEP` 通过**路由算法与网卡拓扑联合设计（Co-design）**实现了极致带宽压榨：
- **节点受限路由（Node-Limited Routing, $M=4$）与同轨去重投递**：256 个专家均分为 $G=8$ 个专家组部署在 8 台节点上；门控先按组内最高分之和选出至多 $M=4$ 个目标节点，再在选中节点内挑出 $K=8$ 个专家（平均每目标节点命中 $8 / 4 = 2$ 个专家）。若按朴素点对点发送，同一词元要跨 IB 重复发送 $8$ 次；而在 DeepEP 中，源卡 `rank = (node_s, local_gpu_g)` **对每个命中的远端节点仅通过 IB 向同本地序号的对等卡 `(node_d, local_gpu_g)` 发送唯一 1 份 FP8 量化词元**（消除多网卡轨道争抢并直接将跨机 IB 流量砍半），词元抵达目标节点后立即在内核内流水线式地通过 $3.2\times$ 高带宽的 NVLink（$160\text{ GB/s}$ vs IB $50\text{ GB/s}$）扇出转发给机内真正持有目标专家的 GPU！因为 $160 / 50 = 3.2$，理论上平均每节点激活多达 $3.2$ 个专家（总计 $4 \times 3.2 \approx 13$ 个专家）都不会额外增加机内 NVLink 阻塞时间。
- **Warp Specialization 精确控权与缓存隔离**：仅划拨 **20 个 SM**（H800 共 132 个 SM，留出 $85\%$ Tensor Core 算力给并发计算流）拆为 10 条双向通道，在单个内核内将不同 Warp 特化为 **IB 发送、IB$\to$NVLink 桥接转发、NVLink 接收解包（Combine 反之并融合 BF16/FP32 归约）** 三类角色并按实时队列深度动态调配 Warp 比例；同时采用绕过 L1 分配的非相干只读指令（如 Hopper 上的 `ld.global.nc.L1::no_allocate.L2::256B`），避免大吞吐通信冲刷并发 GEMM 内核依赖的 L2 Cache。

#### 2.2 低延迟解码内核：为什么必须解耦 CPU 计数同步以兼容 `CUDA Graph`？

进入自回归 Decoding 阶段后，每卡局部 Batch 骤降至 $1 \sim 128$ 个词元，瓶颈从带宽彻底转向**微秒级网络往返延迟（RTT）与内核启动开销**：
1. **为什么 Normal 模式会破坏 `CUDA Graph`？** 在动态路由下，每张 GPU 事先不知道本轮会有多少个远端词元路由到自己的专家上。Normal 模式（`do_cpu_sync=True`）由 GPU 交换完路由计数后通知 CPU，CPU 读取精确总词元数再去动态 `malloc/empty` 紧凑输出张量——这种隐式的 **GPU$\to$CPU Host 同步等待**直接违反了 `CUDA Graph` 静态图录制禁止主机侧动态分支与同步的铁律（在 SGLang 中强开 `--deepep-mode normal` 会被迫关闭解码期 CUDA Graph）。
2. **Pure-RDMA 直驱（IBGDA / NCCL Gin）与静态上界槽位**：解码低延迟模式（及 `DeepEP V2` 的 `do_cpu_sync=False` 统一 `EPBuffer`）在初始化时按最坏上界 `num_max_tokens_per_rank` 预分配对称固定缓冲区，通信完成计数完全保留在 GPU 显存前缀和数组（`psum_num_recv_tokens_per_expert`）中供 Grouped GEMM 掩码读取，零 CPU 介入从而完美捕获进 `CUDA Graph`。底层传输绕开 CPU 代理线程，利用 **IBGDA（InfiniBand GPUDirect Async）** 或 `DeepEP V2` 的轻量级设备侧 **NCCL Gin 后端**，由 GPU 线程直接写网卡门铃（Doorbell）并按本地专家数一对一绑定独立队列对（QP），在 H800 EP128 下将单次 FP8 Dispatch 与 BF16 Combine 延迟压至约 $192\,\mu\text{s}$ 与 $369\,\mu\text{s}$。
3. **零 SM 接收钩子（Recv Hook）与双微批重叠（Two-Batch Overlap, TBO）**：由于 RDMA 网卡（NIC DMA 引擎）在后台搬运数据时无需 GPU SM 参与，低延迟接口支持返回异步接收钩子 `hook`——发起请求后立即归还全部 SM 给当前计算流，待真正消费张量前再调用 `hook()`（或 V2 的延迟尾声 `defer_epilogue=True` + `event.current_stream_wait()`）。推理引擎（如 SGLang `--enable-two-batch-overlap`）借此将一个批次对半切分为均衡的两个微批次 `MB0 / MB1` 交错流水：
   - **Prefill TBO**：令 `MB0` 的 `[Attention / MoE 计算]` 与 `MB1` 的 `[Dispatch / Combine 通信]` 跨阶段错位掩盖（与训练期 DualPipe 异曲同工）；
   - **Decode TBO**：因解码期KV Cache 读取令 Attention 耗时占比大增，直接让 **`MB1` 独占全部 SM 跑 MLA 注意力**，同时 **`MB0` 在后台零 SM 跑 RDMA Dispatch/Combine 并仅用极少量 SM 跑单专家 GEMM**；当批量适中（如单卡 $16\sim 32$ 词元）不便拆双批时，则退化为**单批重叠（SBO）**，将无需跨卡通信的**共享专家（Shared Expert）计算或部分 Down-GEMM 与 Combine 发送**并行隐藏。

---

### 3. 专家并行负载均衡（EPLB）与实时动态冗余：打破最慢卡木桶效应

即使预训练采用了无辅助损失偏置实现全局语料均衡，在线服务遇到垂类突发流量（如全量 Python 代码或数学推理请求）时，特定领域专家仍会瞬间涌入数倍词元，令整组 EP 卡被迫干等最忙单卡。**EPLB（Expert Parallelism Load Balancer）** 在不改变模型数学输出的前提下，将**逻辑专家（Logical Expert $0..E_{\text{log}}-1$）**解耦为多份**物理专家槽位（Physical Expert $0..E_{\text{phy}}-1$，$E_{\text{phy}} > E_{\text{log}}$ 且整除 `num_gpus`）**：

```text
[Online Traffic] ──► Router 产出逻辑专家 ID e_log ──► 查表 log2phy[layer, e_log] 均匀轮询/随机挑 1 个物理副本 e_phy
                                                               │
      ┌────────────────────────────────────────────────────────┴───────────────────────────────────────────────┐
      ▼ 周期慢速重排 (EPLB, ~每 10 分钟 / 1000 步滑动平均)            ▼ 步级实时零重排 (MoonEP / UltraEP / DeepEP V2.5+)
  Step 1: 专家组按基数约束 LPT 装箱至节点 (保 M=4 机间局部性)     Router 后在线规划当前步精确过载专家 -> 机内 NVLink 预取权重
  Step 2: 贪心最大商 argmax(w_e / c_e) 迭代分配冗余副本数 c_e     (`lb_prefetch_weights`) 临时借调空闲卡算力 -> 静态 S*K 槽位零拷贝
  Step 3: 按均摊负载 w_e / c_e 再次等槽位 LPT 装箱至单张 GPU      反向传播经 NVLink 归约 FP32 副本梯度 (`lb_reduce_grads`) 回原主卡
```

#### 3.1 `deepseek-ai/EPLB` 核心三步算法剖析

对照官方 `eplb.py` 源码，设某层逻辑专家历史负载向量为 $\mathbf{w} \in \mathbb{R}_+^{E_{\text{log}}}$，目标物理专家总数为 $E_{\text{phy}}$（每卡固定承载完全相等的 $E_{\text{phy}} / N_{\text{gpu}}$ 个物理槽位以对齐显存与算子形状）：
1. **受基数约束的 LPT 均衡装箱原语（`balanced_packing`）**：经典多机调度 Longest Processing Time First 的严格等数量变体——将 $n$ 个带权对象装入 $m$ 个桶且**强制每桶恰好装满 $n / m$ 个对象**。算法先将对象按负载降序排列，依次遍历每个对象，在**尚未装满（当前计数 $< n/m$）的候选桶中挑选当前累积总重最小者**放入。
2. **贪心最大商冗余复制原语（`replicate_experts`）**：初始化每个逻辑专家副本计数 $c_e = 1$；在总共 $R = E_{\text{phy}} - E_{\text{log}}$ 轮冗余预算分配中，每轮贪心选取**当前单副本均摊负载最高**的逻辑专家增加 1 个物理副本：
   $$e^* = \arg\max_{0 \le e < E_{\text{log}}} \frac{w_e}{c_e}, \qquad c_{e^*} \leftarrow c_{e^*} + 1$$
   这与议席分配中的 **D'Hondt（最大均数）算法**同构，在离散整数副本约束下严格最小化所有物理副本的最大单槽负载 $\max_e (w_e / c_e)$。
3. **分层策略（Hierarchical）vs 全局策略（Global）的场景切换**：
   - **Prefill 阶段（小并行度如 4 机 EP32，`num_groups % num_nodes == 0`）启用 Hierarchical 策略**：先调用 `balanced_packing` 将 $G=8$ 个专家组按组总负载均摊到 $4$ 个节点（每节点 2 组），**确保同一组专家绝不跨机拆散，从而 100% 保住节点受限路由降低跨机 IB 流量的红利**；随后在每个节点内部独立调用 `replicate_experts`（例如每卡原 8 个专家外加 1 个冗余槽，32 卡共 +32 个冗余专家），最后在节点内 8 张 GPU 间调用 `balanced_packing` 按均摊负载 $w_e / c_e$ 配平每张卡的 9 个物理槽位。
   - **Decode 阶段（大并行度如 40 机 EP320，`num_groups % num_nodes != 0`）自动回退 Global 策略**：解码期采用“一卡一物理专家”极致削减 HBM 带宽（256 路由专家占 256 卡，另设 64 张卡专职承载高频路由专家的冗余副本与始终激活的共享专家副本），此时全走点对点 IBGDA 直传而不再受节点组约束，直接令 `eff_groups=1, eff_nodes=1` 在全集群范围执行全局贪心复制与单槽分配，获得比局部节点约束更低的全局负载极差。

#### 3.2 从周期性静态重排到步级实时均衡（DeepEP V2.5+ / MoonEP / UltraEP）

周期性 EPLB（如每 10 分钟或 1000 步重排一次权重）在面对**非平稳瞬态突发流量（Non-stationary Bursts）**或 RL 训练分布快速漂移时存在滞后性，重排瞬间搬移专家权重还会产生微秒至毫秒级停顿。最新一代基础设施（`MoonEP`、`UltraEP` `arXiv:2606.04101` 及 `DeepEP V2.5/V2.6` 内置的 `lb_*` 原语）进一步演进为**步级实时动态冗余**：在每层门控产出 `topk_idx` 后，立即用微秒级 GPU 规划核（`lb_get_redundancy_mapping`）根据当前步真实精确负载算出过载专家，在**机内高速 NVLink 域**内异步将过载专家的权重与量化缩放因子预取推送至空闲对等卡的冗余槽（`lb_prefetch_weights`），令每张卡严格固定计算 $S \times K$ 个词元（消除动态形状显存碎片与 OOM），训练反向传播时再通过 `lb_reduce_grads` 将冗余槽算出的 `FP32` 梯度经 NVLink 累加回原主卡专家。

---

### 4. 可运行 Python 3 标准库仿真：EP/TP 通信账本、同轨 IB 去重与官方 EPLB 算法精确复现

以下代码仅使用 Python 3 标准库（`typing`），完整实现了纯 TP 与纯 EP 的通信量及细粒度矩阵切分对比、DeepEP 节点受限同轨去重流量计算、与 `deepseek-ai/EPLB` 官方仓库 `README` 逐元素完全一致的分层/全局负载均衡器，以及解码双微批重叠（TBO）流水收益核验：

```python
from typing import Dict, List, Tuple


def comm_volume_and_gemm_shape(
    tokens_total: int,
    hidden_dim: int,
    moe_inter_dim: int,
    world_size: int,
    top_k: int,
    fp8_dispatch: bool = True,
) -> Dict[str, float]:
    """Compare per-GPU comm bytes and per-expert GEMM width between Pure TP and Pure EP."""
    bf16_b = 2.0
    disp_b = (1.0 + 4.0 / 128.0) if fp8_dispatch else bf16_b  # FP8 payload + 1xFP32 scale per 128 elems

    # Pure TP across world_size: Ring All-Reduce after W_down transfers 2 * (N-1)/N * (T * H * 2B)
    tp_comm_mib = (2.0 * (world_size - 1) / world_size) * (tokens_total * hidden_dim * bf16_b) / (1024 ** 2)
    tp_inter_slice = moe_inter_dim / world_size

    # Pure EP (coupled with DP=N on tokens so each GPU starts with T_local = T / N tokens):
    t_local = tokens_total / world_size
    ep_disp_mib = ((world_size - 1) / world_size) * (t_local * top_k * hidden_dim * disp_b) / (1024 ** 2)
    ep_comb_mib = ((world_size - 1) / world_size) * (t_local * top_k * hidden_dim * bf16_b) / (1024 ** 2)
    ep_comm_mib = ep_disp_mib + ep_comb_mib

    return {
        "tp_comm_mib": tp_comm_mib,
        "ep_comm_mib": ep_comm_mib,
        "comm_ratio_tp_over_ep": tp_comm_mib / ep_comm_mib,
        "tp_inter_slice": tp_inter_slice,
        "ep_inter_full": float(moe_inter_dim),
    }


def rail_dedup_ib_traffic_mib(
    t_local: int,
    hidden_dim: int,
    top_k: int,
    num_nodes: int,
    max_routed_nodes_m: int,
    disp_bytes_per_elem: float = 1.0 + 4.0 / 128.0,
) -> Tuple[float, float]:
    """Compare naive duplicate cross-node IB sends vs DeepEP rail-aligned IB->NVLink deduplicated forwarding."""
    # When top_k=8 experts span M=4 nodes (avg 2 experts/node), naive P2P sends all remote expert copies over IB;
    # DeepEP sends at most 1 copy per target node over IB (rail-aligned GPU index) and fans out via 3.2x faster NVLink.
    remote_node_prob = (num_nodes - 1) / num_nodes
    naive_ib_mib = t_local * (top_k * remote_node_prob) * hidden_dim * disp_bytes_per_elem / (1024 ** 2)
    rail_ib_mib = t_local * (max_routed_nodes_m * remote_node_prob) * hidden_dim * disp_bytes_per_elem / (1024 ** 2)
    return naive_ib_mib, rail_ib_mib


def balanced_packing(weights: List[float], num_packs: int) -> Tuple[List[int], List[int]]:
    """Exact stdlib port of deepseek-ai/EPLB balanced_packing (cardinality-constrained LPT)."""
    n = len(weights)
    assert n % num_packs == 0
    items_per_pack = n // num_packs
    if items_per_pack == 1:
        return list(range(n)), [0] * n

    order = sorted(range(n), key=lambda idx: weights[idx], reverse=True)
    pack_index = [-1] * n
    rank_in_pack = [-1] * n
    pack_weights = [0.0] * num_packs
    pack_items = [0] * num_packs

    for item in order:
        pack = min(
            (p for p in range(num_packs) if pack_items[p] < items_per_pack),
            key=lambda p: pack_weights[p],
        )
        pack_index[item] = pack
        rank_in_pack[item] = pack_items[pack]
        pack_weights[pack] += weights[item]
        pack_items[pack] += 1
    return pack_index, rank_in_pack


def replicate_experts(weights: List[float], num_phy: int) -> Tuple[List[int], List[int], List[int]]:
    """Exact stdlib port of deepseek-ai/EPLB replicate_experts (D'Hondt greedy max(w_e / c_e))."""
    num_log = len(weights)
    assert num_phy >= num_log
    phy2log = list(range(num_phy))
    rank = [0] * num_phy
    logcnt = [1] * num_log
    for i in range(num_log, num_phy):
        best = max(range(num_log), key=lambda idx: weights[idx] / logcnt[idx])
        phy2log[i] = best
        rank[i] = logcnt[best]
        logcnt[best] += 1
    return phy2log, rank, logcnt


def _invert_perm(perm: List[int]) -> List[int]:
    inv = [0] * len(perm)
    for idx, val in enumerate(perm):
        inv[val] = idx
    return inv


def rebalance_experts_eplb(
    weights_by_layer: List[List[float]],
    num_replicas: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
) -> Tuple[List[List[int]], List[List[List[int]]], List[List[int]]]:
    """Exact stdlib port of deepseek-ai/EPLB rebalance_experts (hierarchical vs global fallback)."""
    use_hier = (num_groups % num_nodes == 0)
    eff_groups = num_groups if use_hier else 1
    eff_nodes = num_nodes if use_hier else 1

    phy2log_all: List[List[int]] = []
    phyrank_all: List[List[int]] = []
    logcnt_all: List[List[int]] = []

    for w in weights_by_layer:
        num_log = len(w)
        assert num_log % eff_groups == 0 and num_replicas % num_gpus == 0 and num_gpus % eff_nodes == 0
        group_size = num_log // eff_groups
        groups_per_node = eff_groups // eff_nodes
        phy_per_gpu = num_replicas // num_gpus
        gpus_per_node = num_gpus // eff_nodes
        log_per_node = num_log // eff_nodes
        phy_per_node = num_replicas // eff_nodes

        # Step 1: Pack expert groups evenly onto server nodes to preserve node-limited routing locality
        group_loads = [sum(w[g * group_size : (g + 1) * group_size]) for g in range(eff_groups)]
        g_pack, g_rank = balanced_packing(group_loads, eff_nodes)
        log2mlog = [0] * num_log
        for g in range(eff_groups):
            base = (g_pack[g] * groups_per_node + g_rank[g]) * group_size
            for off in range(group_size):
                log2mlog[g * group_size + off] = base + off
        mlog2log = _invert_perm(log2mlog)

        # Steps 2 & 3: Replicate hot experts within each node, then pack physical replicas onto GPUs
        pphy2log = [0] * num_replicas
        pphyrank = [0] * num_replicas
        mlogcnt_flat = [0] * num_log

        for node in range(eff_nodes):
            node_weights = [w[mlog2log[node * log_per_node + j]] for j in range(log_per_node)]
            phy2mlog, phyrank, mlogcnt = replicate_experts(node_weights, phy_per_node)
            for j in range(log_per_node):
                mlogcnt_flat[node * log_per_node + j] = mlogcnt[j]

            tokens_per_phy = [node_weights[phy2mlog[p]] / mlogcnt[phy2mlog[p]] for p in range(phy_per_node)]
            p_pack, p_rank = balanced_packing(tokens_per_phy, gpus_per_node)
            phy2pphy = [p_pack[p] * phy_per_gpu + p_rank[p] for p in range(phy_per_node)]
            pphy2phy = _invert_perm(phy2pphy)

            for slot in range(phy_per_node):
                raw_phy = pphy2phy[slot]
                global_mlog = node * log_per_node + phy2mlog[raw_phy]
                pphy2log[node * phy_per_node + slot] = mlog2log[global_mlog]
                pphyrank[node * phy_per_node + slot] = phyrank[raw_phy]

        logcnt = [mlogcnt_flat[log2mlog[idx]] for idx in range(num_log)]
        phy2log_all.append(pphy2log)
        phyrank_all.append(pphyrank)
        logcnt_all.append(logcnt)

    max_cnt = max(max(c) for c in logcnt_all)
    log2phy_all: List[List[List[int]]] = []
    for l_idx, w in enumerate(weights_by_layer):
        table = [[-1] * max_cnt for _ in range(len(w))]
        for phy_id, (log_id, r_id) in enumerate(zip(phy2log_all[l_idx], phyrank_all[l_idx])):
            table[log_id][r_id] = phy_id
        log2phy_all.append(table)

    return phy2log_all, log2phy_all, logcnt_all


def gpu_imbalance_ratio(weights: List[float], phy2log: List[int], logcnt: List[int], num_gpus: int) -> Tuple[float, float]:
    """Compute max_gpu_load / mean_gpu_load before (naive contiguous placement) and after EPLB."""
    naive_per_gpu = len(weights) // num_gpus
    naive_loads = [sum(weights[g * naive_per_gpu : (g + 1) * naive_per_gpu]) for g in range(num_gpus)]
    naive_ratio = max(naive_loads) / (sum(naive_loads) / num_gpus)

    phy_per_gpu = len(phy2log) // num_gpus
    eplb_loads = [
        sum(weights[log_id] / logcnt[log_id] for log_id in phy2log[g * phy_per_gpu : (g + 1) * phy_per_gpu])
        for g in range(num_gpus)
    ]
    eplb_ratio = max(eplb_loads) / (sum(eplb_loads) / num_gpus)
    return naive_ratio, eplb_ratio


# --- Verification 1: DeepSeek-V3 Scale Comm & Fine-Grained GEMM Shape (N=64 GPUs, H=7168, d_ff=2048, K=8) ---
stats_64 = comm_volume_and_gemm_shape(
    tokens_total=4096 * 64, hidden_dim=7168, moe_inter_dim=2048, world_size=64, top_k=8, fp8_dispatch=True
)
assert stats_64["tp_inter_slice"] == 32.0 and stats_64["ep_inter_full"] == 2048.0
assert stats_64["comm_ratio_tp_over_ep"] > 10.0

naive_ib, rail_ib = rail_dedup_ib_traffic_mib(
    t_local=4096, hidden_dim=7168, top_k=8, num_nodes=8, max_routed_nodes_m=4
)
assert abs(naive_ib / rail_ib - 2.0) < 1e-9

# --- Verification 2: Exact Match Against Official deepseek-ai/EPLB Ground Truth & Skewed Load Balancing ---
official_weights = [
    [90, 132, 40, 61, 104, 165, 39, 4, 73, 56, 183, 86],
    [20, 107, 104, 64, 19, 197, 187, 157, 172, 86, 16, 27],
]
expected_phy2log = [
    [5, 6, 5, 7, 8, 4, 3, 4, 10, 9, 10, 2, 0, 1, 11, 1],
    [7, 10, 6, 8, 6, 11, 8, 9, 2, 4, 5, 1, 5, 0, 3, 1],
]
phy2log, log2phy, logcnt = rebalance_experts_eplb(
    official_weights, num_replicas=16, num_groups=4, num_nodes=2, num_gpus=8
)
assert phy2log == expected_phy2log

skewed_layer = [[420, 35, 30, 28, 310, 40, 25, 22, 260, 45, 38, 32, 190, 29, 26, 20]]
phy_h, _, cnt_h = rebalance_experts_eplb(skewed_layer, num_replicas=24, num_groups=4, num_nodes=2, num_gpus=8)
# Global policy triggers when num_groups % num_nodes != 0 (e.g., num_groups=1 across 2 nodes)
phy_g, _, cnt_g = rebalance_experts_eplb(skewed_layer, num_replicas=24, num_groups=1, num_nodes=2, num_gpus=8)
naive_imb, hier_imb = gpu_imbalance_ratio(skewed_layer[0], phy_h[0], cnt_h[0], num_gpus=8)
_, global_imb = gpu_imbalance_ratio(skewed_layer[0], phy_g[0], cnt_g[0], num_gpus=8)
assert naive_imb > 2.3 and hier_imb < 1.18 and global_imb < hier_imb

# --- Verification 3: Two-Batch Overlap (TBO) Decoding Latency Hiding ---
t_attn_us, t_disp_us, t_moe_us, t_comb_us = 420.0, 155.0, 95.0, 273.0  # DeepEP EP32 decode regime
serial_2mb_us = 2.0 * (t_attn_us + t_disp_us + t_moe_us + t_comb_us)
tbo_steady_2mb_us = 2.0 * max(t_attn_us, t_disp_us + t_moe_us + t_comb_us)
tbo_speedup = serial_2mb_us / tbo_steady_2mb_us
assert tbo_speedup > 1.75

print(
    f"EP64 vs TP64 (K=8, H=7168): TP_comm={stats_64['tp_comm_mib']:.1f} MiB (d_ff/64={int(stats_64['tp_inter_slice'])}) "
    f"vs EP_comm={stats_64['ep_comm_mib']:.1f} MiB (full d_ff={int(stats_64['ep_inter_full'])}, {stats_64['comm_ratio_tp_over_ep']:.2f}x less comm)"
)
print(f"Node-limited M=4 IB traffic per rank: Naive={naive_ib:.2f} MiB vs Rail-IB->NVLink={rail_ib:.2f} MiB (2.00x IB saving)")
print(f"Official EPLB phy2log exact match: Layer0={phy2log[0]}, Layer1={phy2log[1]}")
print(
    f"Skewed 16-expert GPU max/mean load: Naive={naive_imb:.3f} -> EPLB-Hierarchical={hier_imb:.3f} -> EPLB-Global={global_imb:.3f}"
)
print(
    f"Decode 2-microbatch latency: Serial={serial_2mb_us:.1f} us vs Steady-TBO={tbo_steady_2mb_us:.1f} us ({tbo_speedup:.2f}x throughput)"
)
print("All MoE Expert Parallelism, DeepEP rail forwarding, EPLB exact placement, and TBO overlap checks passed.")
```

```text
EP64 vs TP64 (K=8, H=7168): TP_comm=7056.0 MiB (d_ff/64=32) vs EP_comm=668.4 MiB (full d_ff=2048, 10.56x less comm)
Node-limited M=4 IB traffic per rank: Naive=202.12 MiB vs Rail-IB->NVLink=101.06 MiB (2.00x IB saving)
Official EPLB phy2log exact match: Layer0=[5, 6, 5, 7, 8, 4, 3, 4, 10, 9, 10, 2, 0, 1, 11, 1], Layer1=[7, 10, 6, 8, 6, 11, 8, 9, 2, 4, 5, 1, 5, 0, 3, 1]
Skewed 16-expert GPU max/mean load: Naive=2.348 -> EPLB-Hierarchical=1.166 -> EPLB-Global=1.115
Decode 2-microbatch latency: Serial=1886.0 us vs Steady-TBO=1046.0 us (1.80x throughput)
All MoE Expert Parallelism, DeepEP rail forwarding, EPLB exact placement, and TBO overlap checks passed.
```
---

## 延伸 / 追问

**追问 1：为什么在大规模集群服务中，扩大专家并行度（比如把 Decode 从 `EP16` 盲目扩到 `EP32` 甚至更高）反而可能让生产吞吐下降？工程上该如何根据 Batch Size 选择最优 EP 规模？**
1. **机内 NVLink 局部性稀释与尾延迟放大**：每扩大一倍跨机 EP，专家分布就更分散，原本留在高带宽机内 NVLink 域的词元流量比例成倍萎缩（例如单机 8 卡下，EP16 约有一半路由流量留在 NVLink 机内，扩至 EP32 后仅剩约四分之一留在机内，四分之三被迫挤上慢速跨机 RDMA 链路）。当单卡解码 Batch 极小（如 $B=8$）时，单卡减少一半专家权重读取带来的 HBM 收益足以压过 RDMA 小包延迟；但当生产并发提升至中等批量（如 $B=32$）时，跨机 RDMA 拥塞与多节点同步长尾反而成为主导瓶颈（如蚂蚁集团在 H20 部署 DeepSeek-R1 实测：`B=8` 时 EP32 略快于 EP16，而在生产甜点 `B=32` 时 EP32 吞吐反而较 EP16 倒退约 $13\%$）。
2. **爆炸半径（Blast Radius）与容错边界**：跨机 EP 组内的所有节点处于强耦合同步环中，单张网卡抖动或单台宿主机故障会拖垮整个 EP 实例。因此工程选型应在满足单卡 KV Cache 预算与 TPOT（每输出词元耗时）SLO 的前提下，通过基准压测寻找“HBM 权重读取收益”与“跨机 RDMA 流量代价”的拐点，而非无脑拉满最大 EP。

**追问 2：在 SGLang / vLLM 等现代推理引擎中开启在线 EPLB 重平衡，或者在 RL 后训练（如 `veRL`）向开启了 EPLB 的推理引擎热更新权重时，系统层面如何避免推理中断与权重校验错位？**
1. **在线无感平滑切换（Non-blocking Async Weight Migration）**：若在重排周期到达时阻塞主计算流去跨卡拷贝数十 GB 的专家权重，会引发百毫秒级的请求毛刺。生产级引擎在后台 CPU 线程异步运行 `rebalance_experts` 算出新旧物理槽位差分后，在独立低优先级 CUDA 通信流上按层分步 P2P 预拷贝新增或迁移的专家权重，待全部就绪后仅在相邻迭代（Forward Pass 边界）**原子切换指针与路由映射表 `log2phy`**，实现零请求停顿。
2. **RL 训推热更新的逻辑-物理重映射契约**：在强化学习训推分离或共卡重分片中，Actor 训练端维护的是未经复制的**标准逻辑专家权重 `[E_log, ...]`**，而推理端因开启 EPLB 持有重排且带多副本的**物理专家张量 `[E_phy, ...]`**（甚至为适配 DeepEP / MXFP4 对隐藏维做了额外对齐填充）。因此 `CheckpointEngine` 在同步新策略权重时，必须要么在传输前 `reset` 推理端映射，要么依据推理端当前活跃的 `phy2log` 映射表将每个逻辑专家的新参数精准广播覆写至其对应的**全部物理副本槽位**，否则会出现旧策略副本与新策略副本同层混跑的隐蔽静默精度事故。

**追问 3：DeepSeek-V3 在硬件设计建议中明确指出“每次用掉 20 个昂贵的 GPU SM 专门做通信转发是对 Tensor Core 的极大浪费”——工业界目前有哪些卸载或缩减通信 SM 占用的前沿方案？**
1. **TMA 硬件拷贝引擎与零拷贝视图（Zero-Copy & TMA Offload）**：Hopper / Blackwell 架构配备了独立的张量内存加速器（TMA）与异步拷贝引擎（Copy Engine）。`DeepEP` 的 `Hybrid-EP` / `Zero-copy` 分支与 `MoonEP` 通过消除 PyTorch 用户张量与通信缓冲区之间的显存二次搬运（直接将词元 RDMA 写入远端按专家排好序的目标槽位并返回零拷贝 Buffer View），配合 TMA 异步多播加载，将 Normal 模式的通信 SM 占用大幅压缩至个位数，甚至在纯机内 NVLink `BucketBuffer` 集合通信中实现 `num_sms = 0`。
2. **SM-Free 网络协处理器与单批细粒度信号重叠（LL-SBO）**：如蚂蚁集团贡献的 `Normal-SMFree` 与 `LL-SBO` 方案所示，一方面通过将通信控制面与网卡 DMA 词元搬运彻底解耦，释放全部计算 SM 给 GEMM；另一方面无需强凑双微批（避免小并发下强拆双批导致 GEMM 算力利用率减半），直接在单个批次内利用细粒度完成信号，令专家的 `Down-Projection GEMM` 按分块一边产出结果一边触发 `Combine Send` 跨网回传，在中小并发下同样实现通信延迟隐藏。

---

## 常见误区

- **误区一：“MoE 模型每个 Token 只激活 Top-$K$（比如 256 选 8，仅 $3.1\%$）的参数，所以做张量并行（TP）时的跨卡通信量也只有稠密模型的 $3.1\%$。”**
  事实：**恰恰相反，纯 TP 的通信量与激活专家数 $K$ 完全无关！** 在纯 TP 下，虽然只有被选中的专家参与局部矩阵计算，但每个词元分散在 $N$ 张卡上的部分和（Partial Sums）在离开 MoE 层前仍需对完整批次执行一次全量 `All-Reduce`（单卡传输约 $2TH$ 元素）。只有改用**专家并行（EP）配合 DP Attention**，让每张卡仅负责 $T/N$ 个输入词元并只把词元发往被选中的 $K$ 个专家，单卡通信量才会按 $K/N$ 比例真正随稀疏度下降。
- **误区二：“DeepEP 既然在预填充阶段用‘IB 发往目标节点 + NVLink 机内转发’吞吐那么高，解码（Decoding）阶段直接复用同一套内核就行。”**
  事实：**大批量吞吐优化与小批量微秒级延迟优化在系统机制上水火不容！** 两阶段转发虽然省带宽，但多出一次机内跳转同步延迟，且 Normal 模式依赖 GPU 向 CPU 回传动态接收词元数来分配紧凑显存，这会直接打断 `CUDA Graph` 录制并引入严重的 Host 同步泡。解码期单卡词元极少、带宽远未饱和而延迟极其敏感，必须切换为预分配固定容量缓冲区（`do_cpu_sync=False`）加 `IBGDA / NCCL Gin` 点对点直驱模式。
- **误区三：“EPLB 给热门专家复制了 3 个物理副本后，Router 选 Top-$K$ 时这个热门专家被选中的概率就会翻 3 倍，从而改变模型输出分布。”**
  事实：**EPLB 对模型数学输出是严格无损等价（Bitwise / Mathematically Preserving）的！** 门控路由器（Router）始终只在原始 $E_{\text{log}}$ 个**逻辑专家**上计算分数并选出 Top-$K$ 逻辑 ID 及权重；直到进入底层通信分发前，系统才查 `log2phy` 表将命中的热门逻辑专家词元按轮询或均匀随机**分流（Load-split）**到它的 3 个完全克隆的物理权重副本之一去执行计算，每个词元依然只算一次该专家、乘一次原始门控权重。

---

## 参考

- 选题线索：[MarsChange/Learning-For-LLM-Intern（`模型架构/MoE/MoE 和 Expert Parallelism.md`）](https://github.com/MarsChange/Learning-For-LLM-Intern/blob/14a045e05751f1a7d781832f7a942fe319874a2a/%E6%A8%A1%E5%9E%8B%E6%9E%B6%E6%9E%84/MoE/MoE%20%E5%92%8C%20Expert%20Parallelism.md)（固定 commit `14a045e0`）与 [zhaochenyang20/Awesome-ML-SYS-Tutorial（`rlhf/sys-design/readme-4.md`）](https://github.com/zhaochenyang20/Awesome-ML-SYS-Tutorial/blob/5cb285c055c7b0745c594056cfe6aebdc0ce0a8f/rlhf/sys-design/readme-4.md)（固定 commit `5cb285c0`），结合原论文与官方开源源码核实扩展。
- DeepSeek-AI, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)（`arXiv:2412.19437v1`，第 3.2.2 节跨节点 All-to-All 非对称转发、第 3.4 节 Prefill/Decode 部署与冗余专家、第 3.5 节通信硬件设计建议）。
- Zhao et al. (DeepSeek-AI), [deepseek-ai/DeepEP: An Efficient Expert-Parallel Communication Library](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md)（V2.6 固定 commit `091d5083` 及 V1 架构快照 commit `567632dd`）：Normal / Low-Latency 双模式内核、IBGDA 与 NCCL Gin 后端、零 SM 接收钩子及动态冗余权重预取/梯度归约 API。
- DeepSeek-AI, [deepseek-ai/EPLB: Expert Parallelism Load Balancer (`eplb.py`)](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/eplb.py)（固定 commit `d52c72d5`）：`balanced_packing`、`replicate_experts` 与分层/全局重平衡官方实现。
- 实时在线均衡与推理引擎实践：[MoonshotAI/MoonEP](https://github.com/MoonshotAI/MoonEP/blob/d86fda40329de4002e0cade6817df7b4b5512ee5/README.md)（固定 commit `d86fda40`）、[UltraEP: Unleash MoE Training and Inference on Rack-Scale Nodes with Near-Optimal Load Balancing](https://arxiv.org/abs/2606.04101)（`arXiv:2606.04101`）以及 [SGLang MoE Serving, DeepEP & EPLB 工程手册](https://github.com/fancyboi999/ai-engineering-from-scratch-zh/blob/11726b0c3b0aecfd6d1ad9c44d364f7d59340685/manuals/sglang-101/sections/6-2-moe-serving-deepep-and-eplb.md)（固定 commit `11726b0c`）（核查日期：2026-12-05）。
