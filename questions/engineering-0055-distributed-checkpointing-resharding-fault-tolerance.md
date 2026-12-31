---
id: engineering-0055
title: 万卡大模型训练容错与拓扑无关分布式检查点（Young-Daly 最优周期、DCP / ByteCheckpoint 异构重分片、MegaScale 可观测自愈与 TorchFT 步级容错）是如何协同突破小时级故障中断、存储带宽墙与停机重启级联损耗的？
category: engineering
tags: [distributed-checkpointing, fault-tolerance, bytecheckpoint, pytorch-dcp, megascale, torchft]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型预训练基础设施与面试指南（prakashkagitha/llm-stack-book §3.12 Checkpointing, Fault Tolerance & Long-Running Jobs 与 tianyi-zhang-02/cooking-agi 分布式恢复专题）扩展改编；ByteCheckpoint（NSDI 2025 arXiv:2407.20143）、MegaScale（NSDI 2024 arXiv:2402.15627）、Llama 3（arXiv:2407.21783）、TorchFT 与 PyTorch DCP 官方源码核实（见参考）
status: published
updated: 2027-01-01
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2027-01-01
    updated: 2027-01-01
---

## 问题

在万卡级超大规模预训练（如 `Llama-3-405B` 在 $16,384$ 张 H100 上 54 天内遭遇 $419$ 次非预期中断，平均约每 $3$ 小时一次故障）中，硬件掉卡、光模块闪断（Link Flapping）、掉队慢节点（Stragglers）与静默数据损坏（Silent Data Corruption, SDC）已从“偶发异常”演变为决定有效训练时间比（ETTR）的常态。工程落地往往遭遇三重棘手困境：一是保存检查点时若遗漏优化器或数据游标会导致**不报错的隐性收敛退化**，而每次同步写出近 TB 级状态又会严重阻塞全集群；二是故障剔除坏机缩容或跨阶段（预训练 $\to$ 长文本续训 $\to$ RL 后训练）切换 3D 并行拓扑时，ZeRO/FSDP 扁平化一维切片破坏了多维张量边界，导致传统按 Rank 保存的文件无法跨拓扑加载，存储读取与规划通信更成为恢复瓶颈；三是每次单机故障都推倒重建全集群 `ProcessGroup` 代价高昂，而慢节点与静默算错又不会主动抛出异常。围绕从 **检查点状态完备性与 Young-Daly 异步流水线 $\to$ 拓扑无关分布式重分片（`PyTorch DCP` & `ByteCheckpoint`）$\to$ 万卡深度可观测自愈与步级免重启容错（`MegaScale` & `TorchFT`）** 的演进脉络，请深入回答以下三个递进问题：

1. **为什么恢复训练时只加载 `model.load_state_dict()` 会引发隐蔽的训练退化？一份支持精确续训（Exact Resumability）的分布式检查点必须包含哪些状态、字节账本如何计算，以及如何用 Young-Daly 定律指导异步检查点流水线设计？** 请以 `70B` 参数模型采用 `BF16 参数 + FP32 AdamW` 为例精确核算各部分字节占比，推导 $N$ 节点集群的期望平均无故障时间 $\text{MTBF}$、算力浪费率公式与最优保存间隔 $T^* = \sqrt{2 T_{\text{save}} T_{\text{MTBF}}}$，并结合 `PyTorch DCP`（`dcp.async_save`）源码阐明锁页内存（Pinned Memory）异步暂存的两条并发安全铁律、独立子进程写盘消除 GIL 争用的机制，以及为何多进程 `DataLoader`（`num_workers > 0`）主进程游标会彻底失效并如何在弹性变拓扑（如 $512 \to 256$ 卡）下无重无漏重算全局 Token 偏移。
2. **当训练并行度发生变化（如故障缩容改变 `DP` 或跨阶段调整 `TP/PP/FSDP`）时，`PyTorch DCP` 与 NSDI 2025 `ByteCheckpoint` 是如何实现零离线转换的加载期在线重分片（Load-Time Resharding）并突破大规模 I/O 瓶颈的？** 请对比 `ZeRO/FSDP` 一维扁平切片产生“不规则张量分片（Irregular Tensor Shards）”时，`FSDP` 同步 `All-Gather` 合并与 `ByteCheckpoint` 零通信多维规则块分解（`(fqn, nD_offsets, nD_lengths)`）的开销差异；结合源码解析保存端 `Worst-Fit` 副本去重负载均衡、加载端单读 + `All-to-All` 跨 DP 分发、消除万卡 $62\text{ s}$ 规划停顿的 `PlanLRUCache`、视图切片克隆防写放大及 `HDFS` 多分片元数据级拼接机制。
3. **面对全集群 `NCCL` 超时雪崩、约 $0.5\%$ 的掉队慢节点、静默数据损坏（SDC）以及频繁的局部节点掉线，NSDI 2024 `MegaScale` 与 Meta `TorchFT` 是如何实现毫秒级根因定位与步级免全停自愈（In-Band Per-Step Fault Tolerance）的？** 请解析 `MegaScale` 基于 RDMA 流量波形、零同步 `CUDA Event` 热力图、3D 并行“超时日志差集”定位挂死节点与异步树状 `gRPC Barrier` 的闭环；结合 `meta-pytorch/torchft` 的 `Lighthouse`（Rust）与 `Manager` 源码，剖析防脑裂法定人数（Quorum）状态机、`use_async_quorum` 前向重叠在线热迁移（Live Peer Recovery）与 `DiLoCo` 伪梯度容错聚合机制，并说明为何传统浮点校验和（ABFT）在 `BF16` 实测中难以可靠拦截真实硬件 SDC。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2027-01-01

**万卡大模型训练突破“小时级硬件中断、TB 级检查点 I/O 停顿、跨拓扑重分片失配与单点故障全集群陪葬”的核心工程路线，是构建异步零阻塞持久化底座 $\to$ 拓扑解耦在线重分片引擎 $\to$ 细粒度可观测与步级免重启法定人数协议的三层协同体系：（1）在状态账本与异步流水线层，精确续训必须原子保存四类状态——模型权重（BF16 占 $2P$）、优化器状态（FP32 主权重与一二阶动量 $m_t, v_t$ 占 $12P$，`70B` 模型总计 $980\text{ GB}$ 中优化器独占 $85.7\%$）、全设备 RNG 状态与全局步数/LR/数据游标；根据 Young-Daly 定律，集群 $\text{MTBF} = \frac{1}{N\lambda}$ 随规模反比缩水（千节点达 $58.6\text{ min}$），通过 `PyTorch DCP` 锁页内存双缓冲 `D2H` 快照 + `AsyncCheckpointerType.PROCESS` 独立子进程异步落盘将阻塞耗时 $T_{\text{save}}$ 从分钟级压至秒级（如 $8\text{ min} \to 15\text{ s}$），不仅避免绕过 GIL 拖慢主流水线，更将最优检查点间隔 $T^* = \sqrt{2 T_{\text{save}} T_{\text{MTBF}}}$ 收紧至 $5.4\text{ min}$、算力总损耗从 $>30\%$ 压降至 $9.2\%$，同时借助 `StatefulDataLoader` 聚合子进程预取缓冲与全局已消费词元重算公式消除多 Worker 游标盲区与弹性缩容重复/跳读；（2）在拓扑无关重分片层，以全局多维逻辑坐标 `(fqn, nD_offsets, nD_lengths)` 解耦物理并行度，`ByteCheckpoint` 将 ZeRO/FSDP 跨行截断的一维不规则分片在元数据层直接拆解为多个规则子矩形块以省去昂贵的保存前 `All-Gather`，配合 `Worst-Fit` 副本去重均衡写负载、`PlanLRUCache` 消除万卡 $62\text{ s}$ 重复规划、加载期跨 DP 单次读取加 `All-to-All` 转发以及前一迭代异步预取 `DataLoader` 状态，将检查点停顿削减 $54.2\times$；（3）在集群自愈与步级容错层，`MegaScale` 结合 RDMA 周期流量跌落预警、免同步 `CUDA Event` 慢节点热力图与 3D 拓扑“超时报警节点 vs 静默真凶节点”差集定位，将故障定位与恢复压缩至 $15\text{ min}$ 内；而 `TorchFT` 进一步引入中心 `Lighthouse` 与副本组 `Manager`，利用严格过半存活校验（$|\mathcal{P}| > |\mathcal{H}|/2$）防脑裂，在 HSDP/DDP 与 `DiLoCo` 伪梯度同步中实现故障副本单步热剔除与健康对等节点（Healthy Peer）流式状态直传恢复，彻底告别单点故障引发的全集群销毁重启。**

在展开数学推导与源码细节前，建议结合题库内已有题目串联完整知识链路：关于 `ZeRO-1/2/3`、`PyTorch FSDP2`（`DTensor` 逐参数第 0 维切分）与 `Megatron TP+SP` 的显存状态分片原理，请参阅 [engineering-0048](engineering-0048-zero-fsdp2-megatron-tp-sp-selective-recomp.md)；关于流水线并行（`1F1B`、`Zero Bubble` 与 `DualPipe`）的微批次依赖与原地优化器回滚，请参阅 [llm-0049](llm-0049-pipeline-parallelism-1f1b-zero-bubble-dualpipe.md)；关于混合精度与超低比特训练（`BF16`、`FP8`、`NVFP4`）及优化器动量状态，请参阅 [llm-0048](llm-0048-fp8-nvfp4-mxfp4-microscaling-training-inference.md) 与 [llm-0050](llm-0050-muon-newton-schulz-muonclip-optimizer.md)；关于算子级确定性归约与数值复现边界，请参阅 [engineering-0052](engineering-0052-batch-invariance-deterministic-serving-zero-mismatch-rl.md)。

---

### 1. 检查点状态完备性、Young-Daly 最优周期与异步状态流水线

#### 1.1 隐性收敛退化陷阱、14P 字节账本与 Young-Daly 算力浪费极小化

面试高频追问：“如果恢复脚本只写了 `model.load_state_dict(ckpt)`，然后重新初始化 `AdamW` 和 `CosineAnnealingLR` 继续跑，代码完全不报错，会发生什么？”
答案是**发生极难察觉的“静默优化失配（Silent Optimizer/Scheduler Mismatch）”**：丢弃 `AdamW` 的一阶动量 $m_t$ 与二阶二阶矩 $v_t$ 会迫使优化器从全零重新累积梯度矩估计，导致恢复后数百步内有效更新方向失真、有效步长剧烈震荡（表现为 Loss 突跳尖峰后再缓慢回落）；若同时重置了学习率调度器的 `last_epoch=0`，模型更会在训练中后期错误重入高学习率 Warmup 斜坡，直接冲毁已收敛特征；若还漏存了 `FP32 Master Weights`，仅从截断后的 `BF16` 权重重建主权重则会永久抹除累积的小梯度尾数更新。一份支持**精确续训（Exact Resumability）**的检查点必须完整包含四类状态：
1. **模型参数（Model Parameters）**：设参数量为 $P$，`BF16` 存储占 $2P$ 字节；
2. **优化器状态（Optimizer State）**：混合精度 `AdamW` 需维护 `FP32` 主权重副本、一阶矩 $m_t$ 与二阶矩 $v_t$ 共 $3$ 份 `FP32` 缓冲区，占 $3 \times 4P = \mathbf{12P}$ 字节（若为 `FP16` 动态损失缩放还需保存 `GradScaler` 的缩放因子与步数计数器）；
3. **全栈随机数生成器状态（Per-Rank RNG States）**：每个 Rank 独立的 Python `random`、`NumPy`、CPU `torch` 与当前 GPU `torch.cuda` RNG 状态（控制 Dropout、随机数据增广与随机舍入）；
4. **训练进度与数据流元数据（Training & DataLoader Metadata）**：全局 `step`、LR Scheduler 状态以及精确到已消费样本/词元的分布式数据加载器游标。

以 **`70B` 参数模型（$P = 70 \times 10^9$）** 为例，单次完整检查点体积为：
$$\text{Size}_{\text{ckpt}} = \underbrace{2P}_{\text{BF16 权重 } (140\text{ GB})} + \underbrace{12P}_{\text{FP32 AdamW 状态 } (840\text{ GB})} = 14P = \mathbf{980\text{ GB}}$$
其中优化器状态高达 $\frac{12P}{14P} = \mathbf{85.7\%}$（是模型权重的 **$6$ 倍**），这正是保存完整训练检查点远比导出推理权重沉重得多的根本原因。

在大规模集群上，设单节点小时故障率为 $\lambda$（工业界典型值 $\lambda \approx 10^{-3}\text{ h}^{-1}$，即单机平均约 $41.7$ 天出一次故障），则 $N$ 节点紧耦合集群的总故障率呈线性放大 $\Lambda = N\lambda$，期望平均无故障时间为 $\mathbb{E}[\text{MTBF}_{\text{cluster}}] = \frac{1}{N\lambda}$。当 $N = 1024$ 节点时，$\text{MTBF} = \frac{60}{1.024} \approx \mathbf{58.59\text{ min}}$——平均不到一小时全集群就会断一次！设做功间隔为 $T_{\text{ckpt}}$，每次保存检查点硬阻塞集群的时间为 $T_{\text{save}}$（在 $T_{\text{ckpt}} \ll T_{\text{MTBF}}$ 一阶近似下，故障平均落在两个检查点正中间，损失 $\frac{1}{2}T_{\text{ckpt}}$ 进度），则**无效算力浪费比例（Waste Fraction）**为：
$$\operatorname{Waste}(T_{\text{ckpt}}) \approx \underbrace{\frac{T_{\text{save}}}{T_{\text{ckpt}}}}_{\text{固定保存开销}} + \underbrace{\frac{T_{\text{ckpt}}}{2\,T_{\text{MTBF}}}}_{\text{故障重算期望损失}}$$
对 $T_{\text{ckpt}}$ 求导令其为零：
$$-\frac{T_{\text{save}}}{T_{\text{ckpt}}^2} + \frac{1}{2\,T_{\text{MTBF}}} = 0 \implies T^* = \sqrt{2 \cdot T_{\text{save}} \cdot T_{\text{MTBF}}}, \qquad \operatorname{Waste}_{\min} = \sqrt{\frac{2\,T_{\text{save}}}{T_{\text{MTBF}}}}$$
这就是著名的 **Young-Daly 最优检查点间隔公式**。以 $N=1024$（$T_{\text{MTBF}} = 58.59\text{ min}$）、固定间隔 $T_{\text{ckpt}} = 30\text{ min}$ 为例：若采用同步写盘（$T_{\text{save}} = 8\text{ min}$），浪费率高达 $\frac{8}{30} + \frac{30}{117.19} = 26.7\% + 25.6\% = \mathbf{52.3\%}$（即使取最优间隔 $T^*=30.6\text{ min}$ 最低浪费仍达 $52.3\%$）；一旦切换为**异步检查点**将硬阻塞压至仅需 `GPU -> CPU Pinned Memory` 快照拷贝的 $T_{\text{save}} = 0.25\text{ min}$（$15\text{ s}$），原 $30\text{ min}$ 间隔下浪费率骤降至 $0.8\% + 25.6\% = \mathbf{26.4\%}$，且此时重算项反过来主导损耗，允许我们将检查点加密至最优周期 $T^* = \sqrt{2 \times 0.25 \times 58.59} \approx \mathbf{5.41\text{ min}}$，使总算力浪费进一步压降至 **$9.24\%$**！

#### 1.2 PyTorch DCP 异步暂存安全不变量、多 Worker 游标黑洞与弹性全局词元重算

核对 `pytorch/pytorch` 的 `torch/distributed/checkpoint/state_dict_saver.py`（`dcp.async_save`）与 `ByteCheckpoint` `store_engine.py`，工业级两阶段异步持久化必须严守三条底层工程铁律：
1. **两条并发内存安全铁律 + 独立进程规避 GIL**：第一，**严禁直接共享原地可变缓冲区**——下一步的 `optimizer.step()` 会原位覆写 GPU 上的参数与 $m_t, v_t$，因此阻塞阶段（Stage 1）必须将分片拷贝至预分配的 CPU **锁页内存池（Pinned Memory Pool + Ping-Pong 双缓冲）**，或利用专用 CUDA Copy Stream 配合事件同步完成不可变快照；第二，**下一次保存开始前必须 `join/sync` 上一次后台写任务**，且所有分片写盘并完成 `checksums.json` 落盘后才能原子写入 `COMPLETE` 哨兵文件（恢复时按时间倒序扫描同时具备 `COMPLETE` 且通过 SHA-256 校验的最新目录，损坏时自动回退至上一保留版本）。此外，`PyTorch DCP` 提供 `AsyncCheckpointerType.PROCESS`（而非默认 `THREAD`），将序列化与网络上传放进**独立操作系统子进程**，彻底消除后台线程与主训练循环争抢 Python `GIL` 导致的隐性 Step 变慢；注意主进程 `D2H` 阶段无需强加全局 `dist.barrier()`（各 Rank 仅覆写自身本地显存，去掉屏障可避免最慢单机的 PCIe 抖动拖慢全集群）。
2. **`num_workers > 0` 下的数据加载器游标完全失效陷阱**：手写 `IterableDataset` 在 `__iter__` 中递增 `self._offset` 时，一旦开启多进程预取（`DataLoader(num_workers=4, prefetch_factor=2)`），`fork/spawn` 出的子进程各自修改的是**进程私有副本**，主进程调用 `dataset.get_state()` 永远返回初始值 `0`！即便强行跨进程读取子进程游标，由于预取队列中还囤积了最多 `num_workers * prefetch_factor` 个“已产出但尚未被训练循环消费”的在途批次，直接存子进程游标会导致恢复后永久漏训这批数据。生产环境（如 `torchtitan`）统一采用 **`torchdata.stateful_dataloader.StatefulDataLoader`** 精确汇总各 Worker 游标与预取队列快照，或如 `ByteCheckpoint` 在检查点步的**前一步（Step $N-1$）**通知各读取子进程预先打包状态放入队列，实现检查点步零阻塞拉取（将 $8\text{ s}$ 采集停顿降为 $\approx 0\text{ s}$）。
3. **跨拓扑弹性续训（Elastic Resuming）的全局词元流映射**：当作业在 `world_size = 512` 卡崩溃、因坏机维修缩容至 `new_world_size = 256` 卡重启时，旧的逐 Rank 分片游标完全失效。标准解法是持久化全局累计已消费词元数 `global_token_offset`，设每卡每步消费词元数为 $C_{\text{rank}} = \text{seq\_len} \times \text{micro\_batch\_size}$，新拓扑单步全局词元数为 $C_{\text{step}} = C_{\text{rank}} \times W_{\text{new}}$，则已完成完整步数与新拓扑下第 $r \in [0, W_{\text{new}})$ 号 Rank 的起始词元偏移精确为：
   $$\text{steps\_done} = \left\lfloor \frac{\text{global\_token\_offset}}{C_{\text{step}}} \right\rfloor, \qquad \operatorname{StartOffset}(r) = \text{steps\_done} \cdot C_{\text{step}} + r \cdot C_{\text{rank}}$$
   例如已消费 $8,388,608$ 词元、$C_{\text{rank}} = 8,192$、缩容至 $W_{\text{new}} = 256$ 时，$C_{\text{step}} = 2,097,152$，精确对齐 $\text{steps\_done} = 4$，`Rank 0` 从 $8,388,608$ 起读、`Rank 255` 从 $10,477,568$ 起读，拼成无重叠无遗漏的连续分区（切忌把第一项的乘数 $C_{\text{step}}$ 误写成 $C_{\text{rank}}$，否则全集群会倒退回数据流开头重训）。

---

### 2. 拓扑无关分布式检查点与在线重分片：PyTorch DCP 与 ByteCheckpoint

#### 2.1 逻辑多维分片元数据、ZeRO 不规则分片零通信分解与视图防写放大

为什么传统 `torch.save(local_shard, f"rank_{r}.pt")` 无法跨并行拓扑恢复？因为它丢失了局部张量在完整逻辑张量中的几何坐标。`PyTorch DCP`（基于 `DTensor`）与 NSDI 2025 `ByteCheckpoint`（Wan et al., `arXiv:2407.20143`，核实自 `ByteDance-Seed/ByteCheckpoint`，Commit `6f00167c`）将检查点表示与运行时并行度彻底解耦：每个张量通过全局唯一限定名 `FQN` 标识，分片元数据记为三元组 **`ShardMeta = (fqn, nD_offsets, nD_lengths)`**（辅以记录 stride/dtype 的 `BasicMeta` 与存储文件内字节区间 `ByteMeta`，统一汇聚至单份全局 `.metadata` 索引文件）。加载期无论新集群采用何种 `TP × PP × DP/FSDP` 组合，各新 Rank 只需计算自身目标分片的多维超矩形区间，与 `.metadata` 中已存分片做**多维区间求交（Bounding-Box Intersection）**，按精确字节偏移读取交集片段并窄化拷贝（`narrow_tensor_by_index` + `target.copy_(tensor)`；注意在自定义 `DCP StorageReader` 中绝不能只调空钩子 `planner.commit_tensor` 而漏写 `target.copy_`，否则模型权重将保持随机初始化却不报错！）。

然而在工业界广泛使用的 **`Megatron ZeRO-2` 与 `FSDP1`（`FlatParameter`）** 中，参数与优化器状态会先展平拼接为一维向量再按 `DP` 等分，极易产生无法直接还原为单个多维矩形块的**不规则张量分片（Irregular Tensor Shards）**：
- **典型算例与 `DCP` 痛点**：设二维参数 $B$ 全局形状为 `(3, 2)`（共 $6$ 个元素），展平后在 `DP=2` 上切分，`Rank 0` 持有前 $3$ 个元素 `[(0,0), (0,1), (1,0)]`（一行半！），根本无法写成单个 `(2D_offset, 2D_length)` 矩形。早期 `FSDP + DCP` 为消除不规则分片，被迫在每次保存时对每个分片执行同步 `All-Gather` 拼回完整张量再交错 `D2H` 拷贝，引发灾难性的通信与同步停顿；
- **`ByteCheckpoint` 零通信多维规则块分解**：`ByteCheckpoint` 在不搬运任何 GPU 数据的前提下，将上述 `Rank 0` 持有的 $3$ 元素不规则一维切片在元数据层直接分解为**两个规则二维子块**：第 $0$ 整行 `offsets=(0, 0), lengths=(1, 2)` 与第 $1$ 行首元素 `offsets=(1, 0), lengths=(1, 1)`（同理 `Rank 1` 分解为 `offsets=(1, 1), lengths=(1, 1)` 与 `offsets=(2, 0), lengths=(1, 2)`）。仅增加几字节元数据条目，便以**零集合通信、零额外保存阻塞**完美打通任意拓扑加载期重分片！
- **切片视图防写放大细节（核实自 `store_engine.py` 第 145 行）**：当框架产出的分片是底层大 `Storage` 的切片视图（`tensor.nbytes != tensor.untyped_storage().nbytes()`）时，`torch.save` 默认会把整块底层存储全量序列化导致数倍写放大！源码显式校验并在不等时调用 `tensor = tensor.clone()` 剥离最小紧凑存储后再拷入锁页内存池。

#### 2.2 全栈规模化 I/O 优化：Worst-Fit 均衡去重、Plan 缓存与单读 All-to-All 转发

当训练规模推至 `8,960` 卡、`405B` 参数时，朴素分布式检查点会撞上三大扩展性高墙，`ByteCheckpoint` 与 `PyTorch DCP`（`_dedup_save_plans.py`）给出了清晰的算法化解法：
1. **保存端副本去重的 `Worst-Fit` 负载均衡**：在混合并行中，模型权重（或非 ZeRO 状态）在 `DP` 组内存在多份完全相同的副本。若简单指定 `DP Rank 0` 保存全部共享状态（即 `save_to_lowest_rank=True`），第一组节点会瞬间沦为严重 I/O 慢节点。核对 `PyTorch` `dedup_save_plans` 与 `ByteCheckpoint` `custom_dedup_tensors` 源码，协调器将待去重张量按体积降序排列，每次贪心指派给**当前累计分配写入字节数最小**的持有者 Rank（`min(plan_indices, key=lambda idx: plan_to_size[idx])`，即 `Worst-Fit` 装箱），使各 DP Rank 并发吃满上行网卡与存储带宽（`4,800` 卡模型状态上传较 `2,400` 卡提速 $3.03\times$）；
2. **规划元数据 LRU 缓存（`PlanLRUCache`）消除 $O(N)$ 集合通信停顿**：每次保存若重新执行全集群 `Gather` 局部计划 $\to$ Rank 0 全局去重校验 $\to$ `Scatter` 最终计划，在 `8,960` 张 GPU 上仅规划阶段就需停顿 **$62\text{ s}$**（`4,800` 卡 Megatron 模型需 $17.09\text{ s}$ + 优化器 $6.46\text{ s}$）！由于单次训练会话内并行拓扑恒定，`ByteCheckpoint` 引入 `PlanLRUCache` 缓存首次生成的 `SavePlan` 与全局 `.metadata`，将后续所有检查点步的规划耗时直接压降至 **$0.00\text{ s}$**；
3. **加载端跨 DP 零冗余读取 + `All-to-All` 流水线与存储层定制**：恢复或重分片加载处于绝对关键路径，若成百上千个 `DP` 组重复从远端存储拉取同一份权重分片，会瞬间打爆存储集群带宽。`MegaScale` 采用单组读取后组内 `Broadcast`，`ByteCheckpoint` 更进一步在加载计划中把读取任务**均摊至同一 DP 组的所有空闲 Worker**，形成 `多线程分段预读至 /dev/shm -> 并行反序列化 -> H2D 拷贝 -> GPU 间高速 All-to-All 互换` 的四级重叠流水线；针对底层 `HDFS` 单文件仅支持追加写（Append-only）的限制，将大文件切分为定长子文件多线程并发上传后做**元数据级块拼接（Metadata-level Concatenation）**，配合无状态 `NNProxy` 扛住 $10\text{ 万 QPS}$ 元数据风暴与 `SSD -> HDD` 自动冷热降级，实现单文件读写 $2\sim 3\text{ GB/s}$、平均检查点停顿降低 **$54.20\times$**。
---

### 3. 万卡深度可观测自愈、步级免重启容错与静默损坏防御：MegaScale 与 TorchFT

#### 3.1 MegaScale 万卡自愈：RDMA 波形预警、零同步 CUDA Event 热力图与“日志差集”挂死定位

在万卡 3D 并行训练中，最消耗工程师精力的不是显式报错退出的进程（Fail-Stop），而是**全集群 `NCCL` 连环超时卡死（Hang）、约 $0.5\%$ 的隐性慢节点（Stragglers）以及随步数推移逐渐下滑的 MFU**。Jiang et al.（*MegaScale*, NSDI 2024, `arXiv:2402.15627`）与 *Llama 3*（`arXiv:2407.21783`）构建了四层非侵入式诊断自愈闭环：
1. **带 RDMA 流量特征的心跳守护与轻量分层自检**：每台物理机驻留独立 Daemon 周期性向 Driver 上报进程状态、实时过滤的 `stdout/stderr` 异常关键字以及**毫秒级/秒级 RDMA 网卡流量指标**。由于训练每步通信呈严格周期性，当某节点出现无报错假死或光模块闪断（Link Flapping，需显式调大 `NCCL` 超时阈值以容忍数秒级网卡 Down-Up 自恢复，并排查 AOC 光缆衰减）导致 RDMA 流量异常跌落或归零时，Driver 自动挂起作业并下发两级轻量自检——先跑机内 `RNIC Loopback` 全网格与 `All-to-All` 测 PCIe/NVLink 降速，通过后再与同 ToR 交换机邻居跑 `All-Reduce`，在 `< 10 min` 内精准驱逐坏机并拉起热备节点，`< 15 min` 追平进度（保持 $>90\%$ ETTR）；同时如 `ByteCheckpoint` 附录 B 所述，用**异步树状 `gRPC Barrier`** 替代万卡耗时 $20\text{ s}$ 的同步 `torch.distributed.barrier()` 完成检查点完整性确认；
2. **3D 并行“超时日志差集”秒级揪出 `NCCL` 挂死真凶与 `Flight Recorder`**：当单块故障 GPU 在 `NVLink` Load/Store 或集合通信中卡死时，全集群上万张卡会因数据依赖级联阻塞并喷涌海量 `Watchdog Timeout` 日志，淹没真正源头。`MegaScale` 利用一个精妙的不对称性质：**被动等待而超时的健康节点在退出前会正常写出自己当前阻塞的通信算子日志，唯独真正硬件挂死的故障节点因内核卡死而“静默无日志”**！在 3D 并行拓扑视图中做一次集合差集即可瞬间锁定故障源；在 PyTorch 生态中则配合内置环形缓冲区 **`NCCL Flight Recorder`**（`TORCH_NCCL_TRACE_BUFFER_SIZE`），在看门狗超时瞬间自动转储各进程组已完成/挂起的通信序列号与调用栈（`TorchFT` 在每次重配 `ProcessGroup` 后会自动切换目录并调用 `_reset_fr_recording_nccl()` 防止旧轨迹污染）；
3. **零同步 `CUDA Event` 计时器捕获 $0.5\%$ 慢节点与 GC 漂移**：传统 `torch.profiler` 依赖频繁主机同步，开启即拖垮生产吞吐。`MegaScale` 采用纯设备端 `CUDA Event` 打点经本地日志流式异步推送至 `Kafka` 生成全局热力图，不仅揪出约 $0.5\%$ 单卡 GEMM 微基准正常但端到端前向慢 $10\%$ 的亚健康机器，还破获了“前向/反向纯计算耗时恒定、MFU 却随训练步数持续下滑”的经典悬案——根源是部分代码段的**非确定性 Python 垃圾回收（GC）抖动**造成各 DP Rank 发起末尾 `Reduce-Scatter` 的时间差（Time Skew）随步数不断放大，迫使全组等待最晚到达者！手动对齐禁用自动 GC 并移除抖动算子后 MFU 立即恢复平稳。

#### 3.2 TorchFT 步级免重启容错：Lighthouse 防脑裂 Quorum、在线 Peer 直传与 DiLoCo 伪梯度

即便检查点恢复缩短到分钟级，在数万卡规模下“坏一张卡就销毁全集群进程组并回滚重跑”依然昂贵。Meta 开源的 **`TorchFT`**（核实自 `meta-pytorch/torchft` `src/lighthouse.rs`、`torchft/manager.py` 与 `local_sgd.py`，Commit `85fbd2f1`）将容错粒度从“作业重启级”推进到**“训练步级（Per-Step In-Band Fault Tolerance）”**，适配 `DDP`、`Fault-Tolerant HSDP`（组内 FSDP/TP + 跨副本组容错）以及半同步 `LocalSGD / DiLoCo`：
1. **`Lighthouse` 防脑裂法定人数（Quorum）状态机**：架构由全局轻量级 Rust 协调器 `Lighthouse` 与每个副本组（Replica Group）内的 `Manager` 组成（注意若组内不同 Rank 步数失步，`manager.rs` 上报 `NO_STEP = -1` 拒绝参选）。每步通过 `start_quorum()` 协商存活拓扑，`lighthouse.rs` 中的 `quorum_compute` 严格执行四道安全门禁：
   - **快速路径（Fast Quorum）**：若上一轮 `prev_quorum` 的全体成员心跳均在 `heartbeat_timeout_ms`（默认 $5\text{ s}$）内且均已报到，立即零等待复用原进程组，`quorum_id` 保持不变；
   - **最小规模与严格过半防脑裂守卫（Split-Brain Guard）**：重配新法定人数时，不仅要求健康参选副本数 $|\mathcal{P}| \ge \text{min\_replicas}$，还强制要求**严格大于当前所有已知心跳存活副本数的一半**：
     $$|\mathcal{P}| > \left\lfloor \frac{|\mathcal{H}_{\text{heartbeat}}|}{2} \right\rfloor \quad (\text{源码逆否判定: } \texttt{healthy\_participants.len() <= healthy\_replicas.len() / 2} \implies \text{拒绝})$$
     防止网络分区时两侧子集群各自形成独立 Quorum 导致模型分叉！
   - **掉队宽限窗口（Straggler Join Timeout）**：若已满足过半合法条件但仍有健康心跳副本尚未报到（$|\mathcal{P}| < |\mathcal{H}|$），从首个到达者起最多等待 `join_timeout_ms`（默认 $60\text{ s}$），避免偶发微抖动频繁触发重配。
2. **前向重叠异步重配与对等节点在线热恢复（Live Peer-to-Peer Healing）**：开启 `use_async_quorum=True` 时，Quorum 协商在后台线程与当前步前向传播并行执行；一旦成员变更（`quorum_id` 递增），调用底层支持动态重配的进程组 `pg.reconfigure()`。当新副本（或重启归队的副本）步数落后于集群 `max_step` 时，**完全无需读取慢速远端磁盘检查点**——`Lighthouse` 直接指派一个处于 `max_step` 的健康副本作为源端，在独立 `_recovery_stream` 上等待训练流 `state_dict_ready` 事件（并由读写锁 `_state_dict_lock` 保护防 `optimizer.step()` 并发写冲突），通过 `HTTPTransport / PGTransport` **内存对内存直传 `state_dict`**！恢复期间加入方设置 `_healing = True` 并在 `allreduce` 中将自身梯度清零（`if not self.is_participating(): tensor.zero_()`），待反向传播结束经 `should_commit()` 全员投票无误后才原子递增步数提交更新（若设置 `WorldSizeMode.FIXED_WITH_SPARES`，超额热备副本平时贡献零梯度，故障瞬间零停顿顶替）。
3. **`DiLoCo` 低频伪梯度容错与硬件静默数据损坏（SDC）边界**：在跨机房或弱网集群下，`TorchFT` 结合 `StreamingDiLoCo` 让各副本组用内层 `AdamW` 独立训练 $H$ 步（如 $H=500$），仅在同步点对锁页内存备份的全局快照计算**伪梯度** $\Delta_k = \theta_{\text{global}} - \theta_k^{(H)}$ 执行容错 `All-Reduce` 并由外层 Nesterov 优化器更新；任何副本在中途崩溃至多损失该副本自身的 $H$ 步局部功，绝不阻塞其余存活副本！最后针对硬件老化引发的**静默数据损坏（SDC，不报错但算出错误数值）**，Ma et al.（`arXiv:2502.12340`）在云厂商真实退役坏机上实测表明：传统矩阵乘校验和 **ABFT**（判据 $\|Cw - A(Bw)\|_\infty > k u \|A\|_\infty \|B\|_\infty$）依赖 `FP32` 极小舍入单位 $u$，在 `BF16`（仅 $7$ 位尾数，$u = 2^{-8}$）下直接运行会在健康节点触发大量误报，且真实硬件 SDC 往往仅稀疏扰动极少数元素（如 $4.78 \times 10^{-3}$ 比例）或发生在 GEMM 之外的算子中，导致无穷范数增量湮没在浮点误差界内而漏检。因此工业界防御 SDC 必须依靠**周期性确定性金丝雀算子对拍、跨 DP 梯度范数/Loss 离群值监控与停机间隙硬件压力巡检**协同拦截。

| 容错与持久化技术栈 | 代表系统与核心组件 | 解决的核心痛点 | 关键机制与架构原语 | 工程收益与适用边界 |
| :--- | :--- | :--- | :--- | :--- |
| **两阶段异步检查点** | `PyTorch DCP` (`async_save`) / `CheckFreq` | 同步写盘分钟级硬阻塞与 Python GIL 争用 | Pinned Memory 快照 + `PROCESS` 独立子进程异步上传 + `COMPLETE`/SHA256 | 硬阻塞从分钟压至秒级，$T^*$ 缩短后算力总损耗降至 $<10\%$；单节点断电仍回退上一落盘点 |
| **拓扑解耦在线重分片** | `ByteCheckpoint` (NSDI'25) / `DCP DTensor` | 故障缩容或跨阶段变 `TP/PP/DP` 无法加载及 I/O 墙 | `(fqn, nD_offsets, nD_lengths)` 不规则块零通信分解 + `Worst-Fit` 去重 + `PlanLRUCache` | 零离线转换脚本，消除万卡 $62\text{ s}$ 规划停顿，检查点停顿平均降 $54.2\times$ |
| **深度可观测自愈底座** | `MegaScale` (NSDI'24) / `NCCL Flight Recorder` | 慢节点拖垮 MFU、光模块闪断与 `NCCL` 超时雪崩 | RDMA 流量波形检测 + 免同步 `CUDA Event` 热力图 + 3D 拓扑“无日志真凶”差集定位 | $>90\%$ 故障自动定位驱逐，`<15 min` 恢复并消除 GC 时间偏斜，维持 $>90\%$ ETTR |
| **步级免重启容错** | `Meta TorchFT` (`Lighthouse` + `Manager` + `DiLoCo`) | 单机故障触发全集群 Tear-down 与慢盘回滚 | 严格过半防脑裂 Quorum + `pg.reconfigure` + `_recovery_stream` 对等内存直传 | 故障仅丢弃单步（或单副本 $H$ 步），彻底消除全作业重启；需存在副本冗余维度（DDP/HSDP） |

```text
万卡大模型训练异步持久化、在线重分片与步级免重启容错（ByteCheckpoint + MegaScale + TorchFT）协同全景：

  [训练迭代主循环 Step t] ──► 前向/反向计算 (CUDA Event 零同步打点 + 禁用非对齐 GC + RDMA 周期波形监控)
         │
         ├── A. 步级免重启容错快路径 (TorchFT In-Band Fast Path, 毫秒~秒级):
         │      ├─ 前向重叠: 后台线程调 Lighthouse.quorum_compute [校验 |P| >= min_replicas 且 |P| > |H|/2 防脑裂!]
         │      ├─ 故障自愈: 坏副本失联 -> 存活组 pg.reconfigure(quorum_id) 继续跑; 新副本归队 -> 健康 Peer 经 _recovery_stream 直传 state_dict
         │      └─ 提交门控: 落后/恢复中副本置 tensor.zero_() ──► should_commit() 全组一致通过后才执行 optimizer.step()
         │
         └── B. 拓扑无关持久化保底慢路径 (ByteCheckpoint / PyTorch DCP Backstop, 每 T* = sqrt(2·T_save·MTBF) 触发):
                ├─ Stage 0 预取与缓存: Step t-1 子进程预打包 DataLoader 游标; 命中 PlanLRUCache 跳过万卡 62s 规划通信
                ├─ Stage 1 秒级快照: 切片视图先 clone() 防写放大 ──► D2H 拷入 CPU Pinned Memory 双缓冲池 (主训练流立即继续 Step t+1!)
                ├─ Stage 2 异步落盘: 独立子进程序列化 + ZeRO 1D 不规则分片拆为多维矩形 ShardMeta + Worst-Fit 去重并发写 HDFS -> 写 COMPLETE
                └─ 跨拓扑弹性恢复: 多维区间求交 + DP 组内单读分摊 + /dev/shm -> H2D -> All-to-All 转发 + global_token_offset 重算游标!
```

---

### 4. 可运行 Python 3 标准库仿真：14P 账本与 Young-Daly 寻优、不规则重分片与均衡去重、TorchFT 防脑裂状态机

下面的零依赖 Python 3 标准库脚本对万卡容错与分布式检查点的核心定量机制进行了端到端数值验证与断言自检：（1）核算 `70B` 混合精度检查点的 `980 GB` 构成（优化器占 `85.7%`），计算 `1024` 节点集群 `58.59 min` MTBF 下从同步保存（`8 min`）切换至异步快照（`15 s`）并按 Young-Daly 定律加密间隔后，算力总损耗从 `52.3%` 降至 `9.24%`；（2）复现 `ByteCheckpoint` 将 `(3, 2)` 张量的 `ZeRO` 一维不规则分片零通信分解为二维规则矩形块并逐元素精确还原、对比最低 Rank 去重（峰值 `1600 MB`）与 `Worst-Fit` 均衡去重（峰值 `512 MB`，降幅 `3.125x`），以及 `512 -> 256` 卡弹性缩容的全局词元游标重算；（3）严格按 `TorchFT` `src/lighthouse.rs` 与 `local_sgd.py` 验证快速法定人数、网络分区防脑裂拦截（`2 <= 4 // 2` 拒绝）、掉队超时重配与 `DiLoCo` 伪梯度同步更新：

```python
import math
from typing import Dict, List, Optional, Set, Tuple


def verify_byte_accounting_and_daly_interval() -> Dict[str, float]:
    """Verify BF16+FP32 AdamW checkpoint byte accounting and Young/Daly optimal interval."""
    # 70B model: BF16 weights (2P bytes) + FP32 master weights & m_t, v_t (12P bytes) = 14P bytes
    p_bil = 70.0
    weights_gb = 2.0 * p_bil
    optim_gb = 12.0 * p_bil
    total_gb = weights_gb + optim_gb
    optim_share = optim_gb / total_gb

    # Cluster MTBF: N = 1024 nodes, per-node hourly failure rate lambda = 1e-3
    n_nodes = 1024
    lam_per_hour = 1e-3
    mtbf_min = 60.0 / (n_nodes * lam_per_hour)  # 58.59375 min

    # Fixed interval T_ckpt = 30 min: synchronous T_save = 8 min vs async staging T_save = 0.25 min (15 s)
    t_ckpt = 30.0
    t_save_sync, t_save_async = 8.0, 0.25
    waste_sync_30 = (t_save_sync / t_ckpt) + (t_ckpt / (2.0 * mtbf_min))
    waste_async_30 = (t_save_async / t_ckpt) + (t_ckpt / (2.0 * mtbf_min))

    # Young/Daly optimal interval T* = sqrt(2 * T_save * T_MTBF) and minimum waste sqrt(2 * T_save / T_MTBF)
    t_opt_sync = math.sqrt(2.0 * t_save_sync * mtbf_min)
    waste_opt_sync = (t_save_sync / t_opt_sync) + (t_opt_sync / (2.0 * mtbf_min))
    t_opt_async = math.sqrt(2.0 * t_save_async * mtbf_min)
    waste_opt_async = (t_save_async / t_opt_async) + (t_opt_async / (2.0 * mtbf_min))

    return {
        "weights_gb": weights_gb,
        "optim_gb": optim_gb,
        "total_gb": total_gb,
        "optim_share": optim_share,
        "mtbf_min": mtbf_min,
        "waste_sync_30": waste_sync_30,
        "waste_async_30": waste_async_30,
        "t_opt_sync": t_opt_sync,
        "waste_opt_sync": waste_opt_sync,
        "t_opt_async": t_opt_async,
        "waste_opt_async": waste_opt_async,
    }


def verify_irregular_shard_dedup_and_dataloader() -> Dict[str, object]:
    """Verify ByteCheckpoint 1D-to-nD irregular decomposition, Worst-Fit dedup, and elastic cursor."""
    # 1. Irregular 1D ZeRO/FSDP slice [start, start+length) of a 2D tensor with global shape (rows, cols)=(3, 2)
    rows, cols = 3, 2

    def decompose_1d_slice_to_2d_boxes(start: int, length: int) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
        boxes: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        pos, rem = start, length
        while rem > 0:
            r, c = divmod(pos, cols)
            if c == 0 and rem >= cols:
                full_rows = rem // cols
                boxes.append(((r, 0), (full_rows, cols)))
                step = full_rows * cols
            else:
                row_take = min(rem, cols - c)
                boxes.append(((r, c), (1, row_take)))
                step = row_take
            pos += step
            rem -= step
        return boxes

    rank0_boxes = decompose_1d_slice_to_2d_boxes(0, 3)  # [((0,0),(1,2)), ((1,0),(1,1))]
    rank1_boxes = decompose_1d_slice_to_2d_boxes(3, 3)  # [((1,1),(1,1)), ((2,0),(1,2))]

    # Reconstruct 3x2 matrix from decomposed ShardMeta boxes to verify bitwise exactness
    full_vals = [[10 * r + c + 1 for c in range(cols)] for r in range(rows)]
    reconstructed = [[0 for _ in range(cols)] for _ in range(rows)]
    for (r0, c0), (dr, dc) in rank0_boxes + rank1_boxes:
        for dr_i in range(dr):
            for dc_i in range(dc):
                reconstructed[r0 + dr_i][c0 + dc_i] = full_vals[r0 + dr_i][c0 + dc_i]

    # 2. DCP / ByteCheckpoint Worst-Fit save-plan deduplication across 4 DP ranks
    # Replicated tensors (sizes in MB) shared across all 4 DP ranks
    rep_tensors = [("tok_emb", 512), ("layer0_w", 256), ("layer1_w", 256), ("lm_head", 512), ("norm_w", 64)]
    loads_lowest = [0, 0, 0, 0]
    loads_balanced = [0, 0, 0, 0]
    for _, sz in sorted(rep_tensors, key=lambda kv: -kv[1]):
        loads_lowest[0] += sz
        writer = min(range(4), key=lambda r: loads_balanced[r])
        loads_balanced[writer] += sz

    # 3. Elastic DataLoader global-token cursor resharding (512 ranks -> 256 ranks)
    global_token_offset = 8_388_608
    new_world_size = 256
    tokens_per_rank_step = 8_192  # seq_len=2048 * micro_batch=4
    tokens_per_step = tokens_per_rank_step * new_world_size  # 2,097,152
    steps_done = global_token_offset // tokens_per_step      # 4
    r0_start = steps_done * tokens_per_step + 0 * tokens_per_rank_step
    r255_start = steps_done * tokens_per_step + 255 * tokens_per_rank_step

    return {
        "rank0_box_count": len(rank0_boxes),
        "rank1_box_count": len(rank1_boxes),
        "exact_reconstruct": reconstructed == full_vals,
        "peak_lowest_mb": max(loads_lowest),
        "peak_balanced_mb": max(loads_balanced),
        "steps_done": steps_done,
        "r0_start": r0_start,
        "r255_start": r255_start,
    }


def verify_torchft_quorum_and_diloco() -> Dict[str, object]:
    """Verify TorchFT Lighthouse split-brain quorum state machine and DiLoCo outer pseudo-gradient."""
    def compute_quorum(
        prev_quorum: Optional[Set[str]],
        healthy_replicas: Set[str],
        participants: Dict[str, Tuple[int, float, bool]],  # id -> (step, joined_ms, shrink_only)
        now_ms: float,
        min_replicas: int = 2,
        join_timeout_ms: float = 60_000.0,
    ) -> Tuple[Optional[List[str]], str]:
        healthy_parts = {rid: info for rid, info in participants.items() if rid in healthy_replicas}
        shrink_only = any(info[2] for info in healthy_parts.values())
        cands = sorted(healthy_parts.keys())

        if prev_quorum is not None:
            if shrink_only:
                cands = [r for r in cands if r in prev_quorum]
            if all(r in healthy_parts for r in prev_quorum):
                return cands, "FAST_QUORUM"

        if len(healthy_parts) < min_replicas:
            return None, "BELOW_MIN_REPLICAS"
        # Anti-split-brain invariant from src/lighthouse.rs: healthy_participants.len() <= healthy_replicas.len() / 2
        if len(healthy_parts) <= len(healthy_replicas) // 2:
            return None, "SPLIT_BRAIN_GUARD"

        if len(healthy_parts) < len(healthy_replicas):
            first_joined = min(info[1] for info in healthy_parts.values())
            if (now_ms - first_joined) < join_timeout_ms:
                return None, "WAIT_STRAGGLERS"
        return cands, "VALID_RECONFIGURED_QUORUM"

    prev = {"rep0", "rep1", "rep2", "rep3"}
    # Case A: All 4 replicas healthy and participating -> Fast quorum
    q_fast, status_fast = compute_quorum(
        prev,
        {"rep0", "rep1", "rep2", "rep3"},
        {"rep0": (10, 0.0, False), "rep1": (10, 2.0, False), "rep2": (10, 3.0, False), "rep3": (10, 4.0, False)},
        now_ms=5.0,
    )
    # Case B: Partition where all 4 heartbeat, only 2 reach quorum RPC -> blocked by <= 4 // 2 split-brain guard!
    q_split, status_split = compute_quorum(
        prev,
        {"rep0", "rep1", "rep2", "rep3"},
        {"rep0": (10, 0.0, False), "rep1": (10, 2.0, False)},
        now_ms=70_000.0,
    )
    # Case C: rep3 heartbeat expired (3 alive), rep0 & rep1 joined, rep2 straggling -> waits before timeout, forms {rep0, rep1} after timeout
    _, status_wait = compute_quorum(
        prev,
        {"rep0", "rep1", "rep2"},
        {"rep0": (10, 100.0, False), "rep1": (10, 120.0, False)},
        now_ms=5_000.0,
    )
    q_healed, status_healed = compute_quorum(
        prev,
        {"rep0", "rep1", "rep2"},
        {"rep0": (10, 100.0, False), "rep1": (10, 120.0, False)},
        now_ms=61_000.0,
    )

    # DiLoCo pseudo-gradient sync across surviving quorum (rep0 at step 10, rep1 at step 10; joining rep4 at step 8 heals & zeroes grad)
    theta_global = [2.0, -1.0]
    theta_rep0_local = [1.7, -0.6]  # pseudo-grad = [0.3, -0.4]
    theta_rep1_local = [1.5, -0.8]  # pseudo-grad = [0.5, -0.2]
    # Healing replica contributes 0 to sum, normalized by participating active replicas (2)
    avg_pseudo_grad = [
        ((theta_global[i] - theta_rep0_local[i]) + (theta_global[i] - theta_rep1_local[i]) + 0.0) / 2.0
        for i in range(2)
    ]
    outer_lr = 0.5
    theta_next = [theta_global[i] - outer_lr * avg_pseudo_grad[i] for i in range(2)]

    return {
        "q_fast_len": len(q_fast or []),
        "status_fast": status_fast,
        "q_split": q_split,
        "status_split": status_split,
        "status_wait": status_wait,
        "q_healed": q_healed,
        "status_healed": status_healed,
        "avg_pseudo_grad": avg_pseudo_grad,
        "theta_next": theta_next,
    }


if __name__ == "__main__":
    daly = verify_byte_accounting_and_daly_interval()
    assert abs(daly["total_gb"] - 980.0) < 1e-9 and abs(daly["optim_share"] - 6.0 / 7.0) < 1e-12
    assert abs(daly["mtbf_min"] - 58.59375) < 1e-9
    assert daly["waste_sync_30"] > 0.52 and daly["waste_async_30"] < 0.27
    assert abs(daly["t_opt_async"] - math.sqrt(0.5 * 58.59375)) < 1e-12 and daly["waste_opt_async"] < 0.10

    ckpt = verify_irregular_shard_dedup_and_dataloader()
    assert ckpt["rank0_box_count"] == 2 and ckpt["rank1_box_count"] == 2 and ckpt["exact_reconstruct"] is True
    assert ckpt["peak_lowest_mb"] == 1600 and ckpt["peak_balanced_mb"] == 512
    assert ckpt["steps_done"] == 4 and ckpt["r0_start"] == 8_388_608 and ckpt["r255_start"] == 10_477_568

    ft = verify_torchft_quorum_and_diloco()
    assert ft["status_fast"] == "FAST_QUORUM" and ft["q_fast_len"] == 4
    assert ft["q_split"] is None and ft["status_split"] == "SPLIT_BRAIN_GUARD"
    assert ft["status_wait"] == "WAIT_STRAGGLERS" and ft["q_healed"] == ["rep0", "rep1"]
    assert abs(ft["avg_pseudo_grad"][0] - 0.4) < 1e-12 and abs(ft["theta_next"][0] - 1.8) < 1e-12

    print(
        f"[Byte Accounting & Young/Daly] 70B_ckpt={daly['total_gb']:.0f}GB (optim_share={daly['optim_share']*100:.1f}%), "
        f"MTBF={daly['mtbf_min']:.2f}min; waste@30m(sync/async)={daly['waste_sync_30']*100:.1f}%/{daly['waste_async_30']*100:.1f}%, "
        f"opt_async(T*={daly['t_opt_async']:.2f}min, waste={daly['waste_opt_async']*100:.2f}%)"
    )
    print(
        f"[Resharding & Dedup] irregular_boxes=({ckpt['rank0_box_count']},{ckpt['rank1_box_count']}) exact={ckpt['exact_reconstruct']}, "
        f"dedup_peak(lowest/worst_fit)={ckpt['peak_lowest_mb']}MB/{ckpt['peak_balanced_mb']}MB; "
        f"elastic_cursor(steps={ckpt['steps_done']}, r0={ckpt['r0_start']}, r255={ckpt['r255_start']})"
    )
    print(
        f"[TorchFT Quorum & DiLoCo] fast={ft['status_fast']}({ft['q_fast_len']}), partition={ft['status_split']}, "
        f"straggler={ft['status_wait']}->{ft['status_healed']}({len(ft['q_healed'])}); "
        f"pseudo_grad={ft['avg_pseudo_grad']}, theta_next={ft['theta_next']}"
    )
```

运行输出：

```text
[Byte Accounting & Young/Daly] 70B_ckpt=980GB (optim_share=85.7%), MTBF=58.59min; waste@30m(sync/async)=52.3%/26.4%, opt_async(T*=5.41min, waste=9.24%)
[Resharding & Dedup] irregular_boxes=(2,2) exact=True, dedup_peak(lowest/worst_fit)=1600MB/512MB; elastic_cursor(steps=4, r0=8388608, r255=10477568)
[TorchFT Quorum & DiLoCo] fast=FAST_QUORUM(4), partition=SPLIT_BRAIN_GUARD, straggler=WAIT_STRAGGLERS->VALID_RECONFIGURED_QUORUM(2); pseudo_grad=[0.4, -0.3], theta_next=[1.8, -0.85]
```

## 延伸 / 追问

**追问 1：为什么在高频异步检查点之上，工业界（如 SOSP 2023 `Gemini` 与 `PyTorch DCP InMemoryWriter`）还会引入“跨节点 CPU 内存检查点（In-Memory Inter-Node Checkpointing）”？当整台宿主机掉电时如何避免内存快照丢失？**

即便异步落盘将单次 GPU 阻塞压缩到数秒，后台将近 TB 级状态上传至共享文件系统（HDFS / Lustre）仍受网络与存储聚合带宽制约（通常需数十秒至数分钟），限制了检查点无法做到“每步一存”，且从远端磁盘拉取恢复仍需数分钟。`Gemini`（Wang et al., SOSP 2023）利用集群节点本地充裕的 TB 级 CPU DRAM 与空闲网卡带宽，将分片不仅拷入本机锁页内存，还通过分组环状拓扑在训练计算间隙交错备份一份副本到**不同机架的对等宿主机 CPU 内存中**。当单块 GPU 报错或单机整机宕机重启时，替换节点可直接从健康邻居的 CPU DRAM 毫秒/秒级拉回上一迭代状态（实现接近单步粒度的回滚），而远端持久化存储仅作为防机房级断电与提供下游评测/对齐读取的低频冷备底座。

**追问 2：在万卡集群同时进入检查点同步、作业启停或全局屏障时，除了网络与存储压力，数据中心供电侧会发生什么反直觉物理风险（见 `Llama-3-405B` 技术报告）？工程上如何缓解？**

`Llama 3` 论文（§3.3.2）披露了一个只有万卡同跑才会暴露的机房级物理耦合隐患：**数十兆瓦（MW）级瞬态功率阶跃（Power Swings）**！当 $16,384$ 张满载运行 Tensor Core 的 H100（单卡 $700\text{ W}$）在同一毫秒内因等待集合通信超时、同步检查点落盘或集体启停而同时从满载跌回空闲（或瞬间同时拉满算力）时，整座数据中心电网会承受高达数十兆瓦的瞬时负载跌落或冲击，极端情况下会触发变压器/UPS 过压欠压保护跳闸！工程缓解手段包括：① 用全异步无全局屏障的 `D2H` 检查点替代同步停顿，避免全卡同时空转；② 在作业冷启动与大规模重配恢复时引入分批次错峰预热斜坡（Staggered Ramp-up）或在空转等待期投喂轻量级保载哑算子（Dummy Spin Kernel）平滑功率曲线。

**追问 3：当训练采用纯 3D 并行且没有跨副本冗余（即 `DP = 1`，全集群所有卡共同组成单一巨型流水线 + 张量并行实例）时，`TorchFT` 的副本剔除策略为什么不能直接生效？此时有哪些免重启弹性方案？**

`TorchFT` 的 `Fault-Tolerant DDP / HSDP` 与 `DiLoCo` 本质上依赖**权重副本冗余维度**——至少保留 `min_replicas >= 1` 个完整模型副本组（每个副本组内部可任意切分 `FSDP × TP × PP`），因此某个副本组掉卡时可将其整体隔离并从存活副本组热拷贝恢复。若全局 `DP = 1`（无完整副本冗余），任意单个流水线 Stage 掉卡都会导致前向/反向链路断裂。此时若追求免全量重启，学术与工业界主要有两条路线：一是 **SOSP 2023 `Oobleck`（`arXiv:2309.08125`）** 预先生成多种不同 Stage 长度的异构流水线模板（Pipeline Templates），掉卡后利用健康节点上分散冗余的层状态即时重拼出异构流水线继续运行；二是 **OSDI 2024 `ReCycle`** 在存在微批次气泡与部分 DP 冗余时，将故障节点负责的微批次动态重路由给同层存活对等节点的流水线空闲气泡期代算，从而在不停止全局训练的前提下掩盖单机故障。

## 常见误区

- **误区一：认为只要 `model.load_state_dict()` 成功加载且训练不报错，检查点恢复就是正确的；或者认为 `70B` 模型的检查点只有约 `140 GB`**。只加载模型权重而重建 `AdamW` 与学习率调度器会导致动量清零与学习率重入 Warmup，引发数百步隐性 Loss 突跳退化；在混合精度训练中，`FP32` 主权重与一二阶动量占 `12P`（`840 GB`），达总体积 `980 GB` 的 `85.7%`，且还必须同步恢复每卡 RNG 状态与考虑预取队列的 `StatefulDataLoader` 游标。
- **误区二：认为异步检查点（`async_save`）只要起一个 Python 后台线程直接把 GPU 张量或 `state_dict` 引用写盘就行，且自定义 `DCP StorageReader` 调了 `commit_tensor` 就算加载成功**。首先，`optimizer.step()` 会原位修改参数和动量，后台写盘前必须先在阻塞窗口内深拷贝至不可变的 CPU 锁页内存快照（切片视图还须先 `clone()` 防底层整块存储写放大），并用独立子进程（`PROCESS`）规避 Python `GIL` 争抢；其次，`PyTorch DefaultLoadPlanner.commit_tensor` 默认是空操作 `pass`，自定义 Reader 必须显式执行 `target.copy_(narrowed_tensor)` 才能真正写回模型参数。
- **误区三：认为 `NCCL Watchdog Timeout` 报错日志最先打印在哪台机器，哪台机器就是硬件故障源；或者认为给 `BF16` 线性层加上浮点校验和（ABFT）就能零误报抓出所有静默数据损坏（SDC）**。真正卡死的故障 GPU 往往连超时日志都写不出，反而是健康等待方密集报错，需在 3D 拓扑上取“无日志静默差集”结合 `Flight Recorder` 定位；而传统 ABFT 基于 `FP32` 舍入界推导，直接用于 7 位尾数的 `BF16` 会产生大量健康节点误报，且真实硬件稀疏 SDC 常低于矩阵无穷范数误差阈值，需靠确定性金丝雀算子对拍与梯度/Loss 离群监控联合防御。

## 参考

- [prakashkagitha/llm-stack-book — `content/03-pretraining/12-checkpointing-fault-tolerance.md`（Pinned Commit `d8ba801f`）](https://github.com/prakashkagitha/llm-stack-book/blob/d8ba801fa50c4386d1476fd1b516b1bd42c310ab/content/03-pretraining/12-checkpointing-fault-tolerance.md) 与 [tianyi-zhang-02/cooking-agi — `06-systems/distributed-training.md`（Pinned Commit `d99372e6`）](https://github.com/tianyi-zhang-02/cooking-agi/blob/d99372e60bdd32ee8c6f75651e0ecd6d1e509720/06-systems/distributed-training.md)（公开面试题与复习线索来源：涵盖 $14P$ 字节账本、静默优化器失配、Young/Daly 最优周期、多 Worker 游标失效与跨拓扑全局词元重算；核实日期：2027-01-01）
- [Wan et al., *ByteCheckpoint: A Unified Checkpointing System for Large Foundation Model Development* (USENIX NSDI 2025, arXiv:2407.20143)](https://arxiv.org/abs/2407.20143) 与 [ByteDance-Seed/ByteCheckpoint — `store_engine.py`, `default_planner.py` & `common.py`（Pinned Commit `6f00167c`）](https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/store_engine.py)
- [PyTorch Distributed Checkpoint (DCP) — `state_dict_saver.py` & `_dedup_save_plans.py`（Pinned Commit `66027687`）](https://github.com/pytorch/pytorch/blob/66027687e4dca0f9ffa2a21e05f0ce249107aa18/torch/distributed/checkpoint/state_dict_saver.py)
- [Jiang et al., *MegaScale: Scaling Large Language Model Training to More Than 10,000 GPUs* (USENIX NSDI 2024, arXiv:2402.15627)](https://arxiv.org/abs/2402.15627) 与 [Grattafiori et al., *The Llama 3 Herd of Models* (arXiv:2407.21783, §3.3 Infrastructure, Scaling & Efficiency)](https://arxiv.org/abs/2407.21783)
- [Meta PyTorch TorchFT — `src/lighthouse.rs`, `torchft/manager.py` & `torchft/local_sgd.py`（Pinned Commit `85fbd2f1`）](https://github.com/meta-pytorch/torchft/blob/85fbd2f17be44c399127139b369a726af5347f70/src/lighthouse.rs) 与 [Ma et al., *Understanding Silent Data Corruption in LLM Training* (arXiv:2502.12340)](https://arxiv.org/abs/2502.12340)
