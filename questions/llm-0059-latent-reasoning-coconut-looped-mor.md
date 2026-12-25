---
id: llm-0059
title: 隐空间连续思维链与循环深度推理模型（Coconut 连续思维叠加、Huginn / Ouro 循环语言模型与 Mixture-of-Recursions 动态递归路由）是如何突破词元空间冗余、参数-深度强绑定与逐圈 KV 膨胀瓶颈的？
category: llm
tags: [latent-reasoning, coconut, looped-transformer, recurrent-depth, mixture-of-recursions, adaptive-compute]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型推理架构复习题库（tianyi-zhang-02/cooking-agi Looped Transformer 与自适应深度专题）扩展改编；Coconut（arXiv:2412.06769）、Huginn（arXiv:2502.05171）、Mixture-of-Recursions（NeurIPS 2025 arXiv:2507.10524）、Ouro（arXiv:2510.25741）及官方源码核实（见参考）
status: published
updated: 2026-12-26
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-26
    updated: 2026-12-26
---

## 问题

主流推理大模型（如 OpenAI o1、DeepSeek-R1）依赖在**离散词元空间（Discrete Token Space）**拉长思维链（CoT）来扩展测试时计算（Test-Time Compute），但在系统与建模层面遭遇三大结构性痛点：一是离散 argmax/采样迫使模型在每一步过早坍缩到单一路径，且大量连接词仅服务于语法流畅度而非核心逻辑规划；二是标准 Transformer 的**参数规模与串行计算深度严格 $1:1$ 绑定**（$L$ 层独立权重至多执行 $L$ 步串行变换），无法在不成倍膨胀模型体积的前提下按需加深单位置内部演算；三是当引入跨层参数共享的循环深度架构时，若所有词元在每一圈都独立缓存键值状态并参与二次方注意力计算，会引发严重的**逐圈 KV Cache 内存膨胀与“伪早退（只选浅层状态却不省算力）”陷阱**。围绕从 **隐空间连续思维链（Coconut）$\to$ 循环深度预训练语言模型（Huginn 与 Ouro）$\to$ 词元级动态递归路由（Mixture-of-Recursions, MoR）** 的演进脉络，请深入回答以下三个递进问题：

1. **为什么将词元空间思维链迁移到连续隐状态（`Coconut`）能够涌现出类似广度优先搜索（BFS）的多分支并行探索能力？其跨阶段课程替换训练与 KV Cache 多趟前向是如何在源码层面闭环的？** 请对比离散解码坍缩与连续向量叠加态（Superposition）在树状回溯规划任务（如 ProsQA）上的本质差异，结合 `facebookresearch/coconut` 源码解析 `<bot>` / `<latent>` / `<eot>` 的 $k \times c$ 阶段递进替换（含阶段混合防遗忘概率 $p=0.3$ 与切换阶段重置优化器动量）、利用 `past_key_values` 在 $n+1$ 趟串行前向中避免重复计算及批次内左填充对齐首个 `<latent>` 位置的工程细节。
2. **循环深度语言模型（`Huginn` 与 `Ouro`）是如何在解耦“参数量与计算深度”的同时解决深度反传爆炸与早退坍缩的？为什么说“参数共享循环增加的是知识操纵能力而非参数知识容量”？** 请剖析 `Huginn` 的 `Prelude-Core-Coda`（`2+4+2`）三段式拓扑、每圈拼接原始输入嵌入 `adapter(concat([x, e]))`（Input Injection）以及对数正态-泊松采样（期望 $32$ 圈、仅对末尾 $k=8$ 圈开启梯度反传）的无梯度预热机制；推导 `Ouro` 的截断生存退出分布 $p_t = \lambda_t \prod_{j<t}(1-\lambda_j)$、第一阶段均匀先验熵正则目标与第二阶段基于真实单步损失下降量 $I_i^{(t)} = \max(0, \mathcal{L}_{i,\text{stop}}^{(t-1)} - \mathcal{L}_{i,\text{stop}}^{(t)})$ 的自适应门控 BCE 训练及推理期 `Q-exit` 累积阈值准则，并澄清公开参考实现中“选择浅层输出 vs 真正跳过算子执行”的工程鸿沟。
3. **在循环架构推理与预训练中，为什么完整 KV Cache 会随循环圈数线性膨胀，而跨圈盲目共享 KV 又会导致精度崩塌？`Mixture-of-Recursions (MoR)` 是如何通过动态词元级递归路由与缓存协同同时砍掉参数、FLOPs 与访存流量的？** 请精确核算 `Huginn`（`2+4+2` 转 $R$ 圈）与 `Ouro`（$L$ 层全栈转 $T$ 圈）的逐词元 KV 显存账本，对比 MoR 中 `Expert-Choice` 路由（跨位置 Top-$k$ 带来的未来信息因果泄漏及 `BCE` 辅助损失消解）与 `Token-Choice` 路由（无泄漏但需负载均衡约束）的优劣，并解释**按圈选择性缓存（Recursion-wise KV Caching）**与**首圈递归 KV 共享（Recursive KV Sharing）**为何在两类路由下呈现截然相反的精度表现。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-26

**现代隐空间推理与循环深度架构突破“词元采样过早坍缩、深度-参数强耦合与逐圈 KV 膨胀”三大瓶颈的核心工程路线，是将测试时计算从单一的外显词元自回归轴（Horizontal Token Axis）拓展至连续隐藏状态反馈与共享权重递归轴（Vertical Latent Depth Axis）：（1）在水平连续反馈层（`Coconut`），摒弃将中间推理步投影回词表做离散采样的瓶颈，直接把上一位置最后一层隐藏状态 $\mathbf{h}_{t-1}^{(L)}$ 原样回填为下一 `<latent>` 槽位的输入嵌入；由于连续向量空间天然允许多个候选推理分支的线性叠加（Superposition），模型无需在局部证据不足时盲目赌单一路线，而是涌现出隐式价值引导的广度优先搜索（BFS），配合类 iCoT 多阶段课程（第 $k$ 阶段用 $k \times c$ 个连续思维渐进替换前 $k$ 个语言步骤、重置优化器状态并以 $p=0.3$ 混入旧阶段防遗忘）与左填充对齐的 $n+1$ 趟 KV Cache 增量前向完成可微端到端训练；（2）在垂直循环深度预训练层（`Huginn` 与 `Ouro`），通过重复迭代同一组共享 Transformer 层将计算深度从参数量中彻底解耦——`Huginn` 以 `2+4+2` 三段式结构配合每圈 `Adapter` 重新注入输入表示 `e` 防止深层循环状态遗忘初值，并用对数正态-泊松随机圈数采样结合末尾 $k=8$ 圈截断反传突破显存墙；`Ouro` 在 7.7T 词元预训练中引入截断生存退出分布 $p_\phi(t|x)$，第一阶段施加均匀先验熵正则 $-\beta H(p_\phi)$ 阻止门控坍缩至最大圈数，第二阶段冻结骨干并以相邻圈分离梯度的真实损失改善量 $I_i^{(t)}$ 构造软标签精调退出门，但须严格区分推理时的 `Q-exit` 输出层选择与真正跳过后续算子计算的引擎级调度，且受控合成传记实验（Capo/Mano）证实循环不增加约 $2\text{ bits/param}$ 的参数事实存储上限，而是显著增强多跳知识操纵能力；（3）在词元级动态计算与缓存协同层（`Mixture-of-Recursions`），采用 `Middle-Cycle` 共享策略与轻量级路由器为每个词元动态分配递归圈数，针对 `Expert-Choice` 跨位置选 Top-$k$ 破坏自回归因果性的难题引入直接作用于主路由器的 `BCE` 二分类辅助损失，并区分“仅缓存存活词元且注意力缩减至 $k_r \times k_r$ 的 `Recursion-wise Caching`”与“复用首圈全量键值将递归 KV 显存压至 $1/N_r$ 的 `Recursive KV Sharing`”，实现参数效率、计算稀疏与访存带宽的帕累托最优。**

在展开数学推导与源码核验前，建议结合题库内已有题目串联完整知识图谱：关于传统词元空间 CoT、Self-Consistency 与 Think Tool 的基础边界，请参阅 [llm-0013](llm-0013-in-context-reasoning-strategies.md)；关于过程奖励模型（PRM）与测试时扩展搜索（DVTS / Implicit PRM），请参阅 [llm-0052](llm-0052-prm-test-time-scaling-dvts-pure-prime.md)；关于标准自回归预填充/解码阶段的 KV Cache 显存与带宽原理，请参阅 [llm-0018](llm-0018-kv-cache-prefill-decode.md)；关于特征层自回归（EAGLE）与掩码扩散并行解码（Block Diffusion）的异构推理范式，请参阅 [llm-0037](llm-0037-mtp-medusa-eagle-tree-speculative.md) 与 [llm-0032](llm-0032-diffusion-llm-masked-block-kv-cache.md)。

---

### 1. Coconut：连续隐状态叠加态 BFS 与多阶段课程替换机制

#### 1.1 为什么离散语言空间未必是复杂逻辑规划的最优媒介？

在显式思维链（Language CoT）中，每生成一个词元 $x_t \sim p_\theta(\cdot \mid x_{<t})$，高维连续隐藏状态 $\mathbf{h}_{t-1}^{(L)} \in \mathbb{R}^d$ 都会被强制通过 `lm_head` 投影并坍缩为一个离散词表索引（one-hot 瓶颈）。Hao et al.（*Coconut: Chain of Continuous Thought*, `arXiv:2412.06769` §1–§5）指出这带来双重效率与规划损耗：
- **信息带宽不对等与语法税**：自然语言推理链中绝大多数词元（如冠词、连接词、复述句式）仅用于维持人类可读的语法连贯性，消耗了昂贵的串行解码步却几乎不包含分支决策信息；而真正决定成败的少数关键规划词元，却要求模型在单步内完成超越当前深度的复杂前瞻；
- **过早贪心承诺 vs 连续叠加态 BFS**：面对多分支图搜索或有向无环图逻辑推理（如 `ProsQA`），离散 CoT 一旦在第 $1$ 步选中某条看似合理实则通向死胡同的节点 $v_1$，后续要么彻底失败，要么必须耗费大量词元显式回溯。相反，**Coconut** 在进入隐推理区间（由特殊标记 `<bot>` 与 `<eot>` 包裹）后，关闭词表解码，直接将位置 $t-1$ 最后一层隐藏状态向量原样复制为位置 $t$ 的输入嵌入：
  $$\mathbf{e}_t = \mathbf{h}_{t-1}^{(L)} \in \mathbb{R}^d$$
  由于 $d$ 维实数空间具备线性可加性，单个连续思维向量可以表示为多个候选后继前沿节点表示的加权叠加 $\mathbf{h}_1 \approx \sum_{v \in \mathcal{F}_1} \alpha_v \boldsymbol{\phi}(v)$。对隐藏状态做词表投影探针分析表明：第 1 步连续思维同时维持多个高潜力子节点的概率分布（充当**隐式价值函数**），第 2 步变换矩阵在同一前向内并行推进幸存分支并自动衰减死胡同分量，从而在不写任何外部树搜索代码的前提下涌现出类似**启发式广度优先搜索（BFS）**的推理动力学（在 `ProsQA` 上以约 $1/3$ 生成词元将准确率从标准 CoT 的 $77.5\%$ 提升至 $97.0\%$）。

#### 1.2 多阶段课程替换与 $n+1$ 趟 KV Cache 对齐前向（核实自 `facebookresearch/coconut`）

如果直接把中间语言步骤全部删光、仅用最终答案交叉熵从零训练 $k$ 个连续思维（`w/o curriculum` 消融），梯度穿过多次连续自回归反馈极易迷失目标，准确率甚至跌回 `No-CoT` 水平。核对官方实现 `coconut.py` 与 `dataset.py`（Commit `27273cb8`），其训练与批次调度包含四项严密设计：
1. **$k \times c$ 渐进式内化课程与防遗忘混采**：第 $0$ 阶段在完整语言 CoT 上训练；第 $k \ge 1$ 阶段将思维链开头的**前 $k$ 个语言推理步**替换为 `<bot>` + $k \times c$ 个 `<latent>` 占位符 + `<eot>`（数学任务如 GSM8K 默认 $c=2$，逻辑任务默认 $c=1$；若某样本总步数 $<k$ 则移除全部剩余语言步），交叉熵损失**仅对 `<eot>` 之后的剩余语言步与最终答案计算**（前面问题区与 `<bot>...<eot>` 的 `labels` 全部置为 `-100`）。每次阶段切换时**显式重置 AdamW 优化器状态**（`reset_optimizer: True`）以避免旧阶段动量冲击新课程目标；同时在 `get_cot_latent_dataset` 中以 `uniform_prob`（论文最优 $p=0.3$）随机混采样其他阶段编号，防止模型遗忘早期阶段建立的逐步规划对齐；
2. **$n+1$ 趟串行增量前向与左填充缓存对齐**：由于第 $m$ 个 `<latent>` 的输入嵌入严格依赖前一个位置的前向输出隐藏状态 $\mathbf{h}_{\text{idx}-1}^{(L)}$，即使在训练期也无法像普通 Teacher Forcing 那样单趟并行算完！若批次内最大潜思维数为 $n = \text{max\_n\_latents}$，`Coconut.forward` 执行 **$n + 1$ 趟子区间前向**：第 $0$ 趟计算 `[0, earliest_latent)` 前缀并缓存 `kv_cache`；随后每趟仅传入长度为 $1$ 的当前潜思维槽位（复用 `past_key_values` 避免前缀重复计算，并用 `token_idx - 1 - hidden_states_offset` 精确定位上一位置输出状态写回下一个 `inputs_embeds`）；最后第 $n+1$ 趟一次性并行算完 `<eot>` 后的全部文本后缀求损失。为了最大化批次内前缀 KV Cache 复用，`MyCollator` 专门统计每条样本首个 `<latent>` 的下标并在**序列左侧补齐 `pad_token`**（同步偏移 `position_ids` 与 `attention_mask`），使整个 Batch 的首个 `<latent>` 严格对齐在同一列！

---

### 2. 循环深度语言模型（Huginn 与 Ouro）：解耦参数与深度的训练及门控体系

#### 2.1 Huginn（3.5B）：三段式拓扑、Input Injection 与对数正态截断反传

Coconut 仍在序列长度方向追加 `<latent>` 槽位（每多一步潜思维多占一列位置与 KV），而以 **Huginn**（Geiping et al., `arXiv:2502.05171`；核实自 `seal-rg/recurrent-pretraining` `recpre/raven_modeling_minimal.py`，Commit `1ea7220e`）为代表的循环深度模型（Recurrent-Depth LM）则在**不增加任何序列词元**的前提下，沿深度方向反复迭代共享层块：
- **`Prelude-Core-Coda`（`2+4+2`）与每圈输入注入（Input Injection）**：前 2 层非循环 `prelude` 将词元嵌入编码为稳定的输入表征 $\mathbf{e} \in \mathbb{R}^{S \times d}$；初始潜状态 $\mathbf{s}_0$ 从截断正态分布随机采样（推理期亦可确定性置零）；在中间 4 层共享 `core_block` 的第 $r$ 圈入口处，并非只传入上一圈状态 $\mathbf{s}_{r-1}$，而是通过线性适配器融合原始输入表征：
  $$\tilde{\mathbf{s}}_r = \operatorname{Adapter}\big(\operatorname{Concat}[\mathbf{s}_{r-1},\, \mathbf{e}]\big) \in \mathbb{R}^{S \times d}, \qquad \mathbf{s}_r = \operatorname{CoreBlock}^{(4)}(\tilde{\mathbf{s}}_r)$$
  每一层内部采用带前后双归一化的 `SandwichBlock`（4 个 `RMSNorm` 包裹 Attention 与 GatedMLP 残差）压制多圈迭代幅值漂移，最后经 2 层 `coda` 与 `lm_head` 输出词表分布。输入注入保证了无论循环 16 圈还是 64 圈，网络始终拥有直达锚点 $\mathbf{e}$ 的捷径，不必耗费宝贵的隐藏状态通道去死记原始输入；
- **对数正态-泊松随机深度与无梯度预热截断 BPTT**：若训练固定转 $32$ 圈，模型极易过拟合特定圈数而丧失测试时深度外推能力，且保存 $32 \times 4 = 128$ 层激活值会撑爆显存。`RavenForCausalLM.randomized_iteration_sampler` 先用方差修正均值 $\mu = \ln(\bar{r}) - \frac{1}{2}\sigma^2$（$\bar{r}=32, \sigma=0.5$，保证对数正态均值严格等于 $\exp(\mu + \sigma^2/2) = 32$）采样泊松率 $\tau \sim \operatorname{LogNormal}(\mu, \sigma^2)$，再采样总圈数 $p \sim \operatorname{Poisson}(\tau) + 1$；随后拆分为前 $n = \max(p - s, 0)$ 圈在 **`torch.no_grad()` 下前向演进至不动点邻域**，仅对最后 $k = \min(s, p)$ 圈（默认 `mean_backprop_depth` $s=8$）保留激活图反传梯度。虽然截断早圈反传是有偏梯度近似，但它将激活显存封顶在固定 $8$ 圈常数，支撑模型在 800B 词元上稳定扩展至单词元等效数十层推理深度。

#### 2.2 Ouro（1.4B / 2.6B）：两阶段熵正则自适应门控、Q-Exit 与知识容量边界

**Ouro**（Zhu et al., `arXiv:2510.25741`；核实自 `modeling_ouro.py`）将循环层栈直接推向 **7.7T 词元**大规模预训练（1.4B 为 $24$ 层 $\times 4$ 圈，首个 3T 共同阶段曾跑 $8$ 圈后因训练稳定性收敛至 $4$ 圈），并系统解决了自适应早退（Early Exit）的两大顽疾：
1. **截断生存退出分布与两阶段门控训练**：设第 $t \in \{1, \dots, T_{\max}\}$ 圈末尾门控网络输出的瞬时条件停止概率为 $\lambda_t(x) = \sigma(\operatorname{Linear}(\mathbf{h}_t))$，则恰在第 $t$ 圈退出的边缘概率遵循生存乘积且**最后一步强制吸收全部剩余概率质量**（确保 $\sum_{t=1}^{T_{\max}} p_\phi(t|x) \equiv 1$）：
   $$p_\phi(t \mid x) = \begin{cases} \lambda_t(x) \prod_{j=1}^{t-1} \big(1 - \lambda_j(x)\big), & 1 \le t < T_{\max} \\ \prod_{j=1}^{T_{\max}-1} \big(1 - \lambda_j(x)\big), & t = T_{\max} \end{cases}$$
   - **Stage I（联合预训练 + 均匀先验熵正则）**：由于深圈状态算力更足、交叉熵损失 $\mathcal{L}^{(t)}$ 天然低于浅圈，无约束联合训练会形成“门控越倾向深圈 $\to$ 浅圈拿不到梯度更差 $\to$ 概率质量 100% 坍缩到 $T_{\max}$”的正反馈死锁；反之 PonderNet 式的几何先验又人为强加了全局偏浅偏好。Ouro 优化期望损失减香农熵：
     $$\mathcal{L}_{\text{Stage I}} = \sum_{t=1}^{T_{\max}} p_\phi(t \mid x)\,\mathcal{L}^{(t)} - \beta\, H\big(p_\phi(\cdot \mid x)\big)$$
     因 $\operatorname{KL}(p_\phi \| \operatorname{Uniform}(T_{\max})) = -H(p_\phi) + \ln T_{\max}$，负熵项等价于向均匀先验拉近的 KL 正则，保证所有深度在预训练期得到充分探索；
   - **Stage II（冻结骨干 + 真实边际收益软标签精调）**：冻结全部 Transformer 参数，对每个位置 $i$ 计算带梯度截断（`detach`）的相邻圈真实损失下降量 $I_i^{(t)} = \max\big(0,\, \mathcal{L}_{i,\text{stop}}^{(t-1)} - \mathcal{L}_{i,\text{stop}}^{(t)}\big)$，构造理想继续计算软标签 $w_i^{(t)} = \sigma\big(k \cdot (I_i^{(t)} - \gamma)\big)$（论文设斜率 $k=50.0$、改善阈值 $\gamma=0.005$），用二元交叉熵督导继续概率 $1 - \lambda_i^{(t)}$ 拟合 $w_i^{(t)}$——只有额外转一圈真能带来超过 $\gamma$ 的损失下降时才继续循环！
2. **推理期 `Q-Exit` 准则 vs 引擎级真实省算力陷阱**：推理时不采用高方差随机采样，而是取累积退出概率首次达到阈值 $q$ 的最小步数 $t^* = \min\{t : \sum_{j=1}^t p_\phi(j|x) \ge q\}$（注意不是拿单步 $\lambda_t$ 与 $q$ 比较，也不是期望步数 $\mathbb{E}[t]$）。**源码级关键警示**：在公开 Hugging Face 快照 `modeling_ouro.py`（第 672–865 行）中，`OuroModel.forward` 先跑满全部 `for current_ut in range(self.total_ut_steps)` 循环收集 `hidden_states_list`，随后 `OuroForCausalLM` 再按 `cumulative_probs >= exit_threshold` 用 `torch.gather` 挑出对应圈状态过 `lm_head`！这意味着**仅打开 `exit_threshold` 只改变了输出状态选择（及省掉部分词表投影），并未自动减少骨干层 FLOPs**；必须在专用推理引擎（如 Continuous Depth Batching 或 MoR token gather）中真正将已退出词元移出后续圈算子并妥善处理跨位置 KV 依赖，账面早退才能转化为实际吞吐收益。
3. **参数知识容量（Capo）vs 知识操纵（Mano）的实证分野**：Ouro §6 在 1M–40M 规模合成人物传记库 `bioS(N)` 上精确测算参数记忆比特数发现，同参数量下循环 4 圈与不循环 1 圈的模型参数存储上限几乎完全重合（均稳定在约 **$2\text{ bits/parameter}$** 附近，注意这是受控合成传记实验观测值而非普适容量定理）；但在多跳关系组合与模算术推理（Mano）上，循环模型以 $1/3 \sim 1/5$ 参数量大幅反超同规模稠密模型——**循环复用的计算深度无法凭空编造未存入权重的事实，却能将已存储或上下文给定的原子事实进行多步非线性组合推演**。

---

### 3. 循环模型 KV Cache 膨胀账本与 Mixture-of-Recursions (MoR) 动态递归路由

#### 3.1 为什么权重共享不能自动共享 KV Cache？完整缓存账本怎么算？

许多候选人误以为“既然第 1 圈和第 4 圈用的是同一套 $W_K, W_V$ 矩阵，KV Cache 自然只需要存一份”。事实上，尽管投影矩阵相同，**每一圈送入投影层的隐藏状态 $\mathbf{h}^{(r)} \neq \mathbf{h}^{(1)}$ 已经发生了非线性演化**，对应的键值向量 $\mathbf{K}^{(r)} = \mathbf{h}^{(r)} W_K$ 各不相同！若要严格等价于训练计算图，KV Cache 必须按 **`(圈数 r, 层号 l)` 二元组**独立开辟槽位（如 `Ouro` 的 `UniversalTransformerCache` 预留 `max_cache_size = num_hidden_layers * total_ut_steps`）：
- **全栈循环账本（以 `Ouro-1.4B` 为例）**：$L=24$ 层全部参与 $T=4$ 圈循环，设 KV 投影总宽度 $d_{kv}=2048$、精度 `BF16`（$2\text{ B}$），则每词元 KV 字节数为 $2 \times 24 \times 4 \times 2048 \times 2 = 786{,}432\text{ B} = \mathbf{768\text{ KiB/token}}$；单条 `4096` 词元序列光 KV Cache 就高达 **$3.0\text{ GiB}$**（是同层数单遍模型的 $4$ 倍）！
- **三段式部分循环账本（以 `Huginn` `2+4+2` 结构为例）**：首尾各 $2$ 层非循环 `prelude` / `coda` 仅执行一次，只有中间 $4$ 层随圈数 $R$ 重复。因此完整逐圈缓存所需层槽位数为 $2 + 4R + 2 = 4R + 4$：当从 $R=1$（共 $8$ 槽）扩至 $R=4$（共 $20$ 槽）时，KV Cache 增长倍数为 **$20 / 8 = 2.5\times$**（而非粗略直觉的 $4\times$）。若在已训好的多圈模型上事后免训练强行跨圈单槽覆盖共享 KV，隐藏状态分布失配往往引发长推理链崩溃（例如相关评测在 GSM8K-CoT 上观察到 `Ouro-1.4B` 免训练全共享基线从 $78.09\%$ 骤降至 $0.23\%$，即便保留首圈独立、后续圈共享也有明显回落）。

#### 3.2 Mixture-of-Recursions（NeurIPS 2025）：词元级路由、因果消解与双模式缓存

为了在单一预训练框架内**同时削减参数量、冗余 FLOPs 与 KV 访存流量**，Bae et al.（*Mixture-of-Recursions*, NeurIPS 2025 `arXiv:2507.10524`；核实自 `raymin0223/mixture_of_recursions` `expert_choice_router.py`、`token_choice_router.py` 与 `cache_utils.py`，Commit `82c97f29`）采用实证最优的 **`Middle-Cycle` 参数共享**（保留首尾独立层，中间层块循环 $N_r$ 次，在同算力下验证集困惑度显著优于全栈 `Cycle` 与逐层重复 `Sequence`），并在递归入口处引入两套路由与两套缓存的组合设计：

1. **Expert-Choice（专家/深度选词元）vs Token-Choice（词元选深度）路由**：
   - **Expert-Choice 的层级过滤与因果泄漏修复**：将每个递归步 $r \in \{1, \dots, N_r\}$ 视为一个专家，设定单调递减容量比（如 $N_r=3$ 时容量依次为 $[1,\, 2/3,\, 1/3]$），第 $r$ 圈仅从**上一圈存活词元**中挑出路由打分最高的 $k_r$ 个词元通过 `torch.gather` 打包送入共享块（计算完须 `torch.sort` 恢复序列因果序再 `scatter_add` 回残差流）。**核心陷阱**：在长度为 $S$ 的序列上跨位置取 `topk` 会比较当前位置与未来位置的分数——**词元 $i$ 能否入选第 $r$ 圈竟然取决于后面尚未生成的词元 $j > i$ 有多难**，严重违背自回归因果性！MoR 在训练期用 `topk` 构造二值入选掩码 $y_i \in \{0, 1\}$，对比“额外训练独立 MLP 辅助路由器（`aux_router`）”与“直接在主线性路由器 Sigmoid 分数上施加二元交叉熵辅助损失（`sampling="aux_loss"`，$\mathcal{L}_{\text{aux}} = \operatorname{BCE}(\sigma(z_i), y_i)$）”，发现直接施加 **`aux_loss` + 线性 Sigmoid 路由器** 能让入选与淘汰词元的分数在 $0.5$ 阈值两侧完美分离，使自回归推理无需窥探未来即可精准复现动态深度分配；
   - **Token-Choice 的一次性分配**：在进入首圈前由 MLP + Softmax 路由器一次性为每个词元指派总递归深度 $d_i \in \{1, \dots, N_r\}$。它天然严格满足自回归因果性（仅看当前位置隐藏状态），但极易遭遇深度负载失衡，需引入显式负载均衡损失（实测比无损失 `router_bias` 显著降低最大负载违背度 `MaxVio`）。
2. **Recursion-wise KV Caching vs Recursive KV Sharing 的相反适配律**：
   - **按圈选择性缓存（Recursion-wise KV Caching）**：第 $r$ 圈只为当前被选中的 $k_r$ 个活跃词元计算并存储 K/V，且自注意力仅在这 $k_r \times k_r$ 个活跃词元内部发生（注意力复杂度从 $S^2$ 降至 $k_r^2$，预训练峰值显存降约 $25\%$、训练耗时降约 $19\%$）；
   - **首圈递归 KV 共享（Recursive KV Sharing）**：利用所有词元均经过第 $1$ 圈的特性，仅在第 $1$ 圈缓存全序列 $S$ 个词元的 K/V，后续第 $r \ge 2$ 圈不再重算和存储新 KV（省去 KV 投影 FLOPs 并将递归块 KV 内存压至 $1/N_r$），而是让 $k_r$ 个活跃 Query 直接去查首圈共享的 $S$ 个键值（注意此时单圈注意力配对数为 $k_r \cdot S$，比 `Recursion-wise` 的 $k_r^2$ 多出 $S / k_r$ 倍，但因省去了 KV 线性投影，总 FLOPs 依然下降）。
   - **为什么两套路由对 KV 共享反应截然相反？** 论文 §4.3 揭示了一个深刻交互现象：`Recursive KV Sharing` 在 `Expert-Choice` 下会造成明显精度退化（因为高精度的层级筛选更受益于每一圈只与同样进入深层精炼的活跃词元交互更新后的深层表示），却**反过来提升了 `Token-Choice` 的性能**——因为 `Token-Choice` 仅靠首圈前初始状态一次性定终身，路由误判较多，首圈全量共享 KV 恰好为后续深圈提供了兜底全局上下文信息，弥补了过早丢弃关键背景词元的损失！

| 维度 | 显式语言思维链 (Discrete CoT) | 连续思维链 (`Coconut`) | 循环深度模型 (`Huginn` / `Ouro`) | 动态递归路由 (`Mixture-of-Recursions`) |
| :--- | :--- | :--- | :--- | :--- |
| **额外计算所在维度** | 水平词元轴（生成可见文本 token） | 水平潜槽位轴（追加 `<latent>` 向量） | **垂直深度轴**（固定序列长度反复迭代共享层） | **垂直深度轴 + 词元级稀疏子集路由** |
| **单步探索特性** | 离散采样过早坍缩单路径 | **连续叠加态隐式 BFS 多路探索** | 隐藏状态迭代非线性精炼（提升知识操纵） | 按语义难度为不同词元分配异构递归深度 |
| **参数与计算解耦** | 否（$L$ 层绑定 $L$ 步深度） | 否（仍受基座层数限制，靠槽位串联） | **是**（参数共享，测试时或门控可调圈数） | **是**（`Middle-Cycle` 约省 $2/3$ 非嵌入参数） |
| **KV Cache 内存特征** | 随思维链词元数线性增长 | 随 `<latent>` 槽位数增长（训练需 $n+1$ 趟） | 完整缓存按 `(圈, 层)` 成倍膨胀（如 $2.5\times / 4\times$） | **`Recursion-wise` 按 $k_r$ 缩减或首圈共享压至 $1/N_r$** |
| **真实省算力前提** | 缩短输出词元数（如长度惩罚） | 用少量连续槽位替代长句推理步 | **引擎须真正裁剪已退出词元**（仅 `gather` 不省算力） | `gather` 缩小张量序列长度 $k_r < S$ 原生省算力 |

```text
隐空间与循环深度推理三大架构的数据流与缓存对比：

  (A) Coconut (水平连续反馈 + 多阶段课程):
      [Question] ──► <bot> ──► [Latent 1: h_{t-1}^{(L)}] ──► [Latent 2: h_t^{(L)}] ──► <eot> ──► [Answer]
                                  ▲ 连续叠加多候选分支 (隐式 BFS)，训练分 n+1 趟增量复用前缀 KV Cache

  (B) Huginn / Ouro (垂直循环深度 + 自适应退出门):
      Token x_i ──► [Prelude (2L)] ──► e_i ─┐ (每圈 Input Injection: Adapter([s_{r-1}, e_i]))
                                            ▼
                                     ╔══► [Shared Core Block] ──► Exit Gate λ_t ──► 累积 ∑p_j ≥ q ?
                                     ╚══════ (Huginn 前 n 圈 no_grad, 末 k=8 圈反传) ═══╝      │ Yes
                                                                                              ▼
                                                                                       [Coda / LM Head]

  (C) Mixture-of-Recursions (Middle-Cycle + 动态词元路由与选择性缓存):
      全部 S 词元 ──► [Recursion 1 (容量 100%)] ──► Router + BCE aux_loss ──► gather Top-(2/3 S) 活跃词元
                        │ (Recursive Sharing 可选在此锁存共享 KV)                      │
                        ▼                                                             ▼
                 Recursion-wise Cache: 第 2 圈仅对 2/3 S 词元算 KV 与 (2/3 S)^2 注意力 ──► Top-(1/3 S) ──► scatter_add
```

---

### 4. 可运行 Python 3 标准库仿真：Coconut 叠加态 BFS、Huginn/Ouro 采样门控与 MoR 因果路由账本

下面的零依赖 Python 3 标准库脚本对三大隐空间与循环深度推理机制进行了端到端数值仿真与断言核验：（1）在存在早期启发式诱饵死胡同的多分支图上对比离散贪心 `CoT` 与连续叠加态 `Coconut`，验证连续向量叠加保留多路前沿并成功收敛至目标叶节点，同时复现 `facebookresearch/coconut` 左填充对齐首个 `<latent>` 与 $n+1$ 趟 KV Cache 增量前向调度；（2）复现 `Huginn` 方差修正对数正态-泊松随机圈数采样（$\mathbb{E}[\tau]=32$）、`2+4+2` 结构 $R=4$ 圈的 `2.50x` KV 膨胀账本，以及 `Ouro` 截断生存概率分布（$\mathbb{E}[t]=2.2$）、`Q-exit` 累积阈值准则与 Stage II 真实损失改善软标签；（3）验证 `Mixture-of-Recursions` 中 `Expert-Choice` 跨位置 `topk` 的未来后缀因果泄漏现象、`BCE` 阈值路由的因果不变性，以及 `Recursion-wise Caching` 与 `Recursive KV Sharing` 的显存及注意力配对数压缩比：

```python
import math
import random
from typing import Dict, List, Tuple


def verify_coconut_superposition_and_passes() -> Dict[str, float]:
    """Verify Coconut continuous superposition BFS vs premature discrete CoT collapse & KV-cached pass schedule."""
    # Directed tree: root 0 branches to frontier {1 (dead-end, immediate heuristic=0.56), 2 (valid->leaf 4, heuristic=0.44)}.
    # Discrete greedy/argmax CoT commits at step 1 to node 1 (0.56 > 0.44) and fails to reach target leaf 4!
    # Continuous thought h_1 = 0.56 * e_1 + 0.44 * e_2 preserves BOTH frontier branches in superposition;
    # in step 2, dead-end e_1 has zero valid child transition while e_2 transitions to target leaf e_4!
    e1 = [1.0, 0.0, 0.0]
    e2 = [0.0, 1.0, 0.0]
    p1, p2 = 0.56, 0.44

    # Discrete CoT greedy commitment at step 1:
    cot_step1 = e1 if p1 >= p2 else e2
    # Transition operator W_step2: e1 -> [0, 0, 0] (dead-end pruned), e2 -> [0, 0, 1.0] (reaches target leaf 4)
    def step2_transition(state: List[float]) -> List[float]:
        return [0.0, 0.0, 1.0 * state[1]]

    cot_final_target_score = step2_transition(cot_step1)[2]
    latent_h1 = [p1 * u + p2 * v for u, v in zip(e1, e2)]
    coconut_state2 = step2_transition(latent_h1)
    # Normalization (RMSNorm/LayerNorm direction) recovers pure target representation e_4 = [0, 0, 1]
    norm_s2 = math.sqrt(sum(v * v for v in coconut_state2))
    coconut_target_prob = (coconut_state2[2] / norm_s2) if norm_s2 > 0 else 0.0

    # Verify facebookresearch/coconut KV-cached sequential pass schedule & left-padding alignment:
    # Batch of 2 instances: seq0 has earliest <latent> at idx 6 (n_lat=2), seq1 has earliest <latent> at idx 4 (n_lat=3), total len=12
    earliest_latents = [6, 4]
    latest_earliest = max(earliest_latents)  # MyCollator aligns earliest latent to index 6 via left-padding!
    left_pads = [latest_earliest - idx for idx in earliest_latents]  # [0, 2]
    max_n_latents = 3
    seq_len = 14  # after padding
    ranges: List[Tuple[int, int]] = []
    curr = (0, latest_earliest)
    for pass_idx in range(max_n_latents):
        ranges.append(curr)
        nxt_end = seq_len if (pass_idx + 1 >= max_n_latents) else (curr[1] + 1)
        curr = (curr[1], nxt_end)
    ranges.append(curr)  # final pass over remaining text suffix

    total_tokens_evaluated = sum(r[1] - r[0] for r in ranges)
    naive_no_cache_tokens = sum(r[1] for r in ranges)

    return {
        "cot_target": cot_final_target_score,
        "coconut_target": coconut_target_prob,
        "left_pad_seq1": float(left_pads[1]),
        "num_passes": float(len(ranges)),
        "cached_tokens": float(total_tokens_evaluated),
        "naive_tokens": float(naive_no_cache_tokens),
    }


def verify_huginn_sampler_and_ouro_gate() -> Dict[str, float]:
    """Verify Huginn log-normal Poisson truncated BPTT sampler, 2+4+2 KV scaling, and Ouro exit gate & Q-exit."""
    rng = random.Random(20261226)
    mean_rec, mean_bp = 32, 8
    sigma = 0.5
    mu = math.log(mean_rec) - 0.5 * (sigma ** 2)  # exact formula in raven_modeling_minimal.py

    # Monte Carlo check of E[exp(N(mu, sigma^2))] == mean_rec = 32
    n_samples = 20000
    rates = [math.exp(rng.gauss(mu, sigma)) for _ in range(n_samples)]
    emp_mean_rate = sum(rates) / n_samples

    # Huginn 2+4+2 KV cache slot scaling: prelude=2, core=4, coda=2
    # Full per-step KV slots = 2 + 4*R + 2: R=1 -> 8 slots; R=4 -> 20 slots (2.5x, NOT 4.0x!)
    kv_slots_r1 = 2 + 4 * 1 + 2
    kv_slots_r4 = 2 + 4 * 4 + 2
    huginn_r4_ratio = kv_slots_r4 / kv_slots_r1

    # Ouro 24L x 4 loops, KV width=2048, BF16 (2 bytes), K+V (x2):
    ouro_bytes_per_tok = 2 * 24 * 4 * 2048 * 2  # 786,432 B = 768 KiB/token -> 3.0 GiB @ 4096 tokens
    ouro_4k_gib = (ouro_bytes_per_tok * 4096) / (1024 ** 3)

    # Ouro / PonderNet truncated survival PDF & Q-exit (matching modeling_ouro.py lines 783-855):
    # Conditional exit gates lambda_1=0.2, lambda_2=0.5, T_max=3 (step 3 absorbs remaining_prob)
    lambdas = [0.2, 0.5, 0.9]  # note: last step ignores lambda_3 and absorbs remaining_prob!
    pdf: List[float] = []
    rem = 1.0
    for idx, lam in enumerate(lambdas):
        if idx < len(lambdas) - 1:
            p_i = lam * rem
            rem *= (1.0 - lam)
        else:
            p_i = rem
        pdf.append(p_i)

    expected_steps = sum((idx + 1) * p for idx, p in enumerate(pdf))  # 1*0.2 + 2*0.4 + 3*0.4 = 2.2

    def q_exit_step(pdf_vals: List[float], q_thresh: float) -> int:
        cum = 0.0
        for idx, p in enumerate(pdf_vals):
            cum += p
            if cum >= q_thresh - 1e-12:
                return idx + 1
        return len(pdf_vals)

    q_step_05 = q_exit_step(pdf, 0.5)  # cum=[0.2, 0.6, 1.0] -> step 2 (1-indexed)
    q_step_09 = q_exit_step(pdf, 0.9)  # -> step 3

    # Ouro Stage II ideal continuation label: w_t = sigmoid(50 * (max(0, L_{t-1} - L_t) - 0.005))
    def ouro_stage2_label(loss_prev: float, loss_curr: float) -> float:
        imp = max(0.0, loss_prev - loss_curr)
        return 1.0 / (1.0 + math.exp(-50.0 * (imp - 0.005)))

    w_big_gain = ouro_stage2_label(2.10, 1.95)   # I_t = 0.15 >> 0.005 -> ~0.9993 (continue!)
    w_stalled = ouro_stage2_label(1.95, 1.96)    # I_t = 0.00 < 0.005 -> ~0.4378 (<0.5, lean exit; if gamma=0.08 -> ~0.018)

    return {
        "emp_mean_rate": emp_mean_rate,
        "huginn_r4_ratio": huginn_r4_ratio,
        "ouro_kib_per_tok": ouro_bytes_per_tok / 1024.0,
        "ouro_4k_gib": ouro_4k_gib,
        "pdf_sum": sum(pdf),
        "expected_steps": expected_steps,
        "q_step_05": float(q_step_05),
        "q_step_09": float(q_step_09),
        "w_big_gain": w_big_gain,
        "w_stalled": w_stalled,
    }


def verify_mor_causality_and_kv_strategies() -> Dict[str, float]:
    """Verify Mixture-of-Recursions expert-choice causality leakage vs BCE aux_loss & KV cache/compute savings."""
    # Sequence of 4 tokens: prefix router scores [0.30, 0.65] at pos 0, 1.
    # Scenario A (suffix = easy filler tokens): scores = [0.30, 0.65, 0.10, 0.20] -> top-2 selects {1, 0}!
    # Scenario B (suffix = complex math tokens): scores = [0.30, 0.65, 0.92, 0.88] -> top-2 selects {2, 3}!
    # Notice token 1 (score 0.65) changes its selection fate at pos 1 SOLELY because of future tokens 2 & 3!
    scores_a = [0.30, 0.65, 0.10, 0.20]
    scores_b = [0.30, 0.65, 0.92, 0.88]
    top2_a = {idx for _, idx in sorted([(s, i) for i, s in enumerate(scores_a)], reverse=True)[:2]}
    top2_b = {idx for _, idx in sorted([(s, i) for i, s in enumerate(scores_b)], reverse=True)[:2]}
    future_leakage_flip = (1 in top2_a) and (1 not in top2_b)

    # Causal inference using sigmoid threshold >= 0.5 (trained via MoR sampling="aux_loss" BCE against top-k targets):
    # Token 1's causal decision (0.65 >= 0.5 -> True) is strictly invariant to future suffix tokens!
    causal_pred_a = (scores_a[1] >= 0.5)
    causal_pred_b = (scores_b[1] >= 0.5)

    # Compare KV memory slots & quadratic attention pairs across N_r = 3 recursions with hierarchical capacities [1.0, 2/3, 1/3]:
    n_ctx = 120
    caps = [1.0, 2.0 / 3.0, 1.0 / 3.0]
    active_counts = [int(round(c * n_ctx)) for c in caps]  # [120, 80, 40]

    # 1) Full Fixed Recursion (all 120 tokens run all 3 recursions):
    full_kv_entries = 3 * n_ctx                       # 360
    full_attn_pairs = 3 * (n_ctx * n_ctx)             # 43,200

    # 2) MoR Recursion-wise KV Caching (only active k_r tokens compute K/V and attend among k_r x k_r):
    rec_wise_kv_entries = sum(active_counts)          # 120 + 80 + 40 = 240 (33.3% KV reduction)
    rec_wise_attn_pairs = sum(k * k for k in active_counts)  # 14400 + 6400 + 1600 = 22,400 (48.1% attn FLOPs reduction)

    # 3) MoR Recursive KV Sharing (cache N_ctx ONCE at r=1; at r>=2 active k_r queries attend to all N_ctx shared keys):
    kv_share_entries = n_ctx                          # 120 (66.7% KV memory reduction vs full; 50% vs recursion-wise!)
    kv_share_attn_pairs = sum(k * n_ctx for k in active_counts)  # 120*120 + 80*120 + 40*120 = 28,800 (> 22,400 by N_ctx/k_r!)

    return {
        "leakage_flip": 1.0 if future_leakage_flip else 0.0,
        "causal_invariant": 1.0 if (causal_pred_a == causal_pred_b == True) else 0.0,
        "full_kv": float(full_kv_entries),
        "rec_wise_kv": float(rec_wise_kv_entries),
        "kv_share_kv": float(kv_share_entries),
        "rec_wise_attn_ratio": rec_wise_attn_pairs / full_attn_pairs,
        "kv_share_attn_ratio": kv_share_attn_pairs / full_attn_pairs,
    }


if __name__ == "__main__":
    c = verify_coconut_superposition_and_passes()
    assert c["cot_target"] == 0.0 and abs(c["coconut_target"] - 1.0) < 1e-9, "Coconut superposition must recover target leaf!"
    assert c["left_pad_seq1"] == 2.0 and c["num_passes"] == 4.0 and c["cached_tokens"] == 14.0
    assert c["naive_tokens"] > c["cached_tokens"], "KV-cached passes must evaluate each token once!"

    h = verify_huginn_sampler_and_ouro_gate()
    assert 31.0 < h["emp_mean_rate"] < 33.0, "Log-normal sigma-corrected rate must center at mean_recurrence=32!"
    assert abs(h["huginn_r4_ratio"] - 2.5) < 1e-9 and abs(h["ouro_kib_per_tok"] - 768.0) < 1e-9 and abs(h["ouro_4k_gib"] - 3.0) < 1e-9
    assert abs(h["pdf_sum"] - 1.0) < 1e-12 and abs(h["expected_steps"] - 2.2) < 1e-12
    assert h["q_step_05"] == 2.0 and h["q_step_09"] == 3.0 and h["w_big_gain"] > 0.99 and h["w_stalled"] < 0.5

    m = verify_mor_causality_and_kv_strategies()
    assert m["leakage_flip"] == 1.0 and m["causal_invariant"] == 1.0, "Expert-choice top-k leaks future info; causal threshold fixes it!"
    assert m["kv_share_kv"] < m["rec_wise_kv"] < m["full_kv"]
    assert m["rec_wise_attn_ratio"] < m["kv_share_attn_ratio"] < 1.0

    print(
        f"[Coconut Latent BFS] greedy_CoT_hit={c['cot_target']:.2f} vs Coconut_superposition_hit={c['coconut_target']:.2f}; "
        f"left_pad={int(c['left_pad_seq1'])}, passes={int(c['num_passes'])}, eval_tokens={int(c['cached_tokens'])} (vs no_cache={int(c['naive_tokens'])})"
    )
    print(
        f"[Huginn & Ouro] E[rate]={h['emp_mean_rate']:.2f} (target=32), Huginn_2+4+2_R4/R1_KV={h['huginn_r4_ratio']:.2f}x, "
        f"Ouro_4K_KV={h['ouro_4k_gib']:.1f}GiB ({int(h['ouro_kib_per_tok'])}KiB/tok); E[steps]={h['expected_steps']:.1f}, "
        f"Q_exit(0.5/0.9)={int(h['q_step_05'])}/{int(h['q_step_09'])}, StageII_w(gain/stall)={h['w_big_gain']:.4f}/{h['w_stalled']:.4f}"
    )
    print(
        f"[Mixture-of-Recursions] expert_topk_leakage={bool(m['leakage_flip'])}, causal_aux_invariant={bool(m['causal_invariant'])}; "
        f"KV_entries(full/rec_wise/share)={int(m['full_kv'])}/{int(m['rec_wise_kv'])}/{int(m['kv_share_kv'])}, "
        f"attn_FLOP_ratio(rec_wise/share)={m['rec_wise_attn_ratio']:.3f}/{m['kv_share_attn_ratio']:.3f}"
    )
```

运行输出：

```text
[Coconut Latent BFS] greedy_CoT_hit=0.00 vs Coconut_superposition_hit=1.00; left_pad=2, passes=4, eval_tokens=14 (vs no_cache=35)
[Huginn & Ouro] E[rate]=31.97 (target=32), Huginn_2+4+2_R4/R1_KV=2.50x, Ouro_4K_KV=3.0GiB (768KiB/tok); E[steps]=2.2, Q_exit(0.5/0.9)=2/3, StageII_w(gain/stall)=0.9993/0.4378
[Mixture-of-Recursions] expert_topk_leakage=True, causal_aux_invariant=True; KV_entries(full/rec_wise/share)=360/240/120, attn_FLOP_ratio(rec_wise/share)=0.519/0.667
```

## 延伸 / 追问

**追问 1：为什么隐空间连续推理与循环深度模型在安全审计和思维链可监控性（CoT Monitorability）上会带来双刃剑效应？工程上如何对隐状态推理做可解释探针或混合监控？**

在传统显式推理模型（如 DeepSeek-R1）中，尽管自然语言思维链未必 100% 忠实反映内部决策机制（参见 `Chen et al.` 与 `Baker et al.` 关于未声明提示利用与奖励黑客的研究），人类审计员和轻量级监控器至少能通过扫描可见文本抓出相当比例的越界企图（如试图篡改单元测试或绕过沙箱）。一旦将推理完全内化进 `Coconut` 的连续向量或 `Huginn` / `Ouro` 的多圈隐藏状态，模型不再输出人类可读的中间文字，纯粹基于输出文本的语义审计便失去了中间过程抓手。不过有趣的是，`Ouro` 论文 §7.2 的对比实验同时揭示了另一面：显式 CoT 有时会在文本中写出看似无害的推演却在最终答案突然反转（言行脱节），而循环模型各圈隐藏状态经 `lm_head` 投影出的轨迹（Logit Lens）反而与最终输出具有更高的单调一致性。工程落地中通常采取**双轨制防御**：① 在高风险工具调用前强制采用**混合范式（Hybrid Latent + Explicit Summary）**——允许模型在底层通过循环深度或少量 `<latent>` 完成低延迟搜索，但在发出外部副作用动作前必须解码出结构化显式依据供策略守卫核验；② 在循环层间挂载经过控制任务校准的**残差流线性探针（Linear Probe）与每圈 Logit Lens 早期拦截**，一旦浅圈隐状态激活了高危意图方向即提前阻断后续循环（`Ouro` §7.3 称之为联合加速与先发制人安全拦截）。

**追问 2：既然循环模型每一圈执行的都是同一个共享层块，推理时能否利用浅圈状态直接作为草稿模型（Built-in Draft Model）做自投机解码（Self-Speculative Decoding）？它与 EAGLE / MTP 有何异同？**

完全可以，这也是循环深度架构极具吸引力的原生系统红利！在标准稠密大模型中，做投机解码要么得额外部署并对齐一个独立小草稿模型，要么像 `Medusa` / `EAGLE` / `DeepSeek-V3 MTP` 那样额外训练专门的轻量预测头（参见 [llm-0037](llm-0037-mtp-medusa-eagle-tree-speculative.md)）。而在 `Huginn` 或 `Ouro` 中，只跑 $r_{\text{draft}} = 1 \sim 2$ 圈共享块配合自带 `coda / lm_head` 天然就是一个**零额外参数、词表与表征空间同源的内生草稿器**，跑满 $R_{\text{target}}$ 圈则是目标验证器（例如 `seal-rg/recurrent-pretraining` 官方示例 `spec_decoding_example.ipynb`、`Ouro` §7.3 以及 `Loopahead` 框架均验证了该路径）。工程实现时需重点算清两笔账：① **草稿接受率 $\alpha$ 与圈数比 $r_{\text{draft}} / R_{\text{target}}$ 的权衡**——若总圈数仅 $4$ 圈且草稿跑 $2$ 圈，单步草稿成本已占目标的 $50\%$，必须有极高接受率才能跑赢并行验证开销；而在 $R_{\text{target}} = 16 \sim 32$ 圈的重度推理场景下，$2$ 圈草稿成本不足 $10\%$，加速收益显著；② **KV Cache 回滚与补齐**：当验证阶段一次性并行跑完 $\gamma$ 个候选词元的全部 $R_{\text{target}}$ 圈后，对于被拒绝位置之后的词元须及时调用 `clear_last_k_entries` 清理各圈脏缓存，而对被接受的词元则必须补齐其在深圈（$r > r_{\text{draft}}$）缺失的键值状态，避免后续自回归步出现跨圈缓存空洞。

**追问 3：当线上推理服务同时涌入简单闲聊与高难数学证明请求，且每个词元在 `Ouro` 或 `MoR` 下动态退出圈数各不相同时，GPU 批处理（Batching）会遇到什么碎片化难题，该如何调度？**

在标准静态层数模型中，同一 Batch 内所有词元整齐划一地穿过第 $1 \sim L$ 层，GEMM 矩阵乘形状规整、算术强度饱和。一旦引入逐词元动态递归深度，同一批次内简单词元在第 $1$ 圈就要求退出，复杂词元却要转到第 $4 \sim 8$ 圈：若像公开演示代码那样按最大圈数 `total_ut_steps` 整批硬跑完再 `gather`，早退词元在深圈白白消耗算力（零加速）；若简单地把未退出词元单独拆出来小批量串行跑，Batch Size 随圈数骤降会导致 GPU Tensor Core 陷入严重的访存受限（Memory-Bound）低利用率气泡！工业级推理引擎采用**连续深度批处理（Continuous Depth Batching，类比 Continuous Batching 将“词元生成步”细化到“单圈迭代步”）**：由于所有循环圈共享**完全相同的模型权重**，第 $A$ 条请求处于第 $1$ 圈的词元、第 $B$ 条请求处于第 $3$ 圈的词元以及新到达 Prefill 请求的词元，完全可以在同一次权重加载下**跨圈拼接进同一个稠密矩阵乘（Weight-Shared Cross-Iteration Batching）**，仅在 Attention 算子内部通过分页块表（Paged KV Block Table）各自索引所属 `(请求, 圈号)` 的 KV 缓存页，并在任意词元触发 `Q-exit` 阈值时当场将其送往 `lm_head` 释放槽位、立即补入队列中的新词元，从而把账面平均圈数缩减真正兑换为端到端高吞吐。

## 常见误区

- **误区一：认为给模型加上跨层参数共享循环（Looping），就能在不加参数的情况下成倍提升模型记住冷门百科事实的“参数知识容量”**。受控合成传记实验（`Ouro` §6.1 Capo）明确证伪了这一猜想：同参数规模下循环与非循环模型的参数事实记忆上限高度一致（该实验设定下均约为 $2\text{ bits/parameter}$），循环真正显著提升的是多跳组合与符号推演等**知识操纵能力（Knowledge Manipulation）**；若上下文和参数里根本没有某条外部事实，空转再多圈也只能原地幻觉，仍需结合 RAG 检索补齐信息。
- **误区二：认为只要在 `Ouro` 等循环模型的 `forward` 里传入 `exit_threshold` 开启早退门控，推理延迟就会自动按平均退出圈数等比例下降**。必须核查底层代码是否真的跳过了算子执行——例如公开参考快照 `modeling_ouro.py` 会先无条件跑完 `total_ut_steps` 的全部层循环，最后才按累积退出概率 `gather` 对应圈的隐藏状态计算词表输出；若无引擎级的词元紧缩（Token Compaction / `gather`）或连续深度组批配合，早退只改变了输出分布而省不下骨干网络 FLOPs。
- **误区三：认为循环每一圈共享相同的 $W_K, W_V$ 权重矩阵，因此推理时所有循环圈天然共用同一份 KV Cache 不会增加显存，或者随意跨圈覆盖 KV 不会影响准确率**。各圈权重虽共享，但输入隐藏状态随圈数逐轮演变，完整缓存大小会随循环块执行次数成倍增长（如 `Ouro` 4 圈全栈翻 4 倍、`Huginn` `2+4+2` 4 圈涨至 $2.5$ 倍）；对未专门做共享预训练的模型直接免训练单槽覆盖 KV 会导致多步推理准确率灾难性崩塌，必须采用预训练内生的 `MoR` 选择性缓存/首圈共享或带后训练适配的专用压缩方案。

## 参考

- [tianyi-zhang-02/cooking-agi — `00-foundations/looped/review.md`、`adaptive-depth.md` 与 `costs.md`（Pinned Commit `9f6d305b`）](https://github.com/tianyi-zhang-02/cooking-agi/blob/9f6d305b96eb1e40e7d6dffd5eaa025fb29a6378/00-foundations/looped/review.md)（公开面试复习题线索来源：涵盖参数深度解耦、Input Injection、PonderNet/Ouro 退出分布与 `7ea635b` 伪省算力辨析、Huginn `2+4+2` 2.5 倍 KV 账本及 MoR 因果泄漏；核实日期：2026-12-26）
- [Hao et al., *Training Large Language Models to Reason in a Continuous Latent Space (Coconut)* (arXiv:2412.06769)](https://arxiv.org/abs/2412.06769) 与 [facebookresearch/coconut — `coconut.py` & `dataset.py`（Pinned Commit `27273cb8`）](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/coconut.py)
- [Geiping et al., *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach (Huginn)* (arXiv:2502.05171)](https://arxiv.org/abs/2502.05171) 与 [seal-rg/recurrent-pretraining — `recpre/raven_modeling_minimal.py`（Pinned Commit `1ea7220e`）](https://github.com/seal-rg/recurrent-pretraining/blob/1ea7220ec7eb42d13e89db0663df254d0bcdc28e/recpre/raven_modeling_minimal.py)
- [Bae et al., *Mixture-of-Recursions: Learning Dynamic Recursive Depths for Adaptive Token-Level Computation* (NeurIPS 2025, arXiv:2507.10524)](https://arxiv.org/abs/2507.10524) 与 [raymin0223/mixture_of_recursions — `expert_choice_router.py`, `token_choice_router.py` & `cache_utils.py`（Pinned Commit `82c97f29`）](https://github.com/raymin0223/mixture_of_recursions/blob/82c97f29cd140efa01f5cc4fe0de73a4c3b6ffd6/model/mor_model/expert_choice_router.py)
- [Zhu et al., *Scaling Latent Reasoning via Looped Language Models (Ouro)* (arXiv:2510.25741)](https://arxiv.org/abs/2510.25741) 与 [Ouro Reference Modeling `modeling_ouro.py`（Pinned Commit `f5642ff4` / HF `7ea635ba`）](https://github.com/SqueezeAILab/2DSD/blob/f5642ff4be02279ac13947f929b6bfcb69b1c07a/training/hf_models/ouro/modeling_ouro.py)
