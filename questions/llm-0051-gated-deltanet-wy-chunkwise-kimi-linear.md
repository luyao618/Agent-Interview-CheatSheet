---
id: llm-0051
title: 门控增量法则（Gated DeltaNet 与 Kimi Delta Attention）是如何通过广义 Householder 状态更新、WY 分块并行变换与 3:1 混合全局注意力突破线性复杂度精确检索瓶颈的？
category: llm
tags: [gated-deltanet, kimi-linear, linear-attention, wy-representation, hybrid-architecture, qwen3-next]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型架构面试题库（WeThinkIn/AIGC-Interview-Book 第 07 章与数学专题 q-031）扩展改编；Gated DeltaNet（ICLR 2025, arXiv:2412.06464）、Kimi Linear（arXiv:2510.26692）、DeltaNet（NeurIPS 2024, arXiv:2406.06484）、负特征值状态追踪（ICLR 2025, arXiv:2411.12537）及 fla / transformers 官方源码核实（见参考）
status: published
updated: 2026-12-03
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-03
    updated: 2026-12-03
---

## 问题

在面向百万级上下文与长程 Agent 强化学习的现代基座模型（如 **Qwen3-Next** 与 **Kimi Linear**）中，以 **Gated DeltaNet（GDN）** 与 **Kimi Delta Attention（KDA）** 为代表的门控增量线性注意力，凭借“局部精准键值覆写 + 快速全局擦除 + Tensor Core 分块并行”，成为替代或按 $3:1$ 混搭标准 Softmax 注意力的核心架构路线。围绕从 **在线回归增量更新 $\to$ WY / UT 分块并行算子 $\to$ 工业级 $3:1$ 混合拓扑与位置编码解耦** 的演进脉络，请深入回答以下三个递进问题：

1. **从朴素线性注意力 / Mamba-2 到 Gated DeltaNet 与 KDA 的状态转移方程**：为什么普通核线性注意力与仅带标量均匀衰减 $\alpha_t \in (0, 1)$ 的 Mamba-2 在“多键值联想召回（Associative Recall）”与“同一 Key 值动态覆写”任务上存在固有冲突？DeltaNet 与 Gated DeltaNet 如何从测试时在线回归损失 $\mathcal{L}(\mathbf{S}) = \frac{1}{2}\|\mathbf{S}^\top \mathbf{k}_t - \mathbf{v}_t\|_2^2$ 推导出广义 Householder 状态转移矩阵？为什么工程实现强制对 $\mathbf{q}_t, \mathbf{k}_t$ 做 $\ell_2$ 归一化，且将步长 $\beta_t$ 从 $(0, 1)$ 放宽至 $(0, 2)$（允许负特征值）能解锁奇偶校验与置换等有限状态自动机追踪能力？KDA 又如何将头级标量门控升级为键通道级对角门控 $\operatorname{Diag}(\boldsymbol{\alpha}_t)$？
2. **基于扩展 WY 表示（WY Representation）与 UT 变换的分块并行训练算法**：由于每个时间步的状态转移包含非对角秩-1 投影项 $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$，无法像对角 SSM 那样直接退化为标量前缀和。GDN 与 KDA 如何利用数值线性代数中的紧凑 WY 表示，将块长 $C$（如 $C=64$）内的连乘 Householder 矩阵压缩为单位下三角线性方程组，并通过前向代入（UT Transform）转化为块内并行矩阵乘法与块间状态递推？相比一般化的对角加低秩（DPLR）递推，KDA 的参数绑定消除了哪些冗余矩阵乘与次级分块（Secondary Chunking）开销？
3. **Qwen3-Next 与 Kimi Linear 的 $3:1$ 层间混合架构及推理引擎适配**：为什么工业界普遍采用“每 3 层 GDN/KDA 搭配 1 层全局注意力（Gated Attention 或 Full MLA）”的层间交替拓扑？为什么 Kimi Linear 能在所有全局 MLA 层彻底移除旋转位置编码（采用 **NoPE**），这对超长上下文外推与推理期退化为纯 MQA 带来什么收益？在支持 Prefix Caching 与投机解码（Speculative Decoding）的推理引擎中，混合缓存该如何协同管理？

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-03

**Gated DeltaNet（GDN）与 Kimi Delta Attention（KDA）的核心突破，在于将固定大小矩阵记忆从“盲目累加或全局同比例遗忘”升级为“带通道自适应遗忘的在线梯度纠错联想记忆”，并用紧凑 WY 下三角求逆打通 GPU Tensor Core 并行训练：（1）记忆动力学上，朴素线性注意力只增不减易发生容量碰撞，Mamba-2 的标量衰减 $\alpha_t \mathbf{S}_{t-1}$ 擦除过期键值时会无差别冲刷其余有效记忆，而 GDN 结合遗忘门与 Widrow-Hoff 增量法则得到 $\mathbf{S}_t = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)(\alpha_t \mathbf{S}_{t-1}) + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$——当 $\alpha_t \to 0$ 时瞬间清空旧上下文，当 $\alpha_t \to 1, \|\mathbf{k}_t\|_2=1, \beta_t=1$ 时精确擦除并覆写 $\mathbf{k}_t$ 方向的旧关联而不伤及正交键，放宽 $\beta_t \in (0, 2)$ 更使特征值覆盖 $(-1, 1)$ 从而解锁非交换群状态追踪，KDA 进一步把标量 $\alpha_t$ 细化为每键维独立衰减 $\operatorname{Diag}(\boldsymbol{\alpha}_t)$；（2）硬件并行上，块长 $C$ 内 $C$ 个秩-1 Householder 因子连乘可通过扩展 WY 表示与 UT 变换折叠为单位下三角矩阵求逆 $\mathbf{M} = (\mathbf{I} + \operatorname{StrictTril}(\dots))^{-1} \operatorname{Diag}(\boldsymbol{\beta})$，经 $O(C^2 d)$ 前向代入解出伪值矩阵 $\mathbf{U}$ 与累积衰减键 $\mathbf{W}$ 后，块内输出与块间状态跃迁全部化归为高算术强度 GEMM，且 KDA 将低秩项绑定到同一键向量 $\mathbf{k}_t$ 比通用 DPLR 省去一半次级分块与约 3 次大矩阵乘法；（3）系统架构上，受限于固定秩矩阵 $d_k \times d_v$ 的信息论上界，Qwen3-Next 与 Kimi Linear 均采用 $3:1$ 层间混合拓扑将长序列 KV Cache 削减约 $75\%$，其中 KDA 的数据依赖非交换转移乘积天然充当可学习位置编码，使全局 MLA 层得以采用无位置编码（NoPE）直接转化为高吞吐 MQA 并免除 RoPE 外推调参。**

在深入推导矩阵方程与内核算法前，建议结合题库内相关题目建立完整参照系：关于标准因果自注意力的复杂度与序列并行切分，请参阅 [llm-0010](llm-0010-causal-attention-architecture.md) 与 [llm-0018](llm-0018-kv-cache-prefill-decode.md)；关于 Mamba / Mamba-2 选择性状态空间与 1-半可分矩阵对偶（SSD），请参阅 [llm-0036](llm-0036-mamba-selective-ssm-ssd-hybrid.md)；关于多头潜在注意力（MLA）矩阵吸收、SDPA 输出门控消除 Attention Sink、原生稀疏注意力以及前缀缓存管理，请参阅 [llm-0034](llm-0034-mla-multi-head-latent-attention-rope-absorption.md)、[llm-0044](llm-0044-differential-transformer-gated-attention.md)、[llm-0045](llm-0045-native-sparse-attention-nsa-moba.md) 与 [llm-0047](llm-0047-chunked-prefill-prefix-caching-radix-attention.md)。

---

### 1. 从外积累加、均匀衰减到广义 Householder 门控增量法则

#### 1.1 为什么线性注意力与 Mamba-2 在键值覆写与抗干扰检索上顾此失彼？

将单头矩阵状态记为 $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$（与 `fla` 及 Kimi Linear 源码张量布局 `[B, H, K, V]` 对齐），查询与键 $\mathbf{q}_t, \mathbf{k}_t \in \mathbb{R}^{d_k}$，值与输出 $\mathbf{v}_t, \mathbf{o}_t \in \mathbb{R}^{d_v}$，读出操作统一为 $\mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t$。从**测试时在线学习（Test-Time Online Regression / Fast Weight Programming）**视角审视各代线性序列模型的状态更新：

| 模型家族 | 步级在线优化目标（最小化关于 $\mathbf{S}$ 的损失） | 闭式 / 单步梯度递推公式 | 记忆碰撞、定向覆写与快速清空特性 |
| :--- | :--- | :--- | :--- |
| **Linear Attention** | $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 - \langle \mathbf{S}^\top \mathbf{k}_t, \mathbf{v}_t \rangle$ | $\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$ | 只增不减；序列长 $T \gg d_k$ 时非正交键叠加导致严重检索串扰 |
| **Mamba-2 / GLA** | $\frac{1}{2}\|\mathbf{S} - \mathbf{G}_t \odot \mathbf{S}_{t-1}\|_F^2 - \langle \mathbf{S}^\top \mathbf{k}_t, \mathbf{v}_t \rangle$ | $\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$（GLA 为逐元素门） | 擦除单个过期键需压低 $\alpha_t$，导致其余无关历史键值被**连坐冲刷** |
| **DeltaNet** | $\frac{1}{2}\|\mathbf{S} - \mathbf{S}_{t-1}\|_F^2 + \frac{1}{2}\|\mathbf{S}^\top \mathbf{k}_t - \mathbf{v}_t\|_2^2$（单步 SGD） | $\mathbf{S}_t = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | 精准定向改写单一键方向，但每次仅修一维子空间，缺乏话题切换时的全局清零能力 |
| **Gated DeltaNet** | 带自适应权重衰减 $\alpha_t \in (0,1)$ 的在线回归 | $\mathbf{S}_t = \alpha_t (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | **全局擦除（$\alpha_t \to 0$）与精准纠错（$\alpha_t \to 1$）互补**；标量门粒度较粗 |
| **Kimi Delta Attention** | 键特征通道级衰减 $\boldsymbol{\alpha}_t \in (0,1)^{d_k}$ 的在线回归 | $\mathbf{S}_t = (\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1} + \beta_t \mathbf{k}_t \mathbf{v}_t^\top$ | 每个特征通道独立控制遗忘半衰期，精细调控有限状态容量并编码相对位置 |

具体而言，Delta 法则先用衰减后的旧状态预测当前键对应的旧值 $\hat{\mathbf{v}}_t = (\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1})^\top \mathbf{k}_t$，再仅将**预测残差** $\beta_t (\mathbf{v}_t - \hat{\mathbf{v}}_t)$ 沿 $\mathbf{k}_t$ 外积写回（GDN 为各通道共享同一标量 $\alpha_t = \exp(g_t)$ 的特例，其中 $g_t = -\exp(A_{\log}) \cdot \operatorname{Softplus}(a_t + b_{\Delta}) \le 0$）。当满足 $\|\mathbf{k}_t\|_2 = 1$ 且 $\beta_t = 1$ 时，沿 $\mathbf{k}_t$ 方向的投影被精准替换：
$$\mathbf{S}_t^\top \mathbf{k}_t = \Big(\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1}\Big)^\top (\mathbf{I} - \mathbf{k}_t \mathbf{k}_t^\top)\mathbf{k}_t + (\mathbf{k}_t^\top \mathbf{k}_t)\mathbf{v}_t = \mathbf{0} + \mathbf{v}_t = \mathbf{v}_t$$
而对于任何与 $\mathbf{k}_t$ 正交的存量键 $\mathbf{k}' \perp \mathbf{k}_t$（即 $\mathbf{k}_t^\top \mathbf{k}' = 0$），当 $\boldsymbol{\alpha}_t = \mathbf{1}$ 时有 $\mathbf{S}_t^\top \mathbf{k}' = \mathbf{S}_{t-1}^\top \mathbf{k}'$，历史记忆毫发无损！

#### 1.2 $\ell_2$ 键归一化、谱稳定性与负特征值（$\beta_t \in (0, 2)$）状态追踪定理

广义 Householder 矩阵 $\mathbf{H}_t = \mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$ 在正交于 $\mathbf{k}_t$ 的 $(d_k - 1)$ 维子空间特征值恒为 $1$，而在 $\mathbf{k}_t$ 方向上的唯一非平凡特征值为：
$$\lambda(\mathbf{H}_t) = 1 - \beta_t \|\mathbf{k}_t\|_2^2$$
1. **为什么必须强制 $\mathbf{k}_t \leftarrow \operatorname{L2Norm}(\mathbf{k}_t)$？** 若不对 $\mathbf{k}_t$ 归一化，一旦激活模长膨胀使 $\beta_t \|\mathbf{k}_t\|_2^2 > 2$，就有 $|\lambda(\mathbf{H}_t)| > 1$，长序列连乘将引发指数级状态爆炸。在 `fla` 与 `transformers`（`use_qk_l2norm_in_kernel=True`）中，先对经 `ShortConv(kernel=4) + SiLU` 局部混合后的 $\mathbf{q}_t, \mathbf{k}_t$ 执行 $\ell_2$ 归一化使 $\|\mathbf{k}_t\|_2 = 1$，从而严格把谱半径锁死在 $|\lambda| \le 1$ 内。
2. **为什么放宽 $\beta_t \in (0, 2)$ 能突破 Chomsky 层级中的状态追踪瓶颈？** Grazzi et al.（ICLR 2025, `arXiv:2411.12537`）严格证明：传统 Mamba / GLA / 标准 $\beta_t = \sigma(\cdot) \in (0, 1)$ 的 DeltaNet 其特征值被困在非负区间 $[0, 1]$ 内，状态演化始终是单调收缩映射，在单层前向中**数学上不可能计算奇偶校验（Parity，即模 2 计数）或 $S_n$ 群置换追踪**（例如代码执行跟踪变量互换、棋盘状态翻转）。只需开启 `allow_neg_eigval=True` 令 $\beta_t = 2\sigma(\mathbf{w}_\beta^\top \mathbf{x}_t) \in (0, 2)$，特征值 $1 - \beta_t$ 即可覆盖 $[-1, 1]$：当 $\beta_t \to 2$ 时，$\mathbf{H}_t = \mathbf{I} - 2\mathbf{k}_t \mathbf{k}_t^\top$ 成为正交镜面反射算子（特征值 $-1$），多步 Householder 反射的乘积可生成任意正交旋转矩阵（由 Cartan-Dieudonné 定理，$d_k$ 维正交群 $O(d_k)$ 中任意元素均可表示为至多 $d_k$ 个 Householder 反射的乘积），在不增加任何状态维度的前提下原生解锁群状态追踪能力。

---

### 2. 扩展 WY 表示、UT 变换与受限 DPLR 分块并行算法

#### 2.1 用紧凑 WY 表示与前向代入解耦秩-1 序列依赖

虽然递推式推理仅需 $O(d_k d_v)$ 复杂度，但训练时若逐 Token 串行更新矩阵状态，既无法利用序列并行度，又沦为访存受限的矩阵-向量乘（GEMV）。将长序列切分为块长 $C$（工程默认 $C=64$）的连续微块，记块起始状态为 $\mathbf{S}_{[t]}^0 \in \mathbb{R}^{d_k \times d_v}$，块内第 $r \in \{1, \dots, C\}$ 步的累积对数衰减向量为 $\mathbf{g}_{[t]}^r = \sum_{s=1}^r \ln \boldsymbol{\alpha}_{[t]}^s \in \mathbb{R}_{\le 0}^{d_k}$（记 $\boldsymbol{\gamma}^r = \exp(\mathbf{g}_{[t]}^r)$，区间衰减 $\boldsymbol{\gamma}^{i \to r} = \exp(\mathbf{g}_{[t]}^r - \mathbf{g}_{[t]}^i)$，因 $r \ge i$ 且 $\mathbf{g} \le 0$ 故恒在 $(0, 1]$ 内绝无指数上溢）。

根据数值代数中的 **WY 表示定理**（Bischof & Van Loan, 1987；Yang et al., 2024 扩展至门控增量法则），$r$ 个带对角衰减的广义 Householder 矩阵连乘，可紧凑打包为“对角阵减去秩-$r$ 矩阵”的形式：
$$\mathbf{S}_{[t]}^r = \Big(\operatorname{Diag}(\boldsymbol{\gamma}^r) - \sum_{i=1}^{r} \operatorname{Diag}(\boldsymbol{\gamma}^{i \to r}) \mathbf{k}_i \mathbf{w}_i^\top \Big)\mathbf{S}_{[t]}^0 + \sum_{i=1}^{r} \operatorname{Diag}(\boldsymbol{\gamma}^{i \to r}) \mathbf{k}_i \mathbf{u}_i^\top$$
其中辅助向量 $\mathbf{w}_r \in \mathbb{R}^{d_k}, \mathbf{u}_r \in \mathbb{R}^{d_v}$ 满足关于块内前序位置 $i < r$ 的严格下三角线性递推。通过 **UT 变换（Joffrain et al., 2006）**，将块内 $C$ 个位置的递推联立为 $C \times C$ **单位下三角线性系统** $\mathbf{L}_{[t]} \in \mathbb{R}^{C \times C}$：
$$\big(\mathbf{L}_{[t]}\big)_{i, j} = \begin{cases} 1, & i = j \\ \beta_i \, \mathbf{k}_i^\top \operatorname{Diag}\!\big(\exp(\mathbf{g}_i - \mathbf{g}_j)\big) \mathbf{k}_j, & i > j \\ 0, & i < j \end{cases}$$
利用前向代入法（Forward Substitution，或 `torch.linalg.solve_triangular(..., unitriangular=True)`）一次性解出块内辅助矩阵 $\mathbf{U}_{[t]} = \mathbf{L}_{[t]}^{-1} (\operatorname{Diag}(\boldsymbol{\beta})\mathbf{V}_{[t]}) \in \mathbb{R}^{C \times d_v}$ 与 $\mathbf{W}_{[t]} = \mathbf{L}_{[t]}^{-1} (\operatorname{Diag}(\boldsymbol{\beta})(\boldsymbol{\Gamma} \odot \mathbf{K}_{[t]})) \in \mathbb{R}^{C \times d_k}$。随后，每个块仅需两步密集的 Tensor Core 矩阵乘法（GEMM）即可推进全局状态并产出块输出：
1. **构造消去旧状态预测的伪值（Pseudo-Value）**：$\mathbf{V}_{\text{new}} = \mathbf{U}_{[t]} - \mathbf{W}_{[t]} \mathbf{S}_{[t]}^0 \in \mathbb{R}^{C \times d_v}$；
2. **块间读出 + 块内因果注意力并行合成**：
   $$\mathbf{O}_{[t]} = \underbrace{(\boldsymbol{\Gamma} \odot \mathbf{Q}_{[t]}) \mathbf{S}_{[t]}^0}_{\text{Inter-chunk GEMM}} + \underbrace{\mathbf{A}_{qk} \mathbf{V}_{\text{new}}}_{\text{Intra-chunk GEMM}}, \qquad (\mathbf{A}_{qk})_{i, j} = \mathbb{I}[i \ge j]\, \mathbf{q}_i^\top \operatorname{Diag}\!\big(\exp(\mathbf{g}_i - \mathbf{g}_j)\big) \mathbf{k}_j$$
   $$\mathbf{S}_{[t+1]}^0 = \operatorname{Diag}(\boldsymbol{\gamma}^C)\mathbf{S}_{[t]}^0 + \big(\boldsymbol{\Gamma}^{\cdot \to C} \odot \mathbf{K}_{[t]}\big)^\top \mathbf{V}_{\text{new}}$$

#### 2.2 为什么 KDA 相比通用 DPLR 算子提速约 $100\%$？

若采用一般化的**对角加低秩（Diagonal-Plus-Low-Rank, DPLR）**转移矩阵 $\mathbf{S}_t = (\operatorname{Diag}(\boldsymbol{\alpha}_t) - \mathbf{a}_t \mathbf{b}_t^\top)\mathbf{S}_{t-1} + \mathbf{k}_t \mathbf{v}_t^\top$（其中 $\mathbf{a}_t, \mathbf{b}_t, \mathbf{k}_t$ 彼此独立，如 DeltaProduct / RWKV-7 一般形式），分块展开时会出现除以累积衰减项 $1 / \boldsymbol{\Gamma}$ 的不稳定商，迫使内核在 FP32 下引入额外的**次级分块（Secondary Chunking）**，且需要分别针对 $\mathbf{a}_t$ 与 $\mathbf{k}_t$ 构建两套不同的块内转移与读出矩阵。KDA 通过代数重参数化**将低秩擦除项的双端严格绑定到同一键向量 $\mathbf{k}_t$**（即令 $\mathbf{D} = \operatorname{Diag}(\boldsymbol{\alpha}_t), \mathbf{a}_t = \beta_t \mathbf{k}_t, \mathbf{b}_t = \mathbf{k}_t \odot \boldsymbol{\alpha}_t$），把次级分块矩阵计算从 4 个削减为 2 个，并直接消除了块间/块内阶段约 3 次冗余矩阵乘法；配合 `safe_gate` 下界截断（如将对数门控钳制在 $[-5, 0)$ 使单步最小衰减 $\ge e^{-5} \approx 0.0067$），可直接启用 $M=16$ 半精度 Tensor Core 指令，实测内核吞吐较通用 DPLR 提升约一倍。

---

### 3. Qwen3-Next 与 Kimi Linear 的 $3:1$ 混合架构、NoPE 解耦与推理状态管理

#### 3.1 为什么工业界收敛到 $3:1$ 层间交替（Layerwise Interleaving）与分组值注意力（GVA）？

尽管 GDN 与 KDA 显著提升了有限状态记忆的利用率，但从信息论看，形状固定的二维状态矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$（例如 $128 \times 128$）至多只能正交无损存储 $\min(d_k, d_v)$ 个独立键值关联——当上下文增长到 `128K` 乃至 `1M` Token 且需要逐字回溯任意历史细节（如长文档多针检索、跨文件精确 UUID/代码行引用）时，纯线性层依然存在压缩有损瓶颈。

因此，**Qwen3-Next**（`80B-A3B`，48 层）与 **Kimi Linear**（`48B-A3B`，5.7T Token 预训练）不约而同收敛到了 **$3:1$ 层间均匀混合拓扑**：每 4 个 Decoder Block 为一组，前 3 层采用固定状态的线性门控增量层（GDN 或 KDA），第 4 层放置 1 层全局 Softmax 注意力（Qwen3-Next 采用带 SDPA Sigmoid 输出门控与 `partial_rotary_factor=0.25` 的 GQA；Kimi Linear 采用全局 Full MLA），层内配套高稀疏 MoE 与分组值注意力（**GVA, Grouped Value Attention**，如 `num_k_heads=16, num_v_heads=32`，多个值头共享同一查询/键头以倍增状态矩阵总容量）：

```text
Input Tokens ──► [ Block 4m+1 : KDA / GDN (Fixed State S + 4-tap Conv) + Sparse MoE ]
             ──► [ Block 4m+2 : KDA / GDN (Fixed State S + 4-tap Conv) + Sparse MoE ]
             ──► [ Block 4m+3 : KDA / GDN (Fixed State S + 4-tap Conv) + Sparse MoE ]
             ──► [ Block 4m+4 : Global Attention (NoPE Full MLA / Gated GQA, Paged KV) + Sparse MoE ]
```

相比在同一层内混用不同类型头的层内混合（Headwise Hybrid），**层间交替（Layerwise Hybrid）**既避免了异构算子同层同步的短板效应（Straggler Effect），又直接把全局 KV Cache 层数砍掉 $75\%$，在 `1M` 上下文解码时将单步输出延迟（TPOT）降低达 $6\times$ 以上。

#### 3.2 为什么 Kimi Linear 能在所有全局 MLA 层彻底移除位置编码（NoPE）？

标准自注意力本身对输入排列置换不变（Permutation-Invariant），必须依赖 RoPE 注入相对位置偏置：
$$s_{t, i}^{\text{RoPE}} = \mathbf{q}_t^\top \Big(\prod_{j=i+1}^{t} \mathbf{R}_j\Big) \mathbf{k}_i$$
而在 KDA 层中，展开状态递推后的等效注意力权重天然具备完全同构的**数据依赖转移矩阵连乘结构**：
$$\mathbf{o}_t = \sum_{i=1}^{t} \left(\mathbf{q}_t^\top \Big(\prod_{j=i+1}^{t} \operatorname{Diag}(\boldsymbol{\alpha}_j)(\mathbf{I} - \beta_j \mathbf{k}_j \mathbf{k}_j^\top)\Big) \mathbf{k}_i\right) \mathbf{v}_i$$
由于矩阵乘法不可交换（$\mathbf{A}_2 \mathbf{A}_1 \ne \mathbf{A}_1 \mathbf{A}_2$），且通道级门控 $\operatorname{Diag}(\boldsymbol{\alpha}_j)$ 赋予不同维度多尺度的指数衰减率，前 3 层 KDA 已经充当了表达能力极强的**可学习上下文感知位置编码器（Learnable Position & Recency Operator）**。因此，Kimi Linear 在第 4 层全局 MLA 上直接采用 **NoPE（No Position Encoding）**，一举收获两大工程红利：
1. **推理期无缝退化为纯 MQA（Multi-Query Attention）**：在原版 DeepSeek MLA 中，为了兼容位置敏感性，不得不额外拆分并缓存未压缩的解耦旋转位置键 $\mathbf{k}_t^R \in \mathbb{R}^{d_r}$（通常 $d_r = 64$）；移除 RoPE 后，全局 MLA 层无需保存任何解耦位置分量，解码期权重吸收后 $100\%$ 等价于只读单一共享潜在向量 $\mathbf{c}_t^{KV} \in \mathbb{R}^{d_c}$ 的纯 MQA 核，进一步压缩 KV 体积与访存带宽！
2. **免除超长上下文 RoPE 外推调参**：彻底告别从 `4K/32K` 扩展至 `1M` 上下文时繁琐的 RoPE 基频调整（Base Frequency Scaling）或 YaRN 温度修补。

#### 3.3 异构双态推理引擎（Paged KV + 固定步进状态槽）与回滚协同

在 vLLM / SGLang 等推理引擎中服务 $3:1$ 混合模型时，两类层遵循截然不同的状态生命周期：
- **全局注意力层（$1/4$ 层数）**：维护随序列长度 $T$ 线性增长的按页分配 `Paged KV Cache`；
- **GDN / KDA 线性层（$3/4$ 层数）**：每层仅需一块与序列长度无关的**定长状态槽**，包含形状为 `[HV, d_k, d_v]` 的递归矩阵 `recurrent_state`（通常置于 FP32/BF16）以及形状为 `[conv_dim, kernel_size - 1]`（$4-1=3$ 个历史时间步）的因果短卷积缓存 `conv_state`。
- **Prefix Caching 与投机解码（Speculative Decoding）回滚**：由于 `recurrent_state` 是原地覆写（In-place Mutation）的有损累积态，无法像 KV Cache 那样仅靠移动块指针回退到任意历史 Token。工程上需按块边界（如每隔 `256` 或 `512` Token）异步保存稀疏状态快照用于前缀复用；而在 MTP / EAGLE 投机解码验证阶段，需为每个请求维护一份轻量级草稿前备份槽（单请求 36 层 KDA 状态仅约 `36 MiB`），或是利用 WY 分块算子一次性并行验证 $K$ 个候选草稿 Token 后，仅从最后一个被接受位置 $t_{\text{accept}}$ 提交对应的精确中间状态。

---

### 4. 标准库仿真验证：键值精确覆写、WY 分块并行等价性与负特征值状态追踪

下面的自包含 Python 3 标准库脚本完整实现了 KDA / GDN 的逐词元递推、基于紧凑 WY 表示与 UT 前向代入求逆的分块并行算法，并定量对比了 Mamba 式标量衰减与增量法则的键值覆写精度、负特征值（$\beta=2$）奇偶校验追踪以及 `1M` 上下文 $3:1$ 混合缓存账本：

```python
import math
import random
from typing import List, Tuple

Vec = List[float]
Mat = List[List[float]]


def zeros(r: int, c: int) -> Mat:
    return [[0.0] * c for _ in range(r)]


def l2norm(v: Vec, eps: float = 1e-12) -> Vec:
    inv = 1.0 / math.sqrt(sum(x * x for x in v) + eps)
    return [x * inv for x in v]


def dot(a: Vec, b: Vec) -> float:
    return sum(x * y for x, y in zip(a, b))


def matmul(A: Mat, B: Mat) -> Mat:
    r, m, c = len(A), len(B), len(B[0])
    out = zeros(r, c)
    for i in range(r):
        for k in range(m):
            aik = A[i][k]
            for j in range(c):
                out[i][j] += aik * B[k][j]
    return out


def transpose(A: Mat) -> Mat:
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]


def solve_unit_lower(L: Mat, B: Mat) -> Mat:
    """Forward substitution for (I + StrictTril(A)) X = B (UT transform solver)."""
    n, d = len(L), len(B[0])
    X = zeros(n, d)
    for i in range(n):
        for col in range(d):
            acc = B[i][col]
            for j in range(i):
                acc -= L[i][j] * X[j][col]
            X[i][col] = acc
    return X


def recurrent_kda(
    Q: Mat, K: Mat, V: Mat, G_log: Mat, beta: Vec
) -> Tuple[Mat, Mat]:
    """Reference token-by-token KDA / GDN (GDN is the special case where G_log[t] is constant across d_k)."""
    T, dk, dv = len(Q), len(Q[0]), len(V[0])
    scale = dk ** -0.5
    S = zeros(dk, dv)  # State S_t in R^{d_k x d_v}: S_t = (I - beta_t k_t k_t^T) Diag(exp(g_t)) S_{t-1} + beta_t k_t v_t^T
    O = zeros(T, dv)
    for t in range(T):
        qt = [x * scale for x in Q[t]]
        kt, vt, gt, bt = K[t], V[t], G_log[t], beta[t]
        # 1) Fine-grained channel decay: S_tilde = Diag(exp(g_t)) S_{t-1}
        for r in range(dk):
            dec = math.exp(gt[r])
            for c in range(dv):
                S[r][c] *= dec
        # 2) Delta rule residual: delta_v = beta_t * (v_t - S_tilde^T k_t)
        pred_v = [sum(kt[r] * S[r][c] for r in range(dk)) for c in range(dv)]
        for r in range(dk):
            for c in range(dv):
                S[r][c] += kt[r] * bt * (vt[c] - pred_v[c])
        # 3) Query readout: o_t = S_t^T q_t
        O[t] = [sum(qt[r] * S[r][c] for r in range(dk)) for c in range(dv)]
    return O, S


def chunkwise_wy_kda(
    Q: Mat, K: Mat, V: Mat, G_log: Mat, beta: Vec, chunk_size: int = 4
) -> Tuple[Mat, Mat]:
    """Chunkwise parallel KDA/GDN via WY representation and UT triangular solve (matches fla/transformers)."""
    T, dk, dv = len(Q), len(Q[0]), len(V[0])
    assert T % chunk_size == 0
    scale = dk ** -0.5
    S = zeros(dk, dv)
    O = zeros(T, dv)

    for c_start in range(0, T, chunk_size):
        Qc = [[x * scale for x in Q[c_start + i]] for i in range(chunk_size)]
        Kc = [K[c_start + i] for i in range(chunk_size)]
        Vc = [V[c_start + i] for i in range(chunk_size)]
        Gc = [G_log[c_start + i] for i in range(chunk_size)]
        bc = [beta[c_start + i] for i in range(chunk_size)]

        # Cumulative log-decay within chunk: cum_g[i][r] = sum_{s=0..i} g_s[r]
        cum_g = zeros(chunk_size, dk)
        for i in range(chunk_size):
            for r in range(dk):
                cum_g[i][r] = (cum_g[i - 1][r] if i > 0 else 0.0) + Gc[i][r]

        # Build unit lower-triangular UT system: L[i, j] = beta_i * (k_i^T Diag(exp(cum_g[i] - cum_g[j])) k_j) for i > j
        L = zeros(chunk_size, chunk_size)
        for i in range(chunk_size):
            L[i][i] = 1.0
            for j in range(i):
                L[i][j] = bc[i] * sum(
                    Kc[i][r] * math.exp(cum_g[i][r] - cum_g[j][r]) * Kc[j][r] for r in range(dk)
                )

        # Solve UT linear system for pseudo-values U and cumulative-decay keys W
        V_beta = [[bc[i] * Vc[i][col] for col in range(dv)] for i in range(chunk_size)]
        K_dec_beta = [[bc[i] * math.exp(cum_g[i][r]) * Kc[i][r] for r in range(dk)] for i in range(chunk_size)]
        U = solve_unit_lower(L, V_beta)       # [C, dv]
        W = solve_unit_lower(L, K_dec_beta)   # [C, dk]

        # Intra-chunk causal attention matrix A_qk[i, j] for i >= j
        A_qk = zeros(chunk_size, chunk_size)
        for i in range(chunk_size):
            for j in range(i + 1):
                A_qk[i][j] = sum(
                    Qc[i][r] * math.exp(cum_g[i][r] - cum_g[j][r]) * Kc[j][r] for r in range(dk)
                )

        # Inter-chunk read + intra-chunk parallel matmul with delta-corrected pseudo-values (U - W @ S)
        WS = matmul(W, S)
        V_new = [[U[i][col] - WS[i][col] for col in range(dv)] for i in range(chunk_size)]
        Q_dec = [[Qc[i][r] * math.exp(cum_g[i][r]) for r in range(dk)] for i in range(chunk_size)]
        O_inter = matmul(Q_dec, S)
        O_intra = matmul(A_qk, V_new)
        for i in range(chunk_size):
            O[c_start + i] = [O_inter[i][col] + O_intra[i][col] for col in range(dv)]

        # Chunk-level state transition to S_{[t+1]}
        K_to_end = [
            [Kc[i][r] * math.exp(cum_g[chunk_size - 1][r] - cum_g[i][r]) for r in range(dk)]
            for i in range(chunk_size)
        ]
        S_add = matmul(transpose(K_to_end), V_new)
        for r in range(dk):
            end_dec = math.exp(cum_g[chunk_size - 1][r])
            for col in range(dv):
                S[r][col] = S[r][col] * end_dec + S_add[r][col]

    return O, S


# --- Experiment 1: Associative Recall Overwrite & Channel-Selective Retention ---
# Orthogonal unit keys k0=[1,0], k1=[0,1]; overwrite k0: v_old -> v_new while keeping k1 intact
k0, k1 = [1.0, 0.0], [0.0, 1.0]
v_old, v_keep, v_new = [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]

# Mamba2-like uniform decay (alpha=0.5) without delta subtraction vs Delta rule (alpha=1.0, beta=1.0)
S_mamba = [[0.5 * (0.5 * k0[r] * v_old[c] + k1[r] * v_keep[c]) + k0[r] * v_new[c] for c in range(2)] for r in range(2)]
_, S_delta = recurrent_kda(
    Q=[k0, k1, k0], K=[k0, k1, k0], V=[v_old, v_keep, v_new], G_log=[[0.0, 0.0]] * 3, beta=[1.0, 1.0, 1.0]
)
read_mamba_k0 = [sum(k0[r] * S_mamba[r][c] for r in range(2)) for c in range(2)]  # Polluted by 0.25 * v_old!
read_delta_k0 = [sum(k0[r] * S_delta[r][c] for r in range(2)) for c in range(2)]  # Exact [-1.0, 0.0]!
assert abs(read_mamba_k0[0] - (-0.75)) < 1e-9 and abs(read_delta_k0[0] - (-1.0)) < 1e-9

# KDA channel-wise decay vs GDN scalar decay: erase channel 0 (g0=-8.0) while preserving channel 1 (g1=0.0)
_, S_kda_erase = recurrent_kda(
    Q=[k0, k1, [0.0, 0.0]], K=[k0, k1, [0.0, 0.0]], V=[v_old, v_keep, [0.0, 0.0]],
    G_log=[[0.0, 0.0], [0.0, 0.0], [-8.0, 0.0]], beta=[1.0, 1.0, 0.0]
)
assert abs(S_kda_erase[0][0]) < 1e-3 and abs(S_kda_erase[1][1] - 1.0) < 1e-9

# --- Experiment 2: Exact Equivalence of Recurrent vs Chunkwise WY Parallel Algorithm ---
rng = random.Random(42)
T_seq, dk_dim, dv_dim = 12, 4, 3
Q_rand = [l2norm([rng.gauss(0, 1) for _ in range(dk_dim)]) for _ in range(T_seq)]
K_rand = [l2norm([rng.gauss(0, 1) for _ in range(dk_dim)]) for _ in range(T_seq)]
V_rand = [[rng.gauss(0, 1) for _ in range(dv_dim)] for _ in range(T_seq)]
G_rand = [[-rng.uniform(0.05, 0.6) for _ in range(dk_dim)] for _ in range(T_seq)]
beta_rand = [rng.uniform(0.2, 1.8) for _ in range(T_seq)]  # Includes beta > 1 (negative eigenvalue regime!)

O_rec, S_rec = recurrent_kda(Q_rand, K_rand, V_rand, G_rand, beta_rand)
O_chk, S_chk = chunkwise_wy_kda(Q_rand, K_rand, V_rand, G_rand, beta_rand, chunk_size=4)
max_o_err = max(abs(O_rec[t][c] - O_chk[t][c]) for t in range(T_seq) for c in range(dv_dim))
max_s_err = max(abs(S_rec[r][c] - S_chk[r][c]) for r in range(dk_dim) for c in range(dv_dim))
assert max_o_err < 1e-12 and max_s_err < 1e-12

# --- Experiment 3: Negative Eigenvalue (beta=2) Parity State-Tracking & 3:1 Hybrid Cache Budget ---
# Track parity of bit stream [1, 0, 1, 1, 0, 1] via 1D Householder reflection (1 - beta * k^2) = -1 when beta=2, k=1
bits = [1, 0, 1, 1, 0, 1]
state_parity = 1.0  # +1 => even ones seen, -1 => odd ones seen
trace_parity = []
for b in bits:
    beta_step = 2.0 if b == 1 else 0.0  # Eigenvalue (1 - 2*1) = -1 flips sign; beta in (0, 1) can NEVER flip sign!
    state_parity = (1.0 - beta_step * 1.0) * state_parity
    trace_parity.append(int(state_parity))
assert trace_parity == [-1, -1, 1, -1, -1, 1]

# 48-layer hybrid memory budget at L = 1,048,576 (1M) tokens, BF16 (2 bytes):
# Full MLA (48 layers, compressed d_c=512 + d_r=64 = 576/tok) vs 3:1 Kimi Linear (36 KDA NoPE-MLA: d_c=512/tok + fixed S)
L_ctx = 1_048_576
full_mla_mib = (48 * L_ctx * 576 * 2) / (1024 ** 2)
hybrid_mla_kv_mib = (12 * L_ctx * 512 * 2) / (1024 ** 2)  # 12 NoPE MLA layers drop d_r=64 RoPE tail!
hybrid_kda_state_mib = (36 * 32 * 128 * 128 * 2) / (1024 ** 2)  # 36 KDA layers, HV=32, 128x128 fixed state
hybrid_total_mib = hybrid_mla_kv_mib + hybrid_kda_state_mib
saving_pct = (1.0 - hybrid_total_mib / full_mla_mib) * 100.0
assert saving_pct > 77.0 and hybrid_kda_state_mib < 40.0

print(f"Associative overwrite k0 readout: Mamba-decay={read_mamba_k0}, Delta={read_delta_k0}")
print(f"KDA selective channel erase: S[0,0]={S_kda_erase[0][0]:.6f}, S[1,1]={S_kda_erase[1][1]:.6f}")
print(f"Chunkwise WY vs Recurrent max diff: out={max_o_err:.2e}, state={max_s_err:.2e}")
print(f"Householder beta=2 parity trace on {bits}: {trace_parity}")
print(
    f"1M-token cache (BF16): Full-MLA={full_mla_mib:.1f} MiB vs 3:1 KDA+NoPE-MLA={hybrid_total_mib:.1f} MiB "
    f"(KDA fixed state={hybrid_kda_state_mib:.1f} MiB, saved {saving_pct:.2f}%)"
)
print("All Gated DeltaNet, WY chunkwise solver, negative-eigenvalue parity, and Kimi Linear hybrid checks passed.")
```

```text
Associative overwrite k0 readout: Mamba-decay=[-0.75, 0.0], Delta=[-1.0, 0.0]
KDA selective channel erase: S[0,0]=0.000335, S[1,1]=1.000000
Chunkwise WY vs Recurrent max diff: out=2.22e-16, state=2.78e-16
Householder beta=2 parity trace on [1, 0, 1, 1, 0, 1]: [-1, -1, 1, -1, -1, 1]
1M-token cache (BF16): Full-MLA=55296.0 MiB vs 3:1 KDA+NoPE-MLA=12324.0 MiB (KDA fixed state=36.0 MiB, saved 77.71%)
All Gated DeltaNet, WY chunkwise solver, negative-eigenvalue parity, and Kimi Linear hybrid checks passed.
```
---

## 延伸 / 追问

**追问 1：为什么在 `fla` 与 `Qwen3NextGatedDeltaNet` 的实现中，关闭 `q, k, v` 前置的因果短卷积（`ShortConvolution, kernel_size=4`）会导致模型困惑度与联想检索能力显著崩塌（源码甚至专门打出了 `UserWarning: ShortConvolution is crucial to the performance`）？**
1. **构造局部 $n$-gram 诱导头（Induction Head）匹配键**：单步线性投影 $\mathbf{k}_t = \mathbf{W}_k \mathbf{x}_t$ 仅编码当前孤立词元的特征；而在自然语言的键值检索任务（如前文出现 `[姓名][：][尧哥]`、后文提问 `[姓名][：]` 预测 `[尧哥]`）中，真正的“检索键”往往跨越连续 $2 \sim 4$ 个词元边界。深度可分离因果短卷积（`conv_size=4` + `SiLU`）以极低开销将相邻 4 个词元的上下文融合进同一个 $\mathbf{k}_t$ 与 $\mathbf{q}_t$ 中，使单步矩阵状态无需耗费多层传递即可直接完成多词元短语级精确匹配与覆写。
2. **打破同词异境的键方向退化**：高频功能词（如冒号、引号、赋值号 `=`）在长文本中成百上千次重复出现。若无前置短卷积注入前序局部语境，所有 `=` 都会映射到几乎重合的单位键向量 $\mathbf{k}_t$，导致增量法则在同一方向上反复互相擦除覆盖；融合局部窗口后，结构体字段 `a =` 与 `b =` 在高维超球面上自然正交分离。

**追问 2：单步 Gated DeltaNet 每个 Token 只做一次秩-1 Householder 更新，若单步信息量很大（例如代码解释器一步需要同时更新多个状态槽），有什么办法在不牺牲并行度的前提下提升单步状态转移矩阵的秩？**
1. **DeltaProduct（每词元 $n_h$ 重 Householder 乘积）**：Siems et al.（2025）提出在单个时间步 $t$ 内为每个输入词元生成 $n_h$ 组键值与步长 $\{(\mathbf{k}_{t, j}, \mathbf{v}_{t, j}, \beta_{t, j})\}_{j=1}^{n_h}$，执行连乘状态转移 $\mathbf{S}_t = \big(\prod_{j=1}^{n_h} (\mathbf{I} - \beta_{t, j}\mathbf{k}_{t, j}\mathbf{k}_{t, j}^\top)\big)\mathbf{S}_{t-1} + \dots$。关键工程洞见在于：**在序列轴上展开成一个长度为 $n_h \cdot T$ 的虚拟交错序列后，它依然是标准秩-1 Householder 连乘**，无需重写底层算子即可直接复用现有的紧凑 WY 分块并行内核（块长 $C$ 覆盖 $C / n_h$ 个真实词元），灵活调节单步表达力与 FLOPs 的帕累托前沿。
2. **输出侧门控归一化（`FusedRMSNormGated`）协同稳态**：无论单步秩为 $1$ 还是 $n_h$，状态读出 $\mathbf{o}_t = \mathbf{S}_t^\top \mathbf{q}_t$ 后均需通过头级 `RMSNorm` 并乘上输入依赖的门控向量（GDN 默认 `Swish/SiLU`，KDA 采用低秩 `Sigmoid` 门控）。当当前词元无需从线性记忆读取任何历史（如句首标点）时，输出门直接置零，相当于为矩阵记忆提供了免写回污染的“空读出（Null Readout）”旁路，从根源抑制了类似 Softmax 注意力的汇聚噪声。

**追问 3：在长程 Agent 强化学习（RL Rollout）或多轮超长工具交互中，当把预训练全注意力模型平滑蒸馏/继续训练迁移为 GDN / KDA 混合模型时，为什么训练批次中的变长样本拼接（Sequence Packing）必须显式传入 `cu_seqlens` 隔离状态？**
1. **递归状态的跨文档污染比因果掩码漏检更隐蔽**：在标准 FlashAttention varlen 模式下，只要注意力掩码阻断跨样本 `QK` 内积即可；但在 GDN / KDA 的分块并行核（`chunk_gated_delta_rule` / `chunk_kda`）与前置 `causal_conv1d` 中，一个微块（`chunk_size=64`）很可能恰好横跨样本 A 的末尾与样本 B 的开头！若未传入累积序列边界 `cu_seqlens` 在样本交界处强制清零 `conv_state`（前 3 步滑窗残留）与 `recurrent_state` $\mathbf{S}$，样本 A 的状态矩阵会携带非零特征长驱直入样本 B，造成严重的训练分布泄漏（评估单条推理时无前序样本而训推失配）。
2. **非对齐尾块的混合调度（Chunk + Recurrent Split）**：如 `transformers` 中 `Qwen3NextGatedDeltaNet.forward` 所示，当推理或评测遇到无法整除 `chunk_size` 的不规则上下文长度时，工程上既可以右侧补零并在边界截断，也可以先将整块前缀切片送入高吞吐 `chunk` 内核算出中间态，再将剩余不足一个块的尾序列切入无填充开销的 `fused_recurrent` 内核顺序推进，兼顾预填充算力利用率与精确状态交接。

---

## 常见误区

- **误区一：“Gated DeltaNet 包含矩阵状态递推 $\mathbf{S}_t = f(\mathbf{S}_{t-1})$，而且转移矩阵是非对角的 $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$，所以训练时只能按时间步串行跑 RNN，没法用 GPU Tensor Core 并行。”**
  事实：**非对角秩-1 Householder 连乘完全可以通过紧凑 WY 表示与 UT 下三角求逆分块并行化！** 将序列切成 $C=64$ 的块后，块内耦合被浓缩为一个仅 $64 \times 64$ 的单位下三角线性系统前向代入，其余主体开销全部转化为规整的高算术强度矩阵乘法（GEMM），在 H100/B200 上的长序列训练吞吐显著超越标准 FlashAttention。
- **误区二：“Mamba-2 已经有数据依赖的衰减门 $\alpha_t$，遇到需要修改的旧信息把 $\alpha_t$ 调小忘掉再写新的就行，没必要引入复杂的 Delta Rule 减法项。”**
  事实：**标量衰减 $\alpha_t \mathbf{S}_{t-1}$ 是对整个矩阵记忆的无差别同比例缩水！** 若状态矩阵里同时存有 50 个仍需保留的变量绑定，为了擦除其中 1 个被重赋值的变量而令 $\alpha_t \to 0$，会把其余 49 个有效记忆一并清空；反之若令 $\alpha_t \to 1$ 保住旧记忆，直接外积累加又会导致新旧值叠加串扰。只有引入 $-\beta_t (\mathbf{S}_{t-1}^\top \mathbf{k}_t)$ 增量纠错项，才能在 $\alpha_t \approx 1$ 守护全局记忆的同时，像外科手术一样单独擦除并覆写 $\mathbf{k}_t$ 这一维子空间。
- **误区三：“既然 KDA / GDN 在 `1M` 长上下文上解码快 $6$ 倍且省了 $75\%$ KV Cache，那就应该把所有层都换成纯线性层，保留 $1/4$ 的全局注意力只是历史包袱。”**
  事实：**固定维状态矩阵的秩与比特容量受维度硬约束（如 $128 \times 128$ 状态无法无损记住上万个随机 UUID 细节）！** 纯线性架构在摘要归纳、状态追踪与近邻建模上表现优异，但在精确复制任意远距离原始词元的“大海捞针”检索上存在信息论瓶颈。$3:1$ 混合架构让 $75\%$ 的 KDA/GDN 层承担位置编码、局部混合与持续工作记忆，仅留 $25\%$ 的全局注意力（如 NoPE MLA）专门负责高精度跨全局随机寻址，是目前兼顾质量上界与吞吐成本的最优解。

---

## 参考

- 选题线索：[WeThinkIn/AIGC-Interview-Book（`大模型基础/07_模型拆解：跨周期技术拆解.md` 与 `数学&物理本质原理基础/03_大模型与多模态最新数学专题.md` q-031）](https://github.com/WeThinkIn/AIGC-Interview-Book/blob/6a0137ef2708bc4da0140bb2961d415c9309b729/%E5%A4%A7%E6%A8%A1%E5%9E%8B%E5%9F%BA%E7%A1%80/07_%E6%A8%A1%E5%9E%8B%E6%8B%86%E8%A7%A3%EF%BC%9A%E8%B7%A8%E5%91%A8%E6%9C%9F%E6%8A%80%E6%9C%AF%E6%8B%86%E8%A7%A3.md)（固定 commit `6a0137ef`），结合原论文与官方开源内核源码交叉核实。
- Yang, Kautz & Hatamizadeh (MIT & NVIDIA), [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464)（ICLR 2025, `arXiv:2412.06464v3`）与 Yang et al., [Parallelizing Linear Transformers with the Delta Rule over Sequence Length](https://arxiv.org/abs/2406.06484)（NeurIPS 2024, `arXiv:2406.06484v6`）：门控增量法则在线学习推导、S-NIAH 消融与扩展 WY 分块并行算法。
- Kimi Team (Moonshot AI), [Kimi Linear: An Expressive, Efficient Attention Architecture](https://arxiv.org/abs/2510.26692)（`arXiv:2510.26692v2`）与 [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear/blob/8c1d85eb6b5f8fcefb15758691b0ce50b0827ce3/README.md)（固定 commit `8c1d85eb`）：KDA 通道级对角门控、受限 DPLR 效率优化与 $3:1$ KDA + NoPE MLA 混合架构。
- Grazzi et al., [Unlocking State-Tracking in Linear RNNs Through Negative Eigenvalues](https://arxiv.org/abs/2411.12537)（ICLR 2025, `arXiv:2411.12537v5`）：$\beta_t \in (0, 2)$ 广义 Householder 负特征值解锁奇偶校验与群置换状态追踪定理。
- 官方内核与模型实现：[fla-org/flash-linear-attention (`fla/layers/gated_deltanet.py`, `fla/layers/kda.py`, `fla/ops/kda/naive.py`)](https://github.com/fla-org/flash-linear-attention/blob/416f41794cb9aca07dadcfd6b081657c73d16bc5/fla/layers/kda.py)（固定 commit `416f4179`）与 [huggingface/transformers (`src/transformers/models/qwen3_next/modular_qwen3_next.py`)](https://github.com/huggingface/transformers/blob/ce585bcca5668ab1f2adfa4ead7de6458e8e6819/src/transformers/models/qwen3_next/modular_qwen3_next.py)（固定 commit `ce585bcc`）（核查日期：2026-12-03）。
