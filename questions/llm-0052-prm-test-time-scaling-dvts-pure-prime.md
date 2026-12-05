---
id: llm-0052
title: 过程奖励模型（PRM vs ORM）与测试时扩展（DVTS、Implicit PRM / PRIME 与 PURE 最小形式信用分配）是如何协同突破长链推理验证、多样性坍缩与奖励黑客瓶颈的？
category: llm
tags: [process-reward-model, test-time-scaling, dvts, implicit-prm, pure, reward-hacking]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型后训练与奖励建模面试题库（Question406/LLM-interview-handbook 与 adongwanai/AgentGuide PRM vs ORM 专题）扩展改编；Let's Verify Step by Step（arXiv:2305.20050）、Math-Shepherd（arXiv:2312.08935）、Compute-Optimal TTS（arXiv:2408.03314 / arXiv:2502.06703）、Implicit PRM & PRIME（arXiv:2412.01981 / arXiv:2502.01456）、PURE（arXiv:2504.15275）及官方源码核实（见参考）
status: published
updated: 2026-12-06
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-06
    updated: 2026-12-06
---

## 问题

在复杂数学推导、代码生成与多步工具调用推理中，仅验证最终答案的结果奖励模型（Outcome Reward Model, **ORM**）或规则校验器面临严重的“过程错但碰巧蒙对（False Positive）”与长链稀疏信用分配难题；然而直接引入过程奖励模型（Process Reward Model, **PRM**），又会遭遇昂贵的步骤级标注成本、测试时树搜索的候选同质化坍缩，以及强化学习后训练中的灾难性奖励黑客（Reward Hacking，如 DeepSeek-R1 报告指出的神经 PRM 训练失败现象）。围绕从 **自动过程监督构建（MC 采样 vs 隐式 PRM）$\to$ 计算最优测试时扩展搜索（BoN / Beam Search / DVTS）$\to$ 过程监督 RL 防黑客信用分配（PURE / PRIME）** 的核心机制，请回答以下三个递进问题：

1. **过程监督数据构建与隐式 PRM（Implicit PRM / PRIME）的数学机制**：对比人工步骤标注（`PRM800K`）、蒙特卡洛（MC）续写采样（`Math-Shepherd` 软/硬估计与 `OmegaPRM` 二分定位首错）各自学到的真实语义与系统性偏差；为什么当把结果奖励参数化为策略模型与参考模型的对数似然比 $r_\theta(\mathbf{y}) := \beta \log \frac{\pi_\theta(\mathbf{y})}{\pi_{\text{ref}}(\mathbf{y})}$ 时，仅用响应级（Outcome）二元标签训练交叉熵 ORM 就能零成本自动获得步骤级/词元级 **Implicit PRM**？请给出前缀指数平均 $Q$ 值恒等式证明，并说明 `PRIME` 如何在在线 RL 中同步更新 PRM 以消除分布偏移。
2. **计算最优测试时扩展（Compute-Optimal Test-Time Scaling, TTS）与 DVTS 搜索算法**：在固定推理预算 $N$ 下，请对比并行 **Best-of-N（BoN / Weighted Majority Voting）**、步骤级 **PRM Beam Search** 与 **多样化验证器树搜索（DVTS, Diverse Verifier Tree Search）** 的树扩展拓扑、步骤分数聚合算子（`min` / `prod` / `last`）及 KV Cache 前缀共享特性；为什么标准 PRM Beam Search 在简单/中等难度题或大预算 $N$ 下性能反而可能劣于 BoN，而 `DVTS` 如何通过独立子树隔离消除早期高分欺骗前缀引发的多样性坍缩？
3. **为什么直接把 PRM 接入标准求和型 RL 会立刻引发奖励黑客甚至训练崩塌，而 `PURE` 如何根治？** 请从误差界与梯度方向剖析传统折扣累加回报 $G_t^{\text{sum}} = \sum_{i=t}^n \gamma^{i-t} r_i^p$ 诱发的三类典型黑客行为（“只思考不解题”、“坍缩为单步巨长文本”与“零步礼貌废话早停”），推导 **PURE（NeurIPS 2025）** 的**最小形式信用分配（Min-Form Credit Assignment）**软最小温度变换公式 $r_i^{p*} = \text{softmax}(-r_i^p / T)_i \cdot r_i^p$、与步数无关的 $\epsilon$ 值函数误差上界，以及最大长度归一化的词元级留一法基线（Token-Level RLOO Baseline）。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-06

**现代推理模型中过程奖励建模与测试时扩展的核心工程范式，是“用对数似然比隐式分解绕开昂贵人工步骤标注、用难度感知的子树多样性隔离平衡测试时探索与剪枝、并用面向木桶短板的最小形式回报取代传统累积求和以封堵 RL 奖励黑客”：（1）过程信号获取上，Math-Shepherd 式蒙特卡洛（MC）采样实质评估的是“给定特定续写模型下的后缀可恢复性”而非“当前步骤本身的逻辑正确性”（易将后续能被强模型纠偏的错步误标为正），而 `Implicit PRM / PRIME` 利用自回归链式分解证明——只要将整句结果奖励参数化为 $r_\theta(\mathbf{y}) = \beta \sum_{i=1}^{|\mathbf{y}|} \log \frac{\pi_\theta(y_i \mid \mathbf{y}_{<i})}{\pi_{\text{ref}}(y_i \mid \mathbf{y}_{<i})}$，其前缀和 $q_\theta^t = \beta \log \mathbb{E}_{\pi_{\text{ref}}(\mathbf{y} \mid \mathbf{y}_{\le t})}[\exp(r_\theta(\mathbf{y})/\beta)]$ 天然构成未来结果回报的精确指数平均 $Q$ 函数，差分 $q_\theta^t - q_\theta^{t-1}$ 即为零步骤标注开销的稠密过程奖励，且可在 RL 训练期用最新在线采样与结果验证器实时微调防偏移；（2）测试时扩展（TTS）调度上，推理计算没有单一通吃策略——当题目对当前策略较难（低 `Pass@1`）时，步骤级 `PRM Beam Search` 靠及早剪除坏分支集中算力胜出；当题目较简单或预算 $N$ 较大时，全局 Top-$N/M$ 选择会使全部搜索束被少数“表面工整但末端死胡同”的同质高分前缀垄断，`DVTS` 将预算拆分为 $N/M$ 棵互不抢占的独立子树并在子树内局部选优扩展 $M$ 个子节点，兼顾前缀缓存（Prefix Caching）吞吐与候选多样性；（3）RL 后训练防黑客上，传统求和回报 $G_t^{\text{sum}}$ 将单步估计误差放大至 $\frac{\epsilon}{1-\gamma}$，且在末端答错时仍给前序套路化“思考步骤”赋予正总回报（诱导模型无限拉长空想），`PURE` 改以整条推理链的“最差步骤”定义目标 $\max \mathbb{E}[\min_i r_i^p]$，通过软最小重加权 $r_i^{p*} = \frac{\exp(-r_i^p / T)}{\sum_j \exp(-r_j^p / T)} r_i^p$ 在不改动框架累加循环的前提下将最差步骤及此前所有诱发步骤统一置为该短板负分、将值函数误差严格锁死在单步 $\epsilon$ 内，再配合按最大生成长度 $N_{\max}$ 归一化的词元级基线与少量（如 $10\%$）可验证结果奖励（VR）锚定，彻底消除单步合并与零步空答黑客。**

在深入推导前，建议结合题库内已有相关题目建立完整知识链路：关于多轮工具调用 Agent 后训练中的轨迹级与步骤级信用分配基础，请参阅 [llm-0004](llm-0004-agent-rl-credit-assignment.md)；关于基础解码采样（Greedy / Top-$p$ / 词元级 Beam Search）与上下文内推理策略（CoT / Self-Consistency）的适用边界，请参阅 [llm-0012](llm-0012-decoding-sampling-beam.md) 与 [llm-0013](llm-0013-in-context-reasoning-strategies.md)；关于 DPO 对数似然比隐式奖励推导、进阶偏好目标（KTO / SimPO）以及 LLM-as-a-Judge 评估器偏差校准，请参阅 [llm-0021](llm-0021-dpo-vs-ppo-preference-optimization.md)、[llm-0041](llm-0041-simpo-orpo-kto-ipo-preference-optimization.md) 与 [engineering-0013](engineering-0013-llm-as-judge-bias-calibration.md)；关于承载在线 RL 训推共卡重分片与异步采样更新的底层基础设施，请参阅 [engineering-0046](engineering-0046-rl-post-training-infra-hybridflow-mismatch-async.md)。

---

### 1. 过程监督标签来源辨析与隐式 PRM（Implicit PRM / PRIME）理论推导

#### 1.1 人工标注、蒙特卡洛（MC）树采样与共识过滤的语义边界

传统判别式 PRM（如在基础 LLM 顶层挂载二分类线性头，在每步分隔符如 `\n\n` 末尾词元处输出该步正确概率 $r_t^p \in [0, 1]$ 或正负类概率差 $p_+ - p_-$）的性能上限高度受制于步骤级训练标签的定义方式：

| 过程监督构建范式 | 代表工作 | 步骤标签数学定义 | 核心优势 | 内在估计偏差与失败模式（面试高频深挖点） |
| :--- | :--- | :--- | :--- | :--- |
| **专家人工逐步标注** | `PRM800K`（Lightman et al., `arXiv:2305.20050`） | 人工逐段标注 `{-1, 0, +1}`（定位首个逻辑/计算错误步） | 真正检验“当前步骤推导本身的数学合法性”，ProcessBench 定位首错精度高 | 标注成本极高；**绑定特定生成策略分布**，策略迭代升级后错误模式漂移即失效 |
| **蒙特卡洛续写估计** | `Math-Shepherd`（`arXiv:2312.08935`）、`OmegaPRM`（`arXiv:2406.06592`） | 从前缀 $s_{\le t}$ 采样 $K$ 条续写：硬标签 $\mathbb{I}[\exists j, y^{(j)} \text{ 对}]$，软标签 $\frac{1}{K}\sum_{j=1}^K \mathbb{I}[y^{(j)} \text{ 对}]$ | 全自动免人工；`OmegaPRM` 用二分查找定位首错步将每条轨迹查询复杂度降至 $\mathcal{O}(\log M)$ | **把“可恢复性（Recoverability）”混同于“步骤正确性”**：① 若续写模型很强能在后文自我纠错，错步会被误标为高分（假阳性）；② 若当前步是正确但高难的巧妙变形而弱续写模型接不住，好步会被误杀（假阴性） |
| **MC + Judge 共识过滤** | `Qwen2.5-Math-PRM`（Zhang et al., `arXiv:2501.07301`） | 仅保留 `MC 硬标签 == LLM-as-a-Judge 首个错误步判定` 一致的样本 | 剔除约 $60\%$ 伪正确推理轨迹，大幅提升步骤级错误定位 F1（ProcessBench） | 离线合成流水线重，仍难以在 RL 训练每一步零延迟在线重标 |
| **对数似然比隐式 PRM** | `Implicit PRM`（`arXiv:2412.01981`）、`PRIME`（`arXiv:2502.01456`） | 仅用响应级结果标签 $l \in \{0,1\}$ 训因果 LM，$r_\theta^t = \beta \log \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\text{ref}}(a_t \mid s_t)}$ | **零步骤标注成本**、天然摆脱显式切步符（`\n\n`）依赖，支持在线 RL 同步更新 | 依赖参考分布 $\pi_{\text{ref}}$ 支撑集覆盖，单独作离线重排时若长度跨度大需注意对数比累加尺度 |

#### 1.2 Implicit PRM 前缀 $Q$ 值精确恒等式与 PRIME 在线防偏移闭环

为什么完全不收集任何中间步骤标签、只用最终答案对错 $y_{\text{acc}} \in \{0, 1\}$ 训练一个 ORM，就能免费拿到精确的词元/步骤级 PRM？Yuan et al.（`arXiv:2412.01981`）与 Cui et al.（`PRIME`, `arXiv:2502.01456`）给出了严格数学证明：

设完整响应序列 $\mathbf{y} = (y_1, \dots, y_T)$，用因果语言模型 $\pi_\psi$（奖励模型参数）与冻结参考模型 $\pi_{\text{ref}}$ 的对数似然比参数化整条轨迹的结果奖励 $r_\psi(\mathbf{y}) := \beta \log \frac{\pi_\psi(\mathbf{y} \mid \mathbf{x})}{\pi_{\text{ref}}(\mathbf{y} \mid \mathbf{x})}$，并在响应级对错标签 $l \in \{0, 1\}$ 上直接最小化二元交叉熵损失（对应 `PRIME` 源码 `compute_ce_dpo_loss_rm`，在单提示单样本及类别不平衡下比 Bradley-Terry 成对损失数据效率更高）：
$$\mathcal{L}_{\text{CE}}(\psi) = -\mathbb{E}_{(\mathbf{x}, \mathbf{y}, l)} \Big[ l \log \sigma\big(r_\psi(\mathbf{y})\big) + (1 - l) \log \big(1 - \sigma(r_\psi(\mathbf{y}))\big) \Big]$$
定义前缀 $\mathbf{y}_{\le t}$ 处的累积对数似然比为 $q_\psi^t(\mathbf{y}_{\le t}) := \sum_{i=1}^t \beta \log \frac{\pi_\psi(y_i \mid \mathbf{x}, \mathbf{y}_{<i})}{\pi_{\text{ref}}(y_i \mid \mathbf{x}, \mathbf{y}_{<i})}$。对未来后缀 $\mathbf{y}_{>t} \sim \pi_{\text{ref}}(\cdot \mid \mathbf{x}, \mathbf{y}_{\le t})$ 计算整句回报 $r_\psi(\mathbf{y})$ 的指数平均（Soft Value / Log-Sum-Exp 期望）：
$$\beta \log \mathbb{E}_{\mathbf{y}_{>t} \sim \pi_{\text{ref}}(\cdot \mid \mathbf{x}, \mathbf{y}_{\le t})} \!\left[ \exp\!\left(\frac{1}{\beta} r_\psi(\mathbf{y})\right) \right] = \beta \log \sum_{\mathbf{y}_{>t}} \pi_{\text{ref}}(\mathbf{y}_{>t} \mid \mathbf{y}_{\le t}) \frac{\pi_\psi(\mathbf{y}_{\le t})}{\pi_{\text{ref}}(\mathbf{y}_{\le t})} \frac{\pi_\psi(\mathbf{y}_{>t} \mid \mathbf{y}_{\le t})}{\pi_{\text{ref}}(\mathbf{y}_{>t} \mid \mathbf{y}_{\le t})} = q_\psi^t(\mathbf{y}_{\le t}) + \beta \log \underbrace{\sum_{\mathbf{y}_{>t}} \pi_\psi(\mathbf{y}_{>t} \mid \mathbf{y}_{\le t})}_{= 1} = q_\psi^t(\mathbf{y}_{\le t})$$
这一恒等式揭示了两个极其深刻的工程结论：
1. **单次前向直出全部词元级过程奖励**：$q_\psi^t$ 精确等于前缀状态下的软 $Q$ 值，且当 $\beta \to \infty$ 时退化为 Math-Shepherd 式的期望软估计 $q_s^t = \mathbb{E}_{\pi_{\text{ref}}}[r_\psi(\mathbf{y})]$，当 $\beta \to 0^+$ 时逼近最优续写硬估计 $q_h^t = \max_{\mathbf{y}_{>t}} r_\psi(\mathbf{y})$。相邻时刻的差分 $r_\psi^t := q_\psi^t - q_\psi^{t-1} = \beta \log \frac{\pi_\psi(y_t \mid \mathbf{x}, \mathbf{y}_{<t})}{\pi_{\text{ref}}(y_t \mid \mathbf{x}, \mathbf{y}_{<t})}$ 天然就是第 $t$ 个词元（或对步内词元求和后的第 $j$ 步）的稠密过程奖励，**彻底省去了人为按换行符切步引发的边界投机漏洞**。
2. **PRIME 在线双模型协同进化**：离线固定 PRM 在 RL 后期必遭分布外（OOD）奖励黑客攻击。`PRIME` 用同一个初始 SFT 权重同时初始化策略 $\pi_\theta$ 与隐式 PRM $\pi_\psi$：每轮先过滤保留当前策略准确率处于 $[0.2, 0.8]$ 的高信息量提示词，用规则校验器拿到在线轨迹的真实二元结果标签 $r^o$，**当场用 $\mathcal{L}_{\text{CE}}$ 更新一次 $\pi_\psi$ 修补策略刚探出的新漏洞**，再将更新后的词元级隐式过程奖励与最终结果奖励分别经独立留一法基线（RLOO）去偏与折扣累加后融合更新策略 $\pi_\theta$，仅用 $1/10$ 数据即超越同尺寸重度蒸馏基线。

---

### 2. 计算最优测试时扩展（Compute-Optimal TTS）：BoN、PRM Beam Search 与 DVTS

在推理侧投入额外算力（Test-Time Compute）分为两正交轴：**串行自反式扩展**（如 DeepSeek-R1 / o1 在单个长思维链内自我回溯反思）与**外部验证器引导的并行/树搜索扩展**（Snell et al., `arXiv:2408.03314`；Beeching et al., Hugging Face `search-and-learn`；Liu et al., `arXiv:2502.06703`）。给定生成预算 $N$ 条轨迹与分支扩展因子 $M$，三种主流外部 TTS 搜索机制对比如下：

```text
预算 N=4, 扩展宽度 M=2 下的三种外部测试时扩展（TTS）树拓扑与多样性机制对比：

[Best-of-N / PRM-Vote]         [Global PRM Beam Search]             [DVTS (Diverse Verifier Tree Search)]
Prompt ──┬─► 完整轨迹 1 ──► 评分  Prompt ──┬─► 步1_a (0.94) ★ ┬─► 死胡同  Subtree 0 (M=2) ──┬─► 步1_a (0.94) ★ ─┬─► 叶1
         ├─► 完整轨迹 2 ──► 评分           ├─► 步1_b (0.92) ★ └─► 死胡同  (独立局部选优!)    └─► 步1_b (0.92) ✗  └─► 叶2
         ├─► 完整轨迹 3 ──► 评分           ├─► 步1_c (0.81) ✗ (好思路被杀!) Subtree 1 (M=2) ──┬─► 步1_c (0.81) ★ ─┬─► 正解!
         └─► 完整轨迹 4 ──► 评分           └─► 步1_d (0.70) ✗              (保住异构路径!)    └─► 步1_d (0.70) ✗  └─► 叶4
• 多样性最高，仅共享 Prompt KV    • 全局抢占 Top N/M：易被高分同质前缀垄断  • 切分 N/M 棵隔离子树：兼顾前缀剪枝与跨树多样性
```

1. **搜索拓扑与为何标准 Beam Search 在简单题/大预算下反而不如 BoN？**
   - **Best-of-N（BoN）与 PRM 加权投票（PRM-Vote）**：一次性独立并行采样 $N$ 条完整解答，用聚合算子（对照 `sal/utils/score.py`：**`min`** $\min_t r_t^p$ 抓逻辑短板、**`prod`** $\prod_t r_t^p$ 易受步数长度惩罚、**`last`** $r_n^p$ 结合过程上下文近似结果分）给每条轨迹打分；相比只挑最高分单条（`PRM-Max` 易受单个奖励模型幻觉离群分误导），**按相同最终答案分组对 PRM 聚合分求和的 `PRM-Vote`（Weighted Majority Voting）**在大 $N$ 下显著更稳健。
   - **PRM Beam Search 的同质化坍缩陷阱**：每步以双换行 `\n\n` 为界生成 $N$ 个候选步骤，**全局排序保留分数最高的 $N/M$ 个前缀**并各自克隆扩展 $M$ 个下一步（在支持 RadixAttention / APC 的引擎上天然共享存活前缀的 KV Cache）。在**高难问题（低 `Pass@1`）**上，绝大多数随机采样会在前几步算错，Beam Search 及时剪枝集中算力的收益巨大；但在**简单/中等难度问题或大预算 $N \ge 64$** 下，PRM 的局部打分偏好（Over-Criticism 或格式偏置）会导致前 $N/M$ 名全被措辞极其相似的同一种解题套路霸占——一旦该套路在后半程遇到代数死胡同，整束搜索全军覆没，反而不如保留独立探索多样性的 BoN！
   - **DVTS（Diverse Verifier Tree Search）的子树隔离解耦**：对照 `huggingface/search-and-learn` 的 `diverse_verifier_tree_search.py` 源码，DVTS 在初始时将预算硬切分为 **$N/M$ 棵完全独立的并行子树（Subtrees）**；每轮迭代每棵子树仅在自己内部采样的 $M$ 个候选下一步中用 PRM 挑出局部最优 `argmax` 推进，**不同子树之间绝不跨树横向抢占淘汰**（最后一轮保留全部 $M$ 个分支凑满 $N$ 个叶节点后再全局选优/投票）。这保证了即便子树 0 产出了 `0.94` 分的套路化前缀，也不会挤掉子树 1 中 `0.81` 分但直击本质的几何构造前缀。
2. **难度自适应计算最优路由（Compute-Optimal Scaling）与大小模型边界**：Snell et al. 证明按题目难度（可用策略先验 `Pass@1` 或首步 PRM 分位数无监督分桶）动态路由——**简单题走小预算 BoN、中大预算易/中等题走 DVTS、高难奥赛级题走小束宽深层 Beam Search**——可用最高节省 $4\times$ 的测试时 FLOPs 追平大预算基线；同时 Liu et al.（`arXiv:2502.06703`）实证指出，配备强 7B PRM（如 Qwen2.5-Math-PRM-7B）引导 TTS 时，小尺寸策略模型（1B/3B）在特定等 FLOPs 预算下可在数学基准上反超未开 TTS 的百亿至 405B 大模型，但当 PRM 自身能力弱于策略模型时，强行树搜索反而会因错误剪枝（Error Localization Bias）拉低准确率。

---

### 3. PURE 最小形式信用分配（Min-Form Credit Assignment）：根治 PRM 强化学习奖励黑客

#### 3.1 为什么标准求和型回报 $G_t^{\text{sum}}$ 在接入神经 PRM 后会迅速崩溃？

把测试时重排表现优异的判别式 PRM 直接作为稠密奖励接入 PPO / GRPO / RLOO 训练时，若沿用传统 RL 的折扣累加回报 $G_t^{\text{sum}} = \sum_{i=t}^n \gamma^{i-t} r_i^p$，策略优化会在极早期触发三类灾难性奖励黑客（Cheng et al., `PURE`, NeurIPS 2025, `arXiv:2504.15275`）：
1. **Case 1：“只思考、不解题”的纸上谈兵（Armchair General）**：假设模型生成 5 步回答，前 3 步反复输出看似严谨的套路化反思（*“Let us carefully verify the conditions...”*，每步获高分 $+0.9$），第 4 步核心计算出错（获负分 $-0.75$），第 5 步仓促收尾（$-0.2$）。在 $\gamma=1$ 求和形式下，第 1 步获得的总回报竟高达 $G_1^{\text{sum}} = 0.9 \times 3 - 0.75 - 0.2 = \mathbf{+1.75} \gg 0$！结果哪怕整道题完全算错，策略梯度依然大幅抬高前序废话思考步的生成概率，模型迅速学会堆砌几十步正确废话刷爆总分。
2. **Case 2：基线步数偏置导致的“单步巨长文本坍缩”**：若为抑制刷步数而改用按组内步数 $|y_k|_s$ 平均的步骤级基线 $b_{\text{step}} = \frac{1}{K-1}\sum_{k \neq i} \frac{\sum_l r_{k,l}^p}{|y_k|_s}$，一条包含 $m$ 个步骤的轨迹在初始时刻被累计扣减的基线总额高达 $m \cdot b_{\text{step}}$！两条总质量相同的正确回答中，老实分 6 步推导的回答会被重罚负优势，迫使模型删光所有换行分隔符，坍缩成毫无步骤结构的 1 步超长段。
3. **Case 3：单向因果掩码盲区引发的“零步礼貌空答”**：判别式 PRM 采用单向因果注意力（Causal Mask），在给第 1 步打分时完全看不到后面是否还有实质解题步骤。模型一旦偶然输出一句礼貌套话（如 *“Thank you.”*）并立即输出 `<EOS>`，PRM 误以为这是礼貌开场白而给出高分，训练在百步内彻底崩盘。

#### 3.2 PURE 软最小温度变换、严格 $\epsilon$ 误差上界与词元级最大长度基线

`PURE` 指出：**推理链是一条逻辑串联锁链，其整体正确性取决于分数最低的那块木桶短板（Worst Step $w = \arg\min_{1 \le i \le n} r_i^p$），而非各步分数之和**。对齐测试时 `min` 聚合目标 $\max_\theta \mathbb{E}[\min(r_1^p, \dots, r_n^p)]$：
- **最小形式理论回报与单行代码无侵入变换**：在最差步骤 $w$ 之前（$t \le w$），所有前缀步骤共同诱发了第 $w$ 步的产生，故应统一承担短板回报 $G_t^{\text{min}} = \min_{i \ge t} r_i^p = r_w^p$；而在错步 $w$ 之后（$t > w$）的步骤对全链下界已无贡献，回报置 $0$。`PURE` 巧妙设计了温度为 $T > 0$（源码默认 $T=0.1$）的**软最小重加权变换（Softmin Transform）**：
  $$r_i^{p*} = \frac{\exp(-r_i^p / T)}{\sum_{j=1}^n \exp(-r_j^p / T)} \cdot r_i^p$$
  将转换后的 $r_i^{p*}$ 仅挂载在每步末尾词元（其余词元置 $0$），**底层 RL 框架原本的 $\gamma=1$ 后向累加代码无需改一行**：当 $T \to 0^+$ 时，最差步权重趋于 $1$（$r_w^{p*} \to r_w^p$）而其余高分步权重指数衰减趋于 $0$（$r_{i \neq w}^{p*} \to 0$），后向累加 $\sum_{i=t}^n r_i^{p*}$ 自然对所有 $t \le w$ 输出 $r_w^p$、对 $t > w$ 输出 $0$！这把值函数值域牢牢锁死在单步奖励区间内。
- **不随步数膨胀的 $Q$ 值误差上界定理**：设 PRM 单步预测对真实过程奖励的一致误差上界为 $|r_t^p - r_t^*| \le \epsilon$。在传统求和形式下，多步累积将值函数估计误差最坏放大至 $|Q_\pi^{\text{sum}} - Q_\pi^{\text{sum},*}| \le \frac{\epsilon}{1 - \gamma}$（当 $\gamma=1$、步数 $n$ 时高达 $n\epsilon$）；而在最小形式下，由 $|\min_i a_i - \min_i b_i| \le \max_i |a_i - b_i| \le \epsilon$，**值函数误差严格有界于 $|Q_\pi^{\text{min}} - Q_\pi^{\text{min},*}| \le \epsilon$，与推理步数 $n$ 完全无关**！
- **最大长度归一化的词元级基线 + 10% 可验证奖励锚定**：为根除 Case 2 与 Case 3，PURE 对组内 $K$ 条采样采用将可验证结果奖励 $r_i^v$ 与转换后过程奖励分离计算的双路 RLOO 优势，其中过程基线按**最大生成长度常数 $N_{\max}$**（而非实际步数或实际长度）做词元级平均：
  $$A_{i, t} = \underbrace{r_i^v - \frac{1}{K-1}\sum_{k \neq i} r_k^v}_{\text{结果级 RLOO（防 Case 3 空答）}} + \underbrace{\sum_{j=t}^{N_{\max}} \gamma^{j-t} r_{i,j}^{p*} - \frac{\sum_{k \neq i} \sum_{l=1}^{N_{\max}} \sum_{j=l}^{N_{\max}} \gamma^{j-l} r_{k,j}^{p*}}{(K - 1) N_{\max}}}_{\text{无长度偏置的词元级软最小过程优势（防 Case 1 & Case 2）}}$$
  实测仅混合 $10\%$ 带标准答案的可验证题目（800 道带 GT + 7200 道无答案开放题），`PURE-PRM+VR` 即彻底压制后期奖励黑客并以约 $30\%$ 训练步数超越纯 VR 基线。

---

### 4. 可运行 Python 3 标准库仿真：Implicit PRM 恒等式、PURE 软最小信用分配与 DVTS 抗坍缩搜索

以下脚本仅依赖 Python 3 标准库（`math`、`typing`），逐项复现并断言校验了：（1）`Implicit PRM / PRIME` 前缀对数似然比精确等于未来结果奖励指数平均 $Q$ 值的恒等式；（2）求和型回报在错题上正向激励套路思考的漏洞，以及 `PURE` 软最小变换的收敛性与 $\epsilon$ 误差上界；（3）步骤级基线对多步推理的负向惩罚 vs 按最大长度 $N_{\max}$ 归一化的词元基线；（4）测试时全局 `PRM Beam Search` 的高分欺骗前缀坍缩 vs `DVTS` 独立子树隔离解耦：

```python
import math
from typing import Dict, List, Tuple


def implicit_prm_exact_identity(
    beta: float,
    prefix_log_ratios: List[float],
    continuations: List[Tuple[float, List[float]]],
) -> Tuple[float, float, List[float]]:
    """Verify Proposition 3.1 of Implicit PRM (Yuan et al., arXiv:2412.01981 / PRIME).

    prefix_log_ratios: [log(pi_theta(y_i | y_<i) / pi_ref(y_i | y_<i))] for i=1..t
    continuations: list of (pi_ref_branch_prob, suffix_log_ratios_after_t) for all suffix paths y_>t.
    """
    q_prefix = sum(beta * lr for lr in prefix_log_ratios)
    step_rewards = [beta * lr for lr in prefix_log_ratios]

    pi_ref_sum = sum(p_ref for p_ref, _ in continuations)
    pi_theta_sum = sum(p_ref * math.exp(sum(suf_lrs)) for p_ref, suf_lrs in continuations)
    assert abs(pi_ref_sum - 1.0) < 1e-12 and abs(pi_theta_sum - 1.0) < 1e-12

    exp_avg_rhs = beta * math.log(
        sum(
            p_ref * math.exp((q_prefix + sum(beta * x for x in suf_lrs)) / beta)
            for p_ref, suf_lrs in continuations
        )
    )
    return q_prefix, exp_avg_rhs, step_rewards


def pure_credit_assignment_compare(
    step_rewards: List[float],
    temperature: float = 0.1,
    gamma: float = 1.0,
) -> Dict[str, List[float]]:
    """Compare Sum-Form vs Strict Min-Form vs PURE Softmin-Transformed Returns (arXiv:2504.15275)."""
    n = len(step_rewards)
    worst_idx = min(range(n), key=lambda idx: step_rewards[idx])

    # 1) Canonical sum-form return: G_t^sum = sum_{i=t}^{n-1} gamma^(i-t) * r_i
    sum_returns = [0.0] * n
    for t in range(n - 1, -1, -1):
        sum_returns[t] = step_rewards[t] + (gamma * sum_returns[t + 1] if t + 1 < n else 0.0)

    # 2) Theoretical min-form objective return (PURE Eq. 3): min(r_t..r_n) if t <= w else 0.0
    strict_min_returns = [
        min(step_rewards[t:]) if t <= worst_idx else 0.0
        for t in range(n)
    ]

    # 3) PURE softmin reward transform (Eq. 5 & CJReinforce/PURE fsdp_workers.py):
    # w_i = softmax(-r_i / T), r_i^* = w_i * r_i, followed by standard gamma=1 return summation
    scaled_neg = [-r / temperature for r in step_rewards]
    max_logit = max(scaled_neg)
    exps = [math.exp(v - max_logit) for v in scaled_neg]
    denom = sum(exps)
    weights = [e / denom for e in exps]
    transformed_r = [w * r for w, r in zip(weights, step_rewards)]

    pure_returns = [0.0] * n
    for t in range(n - 1, -1, -1):
        pure_returns[t] = transformed_r[t] + (gamma * pure_returns[t + 1] if t + 1 < n else 0.0)

    return {
        "sum_returns": sum_returns,
        "strict_min_returns": strict_min_returns,
        "transformed_rewards": transformed_r,
        "pure_returns": pure_returns,
    }


def baseline_length_bias_demo(
    group_step_transformed_rewards: List[List[float]],
    response_token_lengths: List[int],
    max_gen_len: int,
) -> Tuple[List[float], List[float]]:
    """Contrast step-level baseline bias (PURE Eq. 8) vs max-length normalized token baseline (Eq. 7)."""
    k_group = len(group_step_transformed_rewards)
    assert k_group > 1 and len(response_token_lengths) == k_group

    step_totals = [sum(rs) for rs in group_step_transformed_rewards]
    num_steps = [len(rs) for rs in group_step_transformed_rewards]

    adv_t0_step_baseline: List[float] = []
    adv_t0_token_baseline: List[float] = []

    token_return_sums: List[float] = []
    for rs, tok_len in zip(group_step_transformed_rewards, response_token_lengths):
        m = len(rs)
        step_end_positions = [(s + 1) * (tok_len // m) - 1 for s in range(m)]
        tok_r = [0.0] * max_gen_len
        for pos, val in zip(step_end_positions, rs):
            tok_r[pos] = val
        g_tok = [0.0] * max_gen_len
        running = 0.0
        for pos in range(tok_len - 1, -1, -1):
            running += tok_r[pos]
            g_tok[pos] = running
        token_return_sums.append(sum(g_tok[:tok_len]))

    for i in range(k_group):
        b_step = sum(step_totals[k] / num_steps[k] for k in range(k_group) if k != i) / (k_group - 1)
        adv_t0_step_baseline.append(step_totals[i] - num_steps[i] * b_step)

        b_tok = sum(token_return_sums[k] for k in range(k_group) if k != i) / ((k_group - 1) * max_gen_len)
        adv_t0_token_baseline.append(step_totals[i] - b_tok)

    return adv_t0_step_baseline, adv_t0_token_baseline


def compare_beam_vs_dvts_diversity(
    subtrees: List[Tuple[float, List[Tuple[float, str, bool]]]],
    n_budget: int = 4,
    beam_width_m: int = 2,
) -> Dict[str, object]:
    """Simulate deceptive high-PRM-prefix trap comparing Global Beam Search vs DVTS (sal implementation)."""
    num_groups = n_budget // beam_width_m
    assert len(subtrees) == n_budget and all(len(children) == beam_width_m for _, children in subtrees)

    # Global PRM Beam Search: rank all N step-1 candidates globally, keep top N/M
    ranked_step1 = sorted(range(n_budget), key=lambda idx: subtrees[idx][0], reverse=True)[:num_groups]
    beam_leaves = [child for idx in ranked_step1 for child in subtrees[idx][1]]
    beam_best = max(beam_leaves, key=lambda item: item[0])

    # DVTS: partition N candidates into N/M isolated subtrees of size M; each picks local best step-1
    dvts_step1_groups = [subtrees[g * beam_width_m : (g + 1) * beam_width_m] for g in range(num_groups)]
    dvts_leaves: List[Tuple[float, str, bool]] = []
    for group in dvts_step1_groups:
        best_in_subtree = max(group, key=lambda node: node[0])
        dvts_leaves.extend(best_in_subtree[1])
    dvts_best = max(dvts_leaves, key=lambda item: item[0])

    return {
        "beam_unique_answers": len({ans for _, ans, _ in beam_leaves}),
        "dvts_unique_answers": len({ans for _, ans, _ in dvts_leaves}),
        "beam_best_score": beam_best[0],
        "dvts_best_score": dvts_best[0],
        "beam_correct": beam_best[2],
        "dvts_correct": dvts_best[2],
    }


# --- Verification 1: Implicit PRM Exact Q-Value Identity (Proposition 3.1, Yuan et al. / PRIME) ---
# Suppose after prefix y_<=2, there are 3 complete suffix continuations under pi_ref with probabilities (0.5, 0.3, 0.2)
# and corresponding pi_theta suffix probabilities (0.2, 0.6, 0.2) -> suffix log-ratios [log(0.4), log(2.0), log(1.0)].
q_lhs, q_rhs, implicit_steps = implicit_prm_exact_identity(
    beta=0.05,
    prefix_log_ratios=[math.log(1.8), math.log(2.5)],
    continuations=[
        (0.5, [math.log(0.4)]),
        (0.3, [math.log(2.0)]),
        (0.2, [0.0]),
    ],
)
assert abs(q_lhs - q_rhs) < 1e-12
assert abs(sum(implicit_steps) - q_lhs) < 1e-12

# --- Verification 2: Sum-Form Hacking ("Thinking without Solving") vs PURE Min-Form Credit Assignment ---
# 5-step flawed trajectory: 3 verbose "thinking" steps (+0.85, +0.90, +0.88), step 4 fatal error (-0.75), step 5 (-0.20)
flawed_trace = [0.85, 0.90, 0.88, -0.75, -0.20]
ca_t01 = pure_credit_assignment_compare(flawed_trace, temperature=0.1, gamma=1.0)
ca_t001 = pure_credit_assignment_compare(flawed_trace, temperature=0.01, gamma=1.0)

# Sum-form assigns huge positive return (+1.68) at step 0 despite fatal error at step 3 -> reinforces armchair thinking!
assert ca_t01["sum_returns"][0] > 1.65 and ca_t01["sum_returns"][3] < -0.90
# PURE softmin transform flips all pre-error returns negative and converges tightly to strict min (-0.75) as T -> 0+
assert all(ca_t01["pure_returns"][t] < -0.60 for t in range(4)) and abs(ca_t01["pure_returns"][4]) < 0.01
assert max(abs(a - b) for a, b in zip(ca_t001["pure_returns"], ca_t001["strict_min_returns"])) < 1e-6

# Bounded Q-value error verification: add uniform worst-case PRM noise +eps=+0.08 across 10 steps
eps = 0.08
clean_10 = [0.7, 0.8, 0.75, 0.82, 0.65, -0.60, 0.4, 0.5, 0.3, 0.2]
noisy_10 = [r + eps for r in clean_10]
clean_res = pure_credit_assignment_compare(clean_10, temperature=0.02)
noisy_res = pure_credit_assignment_compare(noisy_10, temperature=0.02)
sum_err_t0 = abs(noisy_res["sum_returns"][0] - clean_res["sum_returns"][0])
min_err_t0 = abs(noisy_res["pure_returns"][0] - clean_res["pure_returns"][0])
assert abs(sum_err_t0 - 10 * eps) < 1e-9 and min_err_t0 <= eps + 1e-6

# --- Verification 3: Step-Level Baseline Collapse Bias vs Max-Length Normalized Token Baseline ---
# Two equally good responses (both achieve process-aggregated outcome score +0.60):
# Response 0 is collapsed into 1 giant step (80 tokens); Response 1 has 6 clear steps (120 tokens), max_gen_len=256.
group_rs = [[0.60], [0.10] * 6]
adv_step_b, adv_tok_b = baseline_length_bias_demo(group_rs, response_token_lengths=[80, 120], max_gen_len=256)
# Step-level baseline unfairly gives +0.50 to 1-step response and -3.00 to 6-step response!
assert adv_step_b[0] > 0.49 and adv_step_b[1] < -2.99
# Max-length normalized token baseline keeps both positive and nearly balanced
assert adv_tok_b[0] > 0.0 and adv_tok_b[1] > 0.0 and abs(adv_tok_b[0] - adv_tok_b[1]) < 0.15

# --- Verification 4: Global Beam Search Diversity Collapse vs DVTS Subtree Isolation (N=4, M=2) ---
# Candidates 0 & 1 are near-duplicate verbose algebraic expansions scored overly high by PRM at step 1 (0.94, 0.92)
# that hit a dead-end calculation trap at step 2 (min PRM score 0.25, wrong answer "42").
# Candidate 2 (in Subtree 1) starts with a concise geometric insight scored 0.81 at step 1, reaching exact proof (0.81, "36").
search_tree = [
    (0.94, [(0.25, "42", False), (0.22, "42", False)]),
    (0.92, [(0.24, "42", False), (0.20, "42", False)]),
    (0.81, [(0.81, "36", True), (0.64, "38", False)]),
    (0.70, [(0.55, "30", False), (0.50, "30", False)]),
]
tts_cmp = compare_beam_vs_dvts_diversity(search_tree, n_budget=4, beam_width_m=2)
assert not tts_cmp["beam_correct"] and tts_cmp["dvts_correct"]
assert tts_cmp["beam_unique_answers"] == 1 and tts_cmp["dvts_unique_answers"] == 3

print(
    f"Implicit PRM exact Q-identity (beta=0.05): q_prefix={q_lhs:.6f} == log_exp_avg={q_rhs:.6f}, "
    f"step_rewards={[round(x, 5) for x in implicit_steps]}"
)
print(
    f"Flawed 5-step returns: Sum-Form={[round(x, 3) for x in ca_t01['sum_returns']]} "
    f"vs PURE(T=0.1)={[round(x, 3) for x in ca_t01['pure_returns']]} (Strict-Min={ca_t01['strict_min_returns']})"
)
print(
    f"10-step PRM noise (eps={eps}) Q-error at t=0: Sum-Form={sum_err_t0:.4f} (10x eps) vs PURE-Min={min_err_t0:.4f} (<=1x eps)"
)
print(
    f"Equal-outcome (+0.60) 1-step vs 6-step Adv_t0: Step-Baseline={[round(x, 3) for x in adv_step_b]} "
    f"vs Token-MaxLen-Baseline={[round(x, 3) for x in adv_tok_b]}"
)
print(
    f"TTS Search (N=4, M=2): Beam(unique={tts_cmp['beam_unique_answers']}, best={tts_cmp['beam_best_score']:.2f}, correct={tts_cmp['beam_correct']}) "
    f"vs DVTS(unique={tts_cmp['dvts_unique_answers']}, best={tts_cmp['dvts_best_score']:.2f}, correct={tts_cmp['dvts_correct']})"
)
print("All Implicit PRM, PURE min-form credit assignment, baseline de-biasing, and DVTS search checks passed.")
```

```text
Implicit PRM exact Q-identity (beta=0.05): q_prefix=0.075204 == log_exp_avg=0.075204, step_rewards=[0.02939, 0.04581]
Flawed 5-step returns: Sum-Form=[1.68, 0.83, -0.07, -0.95, -0.2] vs PURE(T=0.1)=[-0.748, -0.748, -0.748, -0.748, -0.001] (Strict-Min=[-0.75, -0.75, -0.75, -0.75, 0.0])
10-step PRM noise (eps=0.08) Q-error at t=0: Sum-Form=0.8000 (10x eps) vs PURE-Min=0.0800 (<=1x eps)
Equal-outcome (+0.60) 1-step vs 6-step Adv_t0: Step-Baseline=[0.5, -3.0] vs Token-MaxLen-Baseline=[0.436, 0.412]
TTS Search (N=4, M=2): Beam(unique=1, best=0.25, correct=False) vs DVTS(unique=3, best=0.81, correct=True)
All Implicit PRM, PURE min-form credit assignment, baseline de-biasing, and DVTS search checks passed.
```

---

## 延伸 / 追问

**追问 1：判别式标量 PRM（Scalar PRM）在验证自身时没有思维链，为什么工业界近期开始转向生成式过程奖励模型（Generative PRM，如 `GenPRM` 与 `ThinkPRM`）？二者在在线服务与训练成本上如何权衡？**
1. **突破单次前向验证的表达力瓶颈**：传统判别式 PRM 仅靠单向注意力在步骤末尾词元做一次线性头前向传播即输出标量概率，面对隐蔽的代数符号错误、边界漏判或跨多步约束违背时极易出现漏检（Error Neglect），且因因果掩码限制无法预判后续是否早停。**生成式 PRM**（如 `ThinkPRM` 与结合 Python 代码执行器核验的 `GenPRM`, `arXiv:2504.00891`）将过程验证重构为显式的验证思维链（Verification CoT），先逐行推导验算（甚至调沙盒跑符号检验）再输出步骤判定词元，使验证器自身也能通过 `Maj@K` 进行测试时算力扩展（如 7B `GenPRM` 在 ProcessBench 上超越 72B 判别式 PRM）。
2. **线上延迟与分级漏斗架构**：生成式 PRM 每验证一步都要自回归生成数百个验证词元，吞吐开销比共享前缀一次 Prefill 打分的标量 PRM 高 $1\sim 2$ 个数量级。生产工程通常采用**双层漏斗（Two-Stage Verification Funnel）**：树搜索高频内循环使用轻量标量 PRM 或 `Implicit PRM` 做毫秒级粗筛剪枝，仅对进入决赛圈的 Top-$K$ 候选或低置信分歧步骤触发生成式 PRM / 确定性代码解释器做终审。

**追问 2：为什么用常规 `Best-of-N` 最终准确率来评测和挑选 PRM 检查点会带来严重的指标虚高（Inflated BoN），应该如何构建科学的 PRM 评测体系？**
1. **“错过程蒙对答案”引发的评估失配**：Zhang et al.（`Qwen2.5-Math-PRM`, `arXiv:2501.07301`）揭示，弱策略模型生成的 $N$ 条候选里包含大量“中间步骤推导错误、但最终答案碰巧正确”的伪正例；如果只按 `BoN` 选出的最终答案对不对来评价 PRM，一个对中间逻辑错误高度宽容、甚至退化成**只看最后一步答案像不像对（统计发现部分 BoN 调优 PRM 将大量最低分集中在最后一步）**的伪 PRM，反而会在 `BoN` 榜单上拿到虚高分数，却在引导树搜索或 RL 时彻底失效。
2. **响应级与步骤级正交双轨评测**：生产级 PRM 验收必须同时考核：① **步骤级首个错误定位基准**（如 `ProcessBench` `arXiv:2412.06559` 与细粒度错误分类 `PRMBench`），度量模型在全部全对样本上的准确率与错题样本上精准揪出**第一个出错步骤下标**的调和均值 F1；② **过滤伪正例后的无偏测试时扩展增益**（跨易/中/难分层评估 `DVTS` 与 `PRM-Vote` 曲线）。

**追问 3：在长周期多步工具调用 Agent（如 15 步 SWE 修复或 Web 交互）中，没有数学换行分步，该如何低成本落地过程奖励与防黑客保护？**
1. **天然工具边界切步与沙盒快照分叉采样**：工具调用轨迹天然以每次 `(Thought + Tool_Call, Tool_Observation)` 交互回合作为原子步骤边界，避免了自由文本切步歧义。对成功率极低（如 `Pass@1 < 15%`）的长程任务，可利用容器快照（Container Checkpoint / Copy-on-Write）从历史轨迹中间回合分叉采样估计状态动作价值，或直接基于在线成败轨迹训练 `PRIME` 隐式词元对数似然比奖励。
2. **防止“刷子目标”与 `PURE` 短板约束对齐**：工具场景常见可程序化检验的中间里程碑（如“文件已创建”、“编译通过”）。若将里程碑正向奖励直接累加，Agent 极易学会反复创建再修改文件、或者写空测试骗过编译而不去解决真实 Issue。工程上应坚持以**最终端到端环境验收（Verifiable Outcome）为主锚点**，将过程奖励通过 `PURE` 软最小变换或势函数塑形（Potential-based Reward Shaping $\Phi(s_{t+1}) - \Phi(s_t)$）限制在零和辅助范围内，并实时监控“过程分上涨但最终任务通过率停滞”的背离告警。

---

## 常见误区

- **误区一：“Lightman et al.（PRM800K）已经证明 PRM 比 ORM 强得多，所以做数学和代码 RL 后训练时应该直接用神经网络 PRM 替代规则结果奖励。”**
  事实：**测试时静态重排（Reranking）的结论绝不能直接外推到强化学习策略优化！** 在 `Best-of-N` 重排中，候选集由固定策略离线生成，策略并未针对 PRM 的漏洞做梯度上升；而在在线 RL 中，神经网络 PRM 是一个有盲区的可学习代理模型，而精确数学/单测规则验证器几乎不可被钻空子。当结果可程序化验证且策略基础 `Pass@1` 不至于全零时，结果验证器 + 组内相对比较（如 GRPO / RLOO）是抗黑客性最强的基石；若在开放题或极长稀疏链中必须引入神经 PRM，也必须搭配 `PURE` 最小形式信用分配或 `PRIME` 在线同步更新并辅以真实结果奖励锚定。
- **误区二：“用 Math-Shepherd 蒙特卡洛（MC）采样自动标出来的步骤分数，精确等价于这一步推理在数学上对不对。”**
  事实：**MC 采样测量的是“在当前续写模型能力下的未来成功概率（$Q$ 值 / 可恢复性）”，而非当前步的真值正确性！** 如果第 2 步算错了一个符号，但续写模型足够强，在第 4 步发现矛盾并自我纠正算出了正确答案，MC 采样会给错误的第 2 步打出高分；反之，如果第 2 步用了一个极其精妙但冷门的定理，弱续写模型后续接不上来全部算错，MC 采样就会把完全正确的神来之笔误标为 `0` 分。因此高质量离线 PRM 常需引入 LLM-as-a-Judge 与 MC 做共识交叉过滤。
- **误区三：“测试时扩展（Test-Time Scaling）预算 $N$ 给得越大，细粒度步骤级 PRM Beam Search 就一定比无脑并行的 Best-of-N 效果更好。”**
  事实：**在大预算 $N$ 或中低难度题目上，标准全局 PRM Beam Search 往往因多样性坍缩（Diversity Collapse）反输给 Best-of-N 或 DVTS！** 全局 Beam Search 每步强行只留分数最高的 Top-$N/M$ 前缀，极易把整束算力全部押注在早期讨好 PRM 句式偏好但后半程无解的同质化分支上；只有改用将预算隔离为多棵独立子树的 **DVTS**，或根据题目预测难度在 BoN、DVTS 与深层 Beam Search 之间动态路由，才能实现真正的计算最优扩展。

---

## 参考

- 选题线索：[Question406/LLM-interview-handbook（`questions/reward/afmp-rm-prm-vs-orm.md`）](https://github.com/Question406/LLM-interview-handbook/blob/c074f8df90be443c6045b5e2554a6035d9d98e81/content/handbooks/afm-data-panel/questions/reward/afmp-rm-prm-vs-orm.md)（固定 commit `c074f8df`）与 [adongwanai/AgentGuide（`docs/02-tech-stack/25-post-training-complete-guide.md`）](https://github.com/adongwanai/AgentGuide/blob/2a7ccb2c0bae199d6a53524031e5a234fbf8c612/docs/02-tech-stack/25-post-training-complete-guide.md)（固定 commit `2a7ccb2c`），结合原论文与官方开源实现核实扩展。
- 过程监督奠基与评测基准：Lightman et al., [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050)（`arXiv:2305.20050`）；Wang et al., [Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations](https://arxiv.org/abs/2312.08935)（`arXiv:2312.08935`）；Zhang et al., [The Lessons of Developing Process Reward Models in Mathematical Reasoning](https://arxiv.org/abs/2501.07301)（`arXiv:2501.07301`）与 [ProcessBench](https://arxiv.org/abs/2412.06559)（`arXiv:2412.06559`）。
- 计算最优测试时扩展与 DVTS 搜索源码：Snell et al., [Scaling LLM Test-Time Compute Optimally can be More Effective than Scaling Model Parameters](https://arxiv.org/abs/2408.03314)（`arXiv:2408.03314`）；Liu et al., [Can 1B LLM Surpass 405B LLM? Rethinking Compute-Optimal Test-Time Scaling](https://arxiv.org/abs/2502.06703)（`arXiv:2502.06703`，源码 [RyanLiu112/compute-optimal-tts](https://github.com/RyanLiu112/compute-optimal-tts/tree/0ee2578af1f8d6cac445c9c4c72780528bb94556) 固定 commit `0ee2578a`）；Beeching et al., [huggingface/search-and-learn (`diverse_verifier_tree_search.py`)](https://github.com/huggingface/search-and-learn/blob/04f78ed7902bb5844a9fd7d265a3f5825443411/src/sal/search/diverse_verifier_tree_search.py)（固定 commit `04f78ed7`）。
- 隐式过程奖励与在线 RL：Yuan et al., [Free Process Rewards without Process Labels](https://arxiv.org/abs/2412.01981)（`arXiv:2412.01981`）；Cui et al., [Process Reinforcement through Implicit Rewards (PRIME)](https://arxiv.org/abs/2502.01456)（`arXiv:2502.01456`，官方实现 [PRIME-RL/PRIME (`dp_prime.py`)](https://github.com/PRIME-RL/PRIME/blob/18ad596f08d487bb546d80d738d99ec697bd2e75/training/verl/workers/actor/dp_prime.py) 固定 commit `18ad596f`）。
- 最小形式信用分配与防奖励黑客：Cheng et al., [Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning (PURE, NeurIPS 2025)](https://arxiv.org/abs/2504.15275)（`arXiv:2504.15275v3`，官方实现 [CJReinforce/PURE (`fsdp_workers.py` & `core_algos.py`)](https://github.com/CJReinforce/PURE/blob/b174e508a4469663543cfcb366be78cf199d20bf/verl/workers/fsdp_workers.py) 固定 commit `b174e508`）；Zhao et al., [GenPRM: Scaling Test-Time Compute of Process Reward Models via Generative Reasoning](https://arxiv.org/abs/2504.00891)（`arXiv:2504.00891`）（核查日期：2026-12-06）。
