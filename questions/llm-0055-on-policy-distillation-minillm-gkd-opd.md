---
id: llm-0055
title: 大模型在线策略蒸馏（MiniLLM、GKD 与 On-Policy Distillation）是如何通过学生自采样对齐、逆向 KL 寻峰与逐词元稠密优势突破离线蒸馏曝光偏差与稀疏 RL 算力瓶颈的？
category: llm
tags: [on-policy-distillation, minillm, gkd, reverse-kl, exposure-bias]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型后训练面试题库（wanshuiyin/ARIS-in-AI-Offer OPD 专题与 bojieli/ai-infra-book 2026 RL 后训练题单）扩展改编；MiniLLM（arXiv:2306.08543）、GKD（arXiv:2306.13649）、Qwen3（arXiv:2505.09388）及 TRL / veRL / Tinker 源码核实（见参考）
status: published
updated: 2026-12-16
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-16
    updated: 2026-12-16
---

## 问题

在推理大模型与轻量级端侧模型后训练（如 Qwen3 小尺寸系列、MiMo-V2-Flash、GLM-5 与 Thinking Machines Tinker 实践）中，**在线策略蒸馏（On-Policy Distillation, OPD）**已成为继离线拒绝采样微调（如 DeepSeek-R1-Distill）与可验证奖励强化学习（RLVR）之后的第三大核心范式。围绕从 **状态分布对齐与散度寻峰 $\to$ 监督式与策略梯度式双路线推导 $\to$ Top-$K$ 尾桶修正、多教师整合及训练塌缩治理** 的完整工程链路，请回答以下三个递进问题：

1. **为什么自回归生成蒸馏必须从离线教师轨迹（Off-Policy KD）走向学生自采样（On-Policy Distillation），且普遍从前向 KL 转向逆向 KL 或广义 JSD？** 请结合模仿学习（DAgger）状态访问分布对比离线蒸馏的曝光偏差（Exposure Bias）复合误差阶数，剖析容量受限的小学生模型在多峰教师分布下最小化前向 KL（Mode-Covering）与逆向 KL（Mode-Seeking）的本质差异，并辨析 GKD 混合采样率 $\lambda$ 与广义 JSD 插值系数 $\beta$ 的数学端点语义。
2. **OPD 的两类核心梯度更新路线（全词表/Top-$K$ 直接反传 vs 采样词元策略梯度 PG-OPD）在数学上如何统一，代码实现有哪些致命数值陷阱？** 请推导固定前缀下逆向 KL 的精确梯度恒等式与闭式控制变量基线（Control Variate），解释为何对采样词元对数比 $\log \pi_\theta(y_t|s_t) - \log \pi_T(y_t|s_t)$ 直接反向传播（漏加 `stopgrad`）会让教师信号梯度恒等于零，以及为何 PG-OPD 必须使用保符号的 `k1` 估计量而严禁将非负的 Schulman `k3` 散度直接取负当作奖励；并说明 OPD 与结果奖励 RL（如 GRPO）融合时，教师策略与旧行为策略分别出现在哪个位置。
3. **面对独立推理服务器（vLLM / SGLang）无法回传全词表 Logits 的系统瓶颈与生产级失败模式，现代训练框架是如何工程化落地的？** 请推导 `veRL` 中单纯截断教师 Top-$K$ 前向 KL 为何会出现负损失与过估计词元梯度丢失，以及 **尾桶感知 KL（Tail-Aware / Ghost-Token KL）** 如何用 $K+1$ 类粗粒化分布恢复非负性与词表外梯度；最后总结 OPD 在长思维链训练中常见的**长度膨胀截断崩塌（Truncation Collapse）**与**师生能力鸿沟（Capability Gap）**的诊断指标与缓解策略。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-16

**在线策略蒸馏（OPD）的核心思想，是“用强化学习的在策略自采样状态分布（$y \sim \pi_\theta$），承载知识蒸馏的逐词元稠密教师分布监督（$\pi_T(\cdot|s_t)$）”：（1）在分布与散度层，离线 SFT / 软标签 KD 仅在教师完美前缀 $s_t \sim \rho_{\pi_T}$ 上教学，学生推理一旦偏离一步便坠入未见状态，导致复合误差随序列长度 $L$ 按 $\mathcal{O}(L^2 \epsilon)$ 放大，而 OPD 在学生自身访问的状态 $s_t \sim \rho_{\pi_\theta}$ 上查询教师“如何纠偏”，在满足专家可查询与在线无悔学习条件下将累积误差压回 $\mathcal{O}(L \epsilon)$；同时，用逆向 KL $D_{\text{KL}}(\pi_\theta \| \pi_T)$（或 GKD 广义 JSD）替代前向 KL $D_{\text{KL}}(\pi_T \| \pi_\theta)$，迫使容量受限的小模型避开教师低概率禁区并锁定高置信度单峰（Mode-Seeking），消除双峰平均带来的胡言乱语；（2）在梯度估计与 RL 融合层，固定前缀下逆向 KL 既可通过全词表闭式求和直接自动求导（路线 A，单状态零采样方差），也可写成采样词元策略梯度 $\mathbb{E}_{y_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y_t|s_t)\cdot \operatorname{sg}(\hat{r}_t - B(s_t))]$（路线 B / PG-OPD，其中 $\hat{r}_t = \log \pi_\theta - \log \pi_T$ 必须截断梯度且保符号，绝不可用恒非负的 $k_3$ 充当负奖励，否则学生低估教师最优词元时反而受罚）；接入 GRPO 时，PPO 重要性比值分母永远是旧学生行为策略 $\pi_{\theta_{\text{old}}}$，教师仅提供逐词元对数比奖励或逆向 KL 正则；（3）在系统与稳定性层，针对教师推理服仅返回 Top-$K$ 对数概率的限制，`veRL` 引入聚合剩余质量的尾桶感知 KL（`forward_kl_topk_tail`）根治截断负损失与尾部分布失控；配合离线 SFT 冷启动、逐词元平均归一化及多专才教师路由（MOPD），兼顾比纯稀疏结果 RL 低一个量级的算力开销与长链推理稳健性。**

在展开推导之前，建议结合题库内已有相关题目串联完整知识链路：关于传统软目标温度缩放（$T^2$ 梯度补偿）、离线序列级蒸馏与独立保留集评测流程，请参阅 [llm-0015](llm-0015-knowledge-distillation-tradeoffs.md)；关于离线成对偏好优化 DPO 与在线 PPO 式 RLHF 的目标边界，请参阅 [llm-0021](llm-0021-dpo-vs-ppo-preference-optimization.md)；关于过程奖励模型（PRM）与测试时扩展信用分配，请参阅 [llm-0052](llm-0052-prm-test-time-scaling-dvts-pure-prime.md)；关于超大词表融合交叉熵显存峰值消除与分布式 RL 训推不一致三策略校正，请参阅 [llm-0053](llm-0053-large-vocab-fused-ce-sequence-packing-ga.md) 与 [engineering-0046](engineering-0046-rl-post-training-infra-hybridflow-mismatch-async.md)。

---

### 1. 为什么蒸馏必须走向 On-Policy：曝光偏差、寻峰散度与 GKD 统一框架

#### 1.1 状态分布失配与曝光偏差（Exposure Bias）：从 $\mathcal{O}(L^2\epsilon)$ 到 $\mathcal{O}(L\epsilon)$

自回归大模型生成长度为 $L$ 的推理链 $y = (y_1, \dots, y_L)$ 本质上是一个序贯决策过程，第 $t$ 步状态为完整上下文前缀 $s_t = (x, y_{<t})$。训练范式的根本分水岭在于**前缀 $s_t$ 采自谁的轨迹分布**，以及**每条轨迹能获得多少比特的监督信号**：

| 后训练范式 | 轨迹前缀来源 $s_t$ | 单步监督信号密度 | 曝光偏差（状态失配） | 典型工业代表与定位 |
| :--- | :--- | :--- | :--- | :--- |
| **离线硬标签蒸馏（Seq-KD / SFT）** | 教师离线生成 $y \sim \pi_T$ | 仅 1 个采样词元硬标签 | **严重**（仅见完美前缀） | DeepSeek-R1-Distill（800K 离线轨迹冷启动） |
| **离线软标签蒸馏（Off-Policy KD）** | 固定数据集或教师轨迹 | 全词表或 Top-$K$ 软分布 | **严重**（推理自回归偏离） | Gemma 2/3 固定语料软目标蒸馏 |
| **可验证结果强化学习（RLVR / GRPO）** | **学生自采样 $y \sim \pi_\theta$** | **极稀疏**（整条序列末端 $\mathcal{O}(1)$ bit 标量） | **无**（训推状态天然一致） | DeepSeek-R1-Zero、Qwen3 旗舰 RL 阶段 |
| **在线策略蒸馏（OPD：MiniLLM / GKD）** | **学生自采样 $y \sim \pi_\theta$** | **极稠密**（每词元教师分布/对数概率） | **无**（在学生犯错处实时纠偏） | Qwen3 轻量版 Stage 2、MiMo-V2-Flash、GLM-5 |

由模仿学习经典理论（Ross & Bagnell, AISTATS 2011 `DAgger`）：设学生在训练见过的状态分布上单步偏离教师的错误率为 $\epsilon$。在离线蒸馏中，学生只在教师轨迹状态 $\rho_{\pi_T}$ 上受训；一旦测试期某一步以概率 $\epsilon$ 选错词元进入 $\rho_{\pi_T}$ 之外的自生错误前缀，学生从未学过如何从该偏离状态恢复，后续单步错误率跃升至常数级（最坏达 $\mathcal{O}(1)$），$L$ 步总期望错误数累积至 **$\mathcal{O}(L^2 \epsilon)$**——这正是小模型蒸馏长思维链（$L = 4\text{K}\sim 16\text{K}$）时常出现“开头像模像样、中后段死循环复读或逻辑崩盘”的病根。反之，OPD 每步先由当前学生 $\pi_\theta$ 自由采样生成轨迹，再请冻结教师 $\pi_T$ 对学生真实踩到的每一个状态 $s_t$ 给出下一步分布监督；只要教师在这些状态上具备合理纠偏能力且优化满足在线无悔条件，复合误差即降阶为线性的 **$\mathcal{O}(L \epsilon)$**。同时相较于仅靠序列末尾 $0/1$ 结果奖励盲目试错的稀疏 RL，OPD 在每个词元位置直接注入教师对数概率，大幅压缩了探索方差与训练 GPU 时长（例如 Qwen3 技术报告 `arXiv:2505.09388` 与 Thinking Machines 实测均报告在同等数学基准收益下，OPD 所需算力约为从零组采样 RL 的 $\frac{1}{10}$ 量级，但具体倍率高度依赖冷启动质量与师生尺寸比）。

#### 1.2 前向 KL（求全覆盖）vs 逆向 KL（寻峰锁定）与 GKD 双超参辨析

当教师参数量远大于学生（如 $235\text{B} \to 8\text{B}$）时，同一道数学题往往存在代数法、几何法等多种等价正确解法（多峰分布 $\pi_T$），而小学生模型的表征容量不足以同时刻画全部模态：
- **前向 KL（Forward KL, Mode-Covering / Zero-Avoiding）**：
  $$D_{\text{KL}}(\pi_T \| \pi_\theta) = \sum_{v \in \mathcal{V}} \pi_T(v|s_t) \log \frac{\pi_T(v|s_t)}{\pi_\theta(v|s_t)}$$
  只要某词元 $\pi_T(v|s_t) > 0$，一旦学生赋予 $\pi_\theta(v|s_t) \to 0$，惩罚即趋于 $+\infty$。容量不足的学生被迫将概率质量摊平横跨所有教师模态，甚至把大量概率堆在两个合法模态中间**教师概率极低的非法过渡区**，导致生成文本平庸模糊、频繁幻觉。
- **逆向 KL（Reverse KL, Mode-Seeking / Zero-Forcing，MiniLLM `arXiv:2306.08543`）**：
  $$D_{\text{KL}}(\pi_\theta \| \pi_T) = \sum_{v \in \mathcal{V}} \pi_\theta(v|s_t) \log \frac{\pi_\theta(v|s_t)}{\pi_T(v|s_t)}$$
  期望权重变成学生自身概率 $\pi_\theta(v|s_t)$：凡是教师认为绝不可能的词元（$\pi_T(v|s_t) \to 0$），学生只要敢赋正概率就会遭受无穷大惩罚（迫使 $\pi_\theta(v|s_t) \to 0$）；而对教师的多个合法峰值，学生只需专注学好自己力所能及的**其中一个峰**即可令逆向 KL 极小，生成既锐利又连贯。
- **GKD（Generalized Knowledge Distillation，`arXiv:2306.13649`）的双轴统一与源码惯例辨析**：GKD 用混合采样概率 $\lambda \in [0, 1]$ 控制每个批次以概率 $\lambda$ 由学生在线自生成、以 $1-\lambda$ 取离线数据；并用广义 Jensen-Shannon 散度插值两侧特性。**面试高频源码坑点**：注意原论文记号与 Hugging Face `TRL` 源码（`trl/experimental/gkd/gkd_trainer.py` 第 279–299 行）对混合权重 $\beta$ 的方向约定恰好互为镜像——在 `TRL` 的 `GKDTrainer.generalized_jsd_loss` 中，混合分布定义为 $M_\beta = \beta \pi_T + (1-\beta)\pi_\theta$，损失为 $\beta D_{\text{KL}}(\pi_T \| M_\beta) + (1-\beta) D_{\text{KL}}(\pi_\theta \| M_\beta)$，并在端点硬编码分支：`beta == 0` 直接调用 `F.kl_div(student_log_probs, teacher_log_probs)` 计算**前向 KL** $D_{\text{KL}}(\pi_T \| \pi_\theta)$，`beta == 1` 调用反向参数计算**逆向 KL** $D_{\text{KL}}(\pi_\theta \| \pi_T)$！（注：对内部 $(0,1)$ 区间公式而言，直接代入 $\beta=0$ 或 $1$ 会使 $D_\beta$ 恒等于 $0$，严格数学意义上是缩放单侧极限 $\lim_{\beta \to 0^+} \frac{D_\beta}{\beta} = D_{\text{KL}}(\pi_T \| \pi_\theta)$ 与 $\lim_{\beta \to 1^-} \frac{D_\beta}{1-\beta} = D_{\text{KL}}(\pi_\theta \| \pi_T)$，工程实现用 `if/elif` 分支直接拼接了极限目标。）

---

### 2. OPD 梯度估计双路线、致命数值陷阱与 GRPO 混合架构

#### 2.1 全词表直接求导（路线 A）vs 采样词元策略梯度（路线 B / PG-OPD）

在 OPD 目标 $\mathcal{L}_{\text{OPD}}(\theta) = \mathbb{E}_{x \sim \mathcal{D}, y \sim \pi_\theta(\cdot|x)}\big[\frac{1}{|y|}\sum_{t=1}^{|y|} D_{\text{KL}}(\pi_\theta(\cdot|s_t) \| \pi_T(\cdot|s_t))\big]$ 中，参数 $\theta$ 同时出现在**内层单步散度**与**外层轨迹状态访问分布** $\rho_{\pi_\theta}$ 中。对固定前缀 $s_t$，先对内层逆向 KL 求精确梯度（利用恒等式 $\sum_v \nabla_\theta \pi_\theta(v|s_t) = \nabla_\theta 1 = 0$）：
$$\nabla_\theta D_{\text{KL}}\big(\pi_\theta(\cdot|s_t) \,\|\, \pi_T(\cdot|s_t)\big) = \sum_{v \in \mathcal{V}} \nabla_\theta \pi_\theta(v|s_t) \left(\log \frac{\pi_\theta(v|s_t)}{\pi_T(v|s_t)} + 1\right) = \mathbb{E}_{y_t \sim \pi_\theta(\cdot|s_t)} \left[ \nabla_\theta \log \pi_\theta(y_t|s_t) \cdot \operatorname{sg}\!\left(\underbrace{\log \pi_\theta(y_t|s_t) - \log \pi_T(y_t|s_t)}_{\hat{r}_t^{\text{k1}} \text{（有符号对数比成本）}}\right) \right]$$

由此衍生出工业界两条期望严格等价、但显存与方差特性迥异的实现路线：
1. **路线 A：词表级闭式监督反传（Supervised OPD，如 `TRL` GKD / `veRL` `use_policy_gradient=False`）**：将采样出的序列视作固定离线缓冲（对状态转移分布 `stopgrad`），在每个位置直接对词表求和 $\sum_v \pi_\theta(v|s_t)(\log \pi_\theta(v|s_t) - \log \pi_T(v|s_t))$ 执行 `.backward()`。给定前缀 $s_t$ 时**无蒙特卡洛采样方差**，但朴素实现需同时物化师生 `[B, L, V]` 巨型张量。
2. **路线 B：采样词元策略梯度（PG-OPD，如 `MiniLLM`、`Thinking Machines Tinker` 与 `veRL` `use_policy_gradient=True`）**：仅需向教师查询学生实际采出词元 $y_t$ 的标量对数概率 $\log \pi_T(y_t|s_t)$，定义即时正向奖励 $r_t = \operatorname{sg}(\log \pi_T(y_t|s_t) - \log \pi_\theta(y_t|s_t)) = -\operatorname{sg}(\hat{r}_t^{\text{k1}})$，直接复用 PPO/GRPO 的采样词元策略梯度算子！
   - **闭式控制变量降方差（vOPD Baseline）**：若当前学生端本就计算了局部散度 $B(s_t) = \operatorname{sg}(D_{\text{KL}}(\pi_\theta \| \pi_T)(s_t))$，将其作为状态基线从 $\hat{r}_t^{\text{k1}}$ 中减去，因 $\mathbb{E}_{y_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y_t|s_t) \cdot B(s_t)] = 0$，在保持严格无偏的同时可免费削减单样本梯度方差。
   - **MiniLLM 对跨步状态访问梯度的折中处理**：完整保留轨迹访问分布 $\rho_{\pi_\theta}$ 梯度需要对未来所有步的整词表 KL 累加（Return-to-Go），方差极易爆炸；对照官方源码 `microsoft/LMOps/minillm/losses.py` 第 27–56 行，MiniLLM 采用**单步分解 + 剩余长度归一化**（$R_t = \frac{1}{L - t + 1}\sum_{t' \ge t} \gamma^{t'-t}(\log \pi_T(y_{t'}|s_{t'}) - \log \pi_\theta(y_{t'}|s_{t'}))$）外加单步交叉熵-熵正则（`_reg_loss`）与 $\alpha=0.2$ 的师生混合采样（`sampler.py` 第 112–115 行的重要性权重修正），兼顾长程引导与训练稳定。

#### 2.2 面试必考三大实现 Bug：`stopgrad` 丢失、`k3` 符号反转与 PPO Ratio 错配

对照 `veRL` 官方文档与源码（`docs/algo/opd.md` 第 128 行与第 342–350 行校验逻辑），以下三个 Bug 在手写 OPD 时出现频率极高：
1. **Bug 1：对采样词元 `k1`（$\log \pi_\theta(y_t|s_t) - \log \pi_T(y_t|s_t)$）不加 `stopgrad` 直接 `.backward()`**：
   若把 `loss = log_pi_student(y_t) - log_pi_teacher(y_t)` 直接反传，由于 $\log \pi_T(y_t|s_t)$ 对学生参数 $\theta$ 是常数（导数为 $0$），损失对 $\theta$ 的梯度退化为纯粹的 $\nabla_\theta \log \pi_\theta(y_t|s_t)$——不仅**教师信号完完全全从梯度里消失了**，而且在期望意义下 $\mathbb{E}_{y_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(y_t|s_t)] \equiv \mathbf{0}$，训练纯属空转加随机游走！因此 `veRL` 明确对 `use_policy_gradient=False` 搭配 `loss_mode="k1"` 抛出 `ValueError`。
2. **Bug 2：在 PG-OPD 中把非负的 Schulman `k3` 估计器取负号当作策略梯度奖励**：
   在常规 GRPO 的直接正则项中，Schulman $k_3 = (\frac{\pi_T}{\pi_\theta} - 1) - \log \frac{\pi_T}{\pi_\theta} \ge 0$ 因恒非负且低方差而备受推崇（直接对 $k_3$ 求导可正确最小化逆向 KL）；但若在 **PG-OPD**（`use_policy_gradient=True`）中令奖励 $r_t = -\operatorname{sg}(k_3) \le 0$ 代入 $-r_t \nabla_\theta \log \pi_\theta(y_t|s_t)$，就会酿成灾难——无论学生是**高估**了教师讨厌的词元（$\pi_\theta > \pi_T$），还是**低估**了教师最偏爱的正确推理词元（$\pi_\theta < \pi_T$），$k_3$ 都严格为正（奖励 $-k_3$ 严格为负）！结果当学生好不容易采样出教师极力推荐但学生尚不自信的高价值词元时，反而遭到重罚，把学生推离教师峰值。因此 PG-OPD 奖励**必须保留 $(\log \pi_T - \log \pi_\theta)$ 的正负号**（即 `loss_mode="k1"`），`veRL` 对 `use_policy_gradient=True` 搭配 `k2 / k3 / mse / abs` 直接拦截报错。
3. **Bug 3：OPD + GRPO 混合训练时把教师概率塞进 PPO Ratio 分母**：
   当同时结合可验证结果奖励 $R_{\text{task}}(x, y)$ 与教师蒸馏信号时，PPO 裁剪比值**永远衡量当前学生相对采样期旧学生行为策略的偏移**：
   $$\rho_t(\theta) = \exp\big(\log \pi_\theta(y_t|s_t) - \log \pi_{\theta_{\text{old}}}(y_t|s_t)\big)$$
   **教师 $\pi_T$ 绝不能进入 $\rho_t(\theta)$ 的分母！** 教师仅在两个正交槽位工作：要么以逐词元优势增量 $A_t = A_i^{\text{GRPO}} + \lambda_{\text{opd}} \operatorname{sg}(\log \pi_T(y_t|s_t) - \log \pi_{\theta_{\text{old}}}(y_t|s_t))$ 注入策略梯度，要么作为独立闭式蒸馏损失 $\mathcal{L} = \mathcal{L}_{\text{GRPO}} + \lambda_{\text{distill}} \mathcal{L}_{\text{distill}}(\pi_\theta, \pi_T)$ 叠加（且此时应关闭原有的 SFT 参考模型 KL `use_kl_loss=False`，防止学生被旧底座和强教师双向拉扯）。

---

### 3. 分布式推理服约束下的系统落地与生产失败模式治理

#### 3.1 为什么截断 Top-$K$ KL 会出现负值？`veRL` 尾桶感知 KL（Tail-Aware / Ghost-Token KL）

在现代生产框架（如 `veRL` 异步教师池，部署超大尺寸 `Qwen3-235B` 或多领域专家教师）中，教师运行在独立的 vLLM / SGLang 推理集群上（将 `prompt_ids + student_response_ids` 拼作输入做单步 Prefill，`response_length := 1`）。倘若跨节点传输全词表（$V \approx 152\text{K}$）浮点 Logits，单条 $8\text{K}$ 轨迹就要搬运逾 $2.4\text{ GB}$ 数据！因此推理引擎仅支持回传：**① 学生采样词元的精确对数概率**（供 PG-OPD `k1` 使用），或 **② 教师概率最高的 Top-$K$ 词元索引 $T_k(s_t)$ 及其对数概率**（如 $K=32$ 或 $128$，供分布级 GKD-OPD 使用；注意推理引擎不支持按学生任意 Top-$K$ 索引反向 Gather，故分布级接口天然适配前向 KL）。

然而对照 `veRL` 源码（`verl/trainer/distillation/fsdp/losses.py` 第 76–115 行与 `tail_kl.py`），若直接在教师 Top-$K$ 子集上做朴素截断求和：
$$\mathcal{L}_{\text{trunc}}^{(k)}(s_t) = \sum_{v \in T_k} \pi_T(v|s_t) \log \frac{\pi_T(v|s_t)}{\pi_\theta(v|s_t)}$$
会引发严重的数学破缺——因为子集概率和 $P_k = \sum_{v \in T_k}\pi_T(v|s_t) \le 1$ 与 $Q_k = \sum_{v \in T_k}\pi_\theta(v|s_t) \le 1$ 均未归一化为 $1$！当学生在教师 Top-$K$ 集合上过度集中概率（$Q_k > P_k$，例如教师 $P_k = 0.70$ 留了 $0.30$ 长尾给其他合理表达，而学生 $Q_k = 0.95$）时，**$\mathcal{L}_{\text{trunc}}^{(k)}$ 会直接变成负数**；若简单用 `clamp(min=0)` 截断，所有被学生高估的词元梯度瞬间归零，且 $T_k$ 之外的 $V - K$ 个词元完全失去约束。

**尾桶感知 KL（`forward_kl_topk_tail` / Ghost-Token KL）**在不增加任何教师网络传输字节的前提下，把 $T_k$ 之外的所有词元折叠成第 $K+1$ 个聚合尾桶（Tail Bucket），构造两个严格归一化的 $(K+1)$ 类粗粒化分布 $\tilde{P} = [\pi_T|_{T_k},\, 1 - P_k]$ 与 $\tilde{Q} = [\pi_\theta|_{T_k},\, 1 - Q_k]$：
$$\mathcal{L}_{\text{tail}}^{(k)}(s_t) = \sum_{v \in T_k} \pi_T(v|s_t) \log \frac{\pi_T(v|s_t)}{\pi_\theta(v|s_t)} + (1 - P_k) \log \frac{1 - P_k}{\max(1 - Q_k, \epsilon_{\text{tail}})}$$
由信息论数据处理不等式（Data Processing Inequality），$\mathcal{L}_{\text{tail}}^{(k)}(s_t)$ 既是两个合法概率分布的精确 KL（恒满足 $0 \le \mathcal{L}_{\text{tail}}^{(k)}(s_t) \le D_{\text{KL}}(\pi_T \| \pi_\theta)$），又能向全部 $V-K$ 个非 Top-$K$ 词元回传解析梯度（同时配合 `_chunked_topk_log_probs` 分块流式计算 `logsumexp`，免除学生端 `[B, T, V]` `log_softmax` 显存峰值，支撑 $\ge 64\text{K}$ 超长上下文蒸馏）。

```text
生产级三阶段蒸馏与多专才教师整合（MOPD）流水线拓扑：
Stage 1 (Off-Policy SFT 冷启动) : 强教师生成合成轨迹 -> 学生交叉熵微调（对齐思维链格式与基础支撑集，弥合大尺寸鸿沟）
                                      │
Stage 2 (On-Policy Distillation): 学生自采样 y ~ π_θ(·|x) + 严格屏蔽 Prompt/EOS 后填充位 (labels[:prompt_len] = -100)
                                      ├──► [单教师 / MOPD 路由池 (按 data_source 分发至 Math / Code / Chat 专才教师)]
                                      │        ├─ 灰盒采样接口: 回传 log π_T(y_t|s_t) ──► PG-OPD (k1 有符号优势 + PPO Clip)
                                      │        └─ Top-K 分布接口: 回传 Top-K logprobs ──► Tail-Aware KL (K+1 尾桶精确下界)
                                      ▼
Stage 3 (OPD + RLVR 按需融合)   : 叠加可验证结果奖励 R_task，突破纯模仿天花板并抑制奖励黑客与长度失控
```

#### 3.2 生产三大高频失败模式与工程护栏

| 失败模式 | 现象与底层机理 | 生产级监控与根治方案 |
| :--- | :--- | :--- |
| **长度膨胀与截断崩塌（Truncation Collapse）** | 逆向 KL 寻峰鼓励学生不断续写教师偏好的高概率连接词，平均生成长度单调暴涨直至撞上 `max_tokens` 硬截断；被截断未完残篇占满批次词元，引发梯度偏置与验证集断崖下跌 | ① 损失归约严禁用序列求和（`sum`），必须按有效生成词元数归一化（Per-Token Mean / 全局 `num_items_in_batch`）；② 监控 `truncation_rate < 5%`，配置宽松生成上限或长度惩罚 |
| **师生能力/思维模式鸿沟（Capability & Pattern Gap）** | 如直接拿 $1.5\text{B}$ Base 蒸馏 $671\text{B}$ 教师，学生采样全落在教师概率趋零区：一方面单步逆向 KL 因 $-\log \pi_T \to +\infty$ 触发极端梯度尖峰，另一方面学生永远踩不到教师核心推理模态（`Rethinking OPD, arXiv:2604.13016`） | ① **两阶段铁律**：先用离线教师轨迹 SFT 冷启动拉近思维模式与支撑集，再切 OPD；② 对对数概率设下界保护（`log_prob_min_clamp`）或引入中间尺寸桥梁教师（如 $235\text{B} \to 32\text{B} \to 8\text{B}$） |
| **前缀错切与 EOS 后泄漏（Masking Misalignment）** | 左填充或变长批次下若按批最大宽度切片而非逐样本 `prompt_len` 掩码，或未屏蔽首个 `<eos>` 之后的填充词元（对照 `TRL` `gkd_trainer.py` 第 340–404 行），模型会把注意力浪费在模仿填充噪声上 | 严格构造因果错位掩码（`logits[:, :-1]` 对齐 `labels[:, 1:]`），逐样本将 Prompt 区间及首个停止符（含多停止符列表 `<\|eot_id\|>`）之后全部置 `-100` |

---

### 4. 标准库数值仿真验证：寻峰散度、PG-OPD 无偏估计与尾桶 KL

下面的零依赖 Python 3 标准库脚本端到端验证了上述四项核心定理：（1）容量受限学生在双峰教师分布下，前向 KL 将逾 $99\%$ 概率堆在双峰间的非法低概率区，而逆向 KL 将非法区概率压至 $<1\%$，且在策略纠偏显著消除 24 步复合曝光误差；（2）采样词元策略梯度（`k1` 配合闭式 KL 基线）的数学期望与精确逆向 KL 梯度在机器精度 $10^{-16}$ 下完全一致且显著降低方差，而漏加 `stopgrad` 会令期望梯度恒等于 $0$，误用 `-k3` 作奖励会对被低估的教师最优词元给出反向负激励；（3）朴素截断 Top-$K$ 前向 KL 会跌破 $0$ 出现负值，而尾桶感知 KL 严格恢复非负下界并与 `TRL` 广义 JSD 端点对齐：

```python
import math
from typing import Dict, List, Tuple


def softmax_1d(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def verify_fkl_vs_rkl_and_exposure_bias() -> Dict[str, float]:
    """1. Compare Forward KL (mode-covering) vs Reverse KL (mode-seeking) on a bimodal teacher."""
    # Teacher has two sharp valid modes at token 0 and token 3, near-zero bridge at tokens 1, 2
    p_t = [0.499, 0.001, 0.001, 0.499]
    # Under-expressive student restricted to a 1-parameter Gaussian-like unimodal family centered at mu in [-1.8, 1.8]
    coords = [-1.5, -0.5, 0.5, 1.5]
    sigma2 = 0.16

    best_fkl = (float("inf"), 0.0, [])
    best_rkl = (float("inf"), 0.0, [])
    for step in range(-180, 181):
        mu = step / 100.0
        q = softmax_1d([-((x - mu) ** 2) / (2.0 * sigma2) for x in coords])
        fkl = sum(pt * math.log(pt / qi) for pt, qi in zip(p_t, q))
        rkl = sum(qi * math.log(qi / pt) for pt, qi in zip(p_t, q))
        if fkl < best_fkl[0]:
            best_fkl = (fkl, mu, q)
        if rkl < best_rkl[0]:
            best_rkl = (rkl, mu, q)

    fkl_forbidden_mass = best_fkl[2][1] + best_fkl[2][2]  # mass placed on invalid bridge tokens {1, 2}
    rkl_forbidden_mass = best_rkl[2][1] + best_rkl[2][2]

    # Exposure bias compounding over horizon T=24: off-policy O(T^2 * eps) vs on-policy O(T * eps)
    # State 0 = on-track (per-step mistake eps=0.02); State 1 = off-track unvisited by teacher (off-policy err=0.50)
    horizon, eps, off_track_err = 24, 0.02, 0.50
    p_off_track = 0.0
    off_policy_expected_errors = 0.0
    on_policy_expected_errors = 0.0
    for _ in range(horizon):
        step_err_off = (1.0 - p_off_track) * eps + p_off_track * off_track_err
        off_policy_expected_errors += step_err_off
        p_off_track = p_off_track + (1.0 - p_off_track) * eps  # once off-track without recovery, stays off-track
        on_policy_expected_errors += eps  # teacher supervises recovery on student-visited states

    return {
        "fkl_forbidden_mass": fkl_forbidden_mass,
        "rkl_forbidden_mass": rkl_forbidden_mass,
        "off_policy_errors": off_policy_expected_errors,
        "on_policy_errors": on_policy_expected_errors,
    }


def verify_opd_gradient_estimators() -> Dict[str, float]:
    """2. Verify exact Reverse KL gradient == E[PG k1 + baseline], and why un-detached k1 or k3-as-PG-reward fail."""
    t_logits = [2.2, 1.1, -2.5, -3.5]
    s_logits = [0.5, 1.8, 1.4, 0.2]
    p_t = softmax_1d(t_logits)
    q_s = softmax_1d(s_logits)
    v_size = len(s_logits)

    # For softmax q_v = softmax(z_v), d(log q_y)/d(z_i) = 1_{i==y} - q_i
    # Exact gradient of D_KL(q_s || p_t) = sum_y q_y (log q_y - log p_t) w.r.t. student logits z_i:
    r_k1 = [math.log(q_s[y]) - math.log(p_t[y]) for y in range(v_size)]  # k1 estimator (signed!)
    baseline_kl = sum(q_s[y] * r_k1[y] for y in range(v_size))            # closed-form full-vocab KL

    exact_grad = [0.0] * v_size
    pg_k1_cv_grad = [0.0] * v_size     # Route B: E_y [ grad_z log q(y) * stopgrad(r_k1(y) - baseline) ]
    naive_undetached_grad = [0.0] * v_size  # BUG 1: differentiating (log q(y) - log p(y)) directly without stopgrad!

    for y in range(v_size):
        grad_log_q_y = [(1.0 if i == y else 0.0) - q_s[i] for i in range(v_size)]
        for i in range(v_size):
            # Exact / Route A full-vocab gradient uses E_y[grad_log_q_y * (r_k1 + 1)] == E_y[grad_log_q_y * r_k1]
            exact_grad[i] += q_s[y] * grad_log_q_y[i] * r_k1[y]
            pg_k1_cv_grad[i] += q_s[y] * grad_log_q_y[i] * (r_k1[y] - baseline_kl)
            # Naive pathwise derivative of (log q_y - log p_y) w.r.t z_i drops log p_y completely: just grad_log_q_y!
            naive_undetached_grad[i] += q_s[y] * grad_log_q_y[i]

    max_exact_vs_pg_diff = max(abs(a - b) for a, b in zip(exact_grad, pg_k1_cv_grad))
    max_naive_grad_norm = max(abs(g) for g in naive_undetached_grad)  # E_y[grad log q_y] == 0 identically!

    # Monte Carlo variance comparison across all categorical outcomes weighted by q_s:
    var_no_cv = sum(
        q_s[y] * sum((((1.0 if i == y else 0.0) - q_s[i]) * r_k1[y] - exact_grad[i]) ** 2 for i in range(v_size))
        for y in range(v_size)
    )
    var_with_cv = sum(
        q_s[y] * sum((((1.0 if i == y else 0.0) - q_s[i]) * (r_k1[y] - baseline_kl) - exact_grad[i]) ** 2 for i in range(v_size))
        for y in range(v_size)
    )

    # BUG 2: Why non-negative k3 = (p_t/q_s - 1) - log(p_t/q_s) >= 0 fails as negative PG reward (-k3):
    # Suppose student currently UNDERESTIMATES teacher's best token y=0 (q_s[0]=0.227 < p_t[0]=0.708)
    # and MATCHES teacher at mediocre token y=1 (say q_s[1]=0.558 > p_t[1]=0.236).
    # True PG reward (-r_k1 = log p_t - log q_s) is POSITIVE (+1.138) on token 0, pushing q_s[0] UP.
    # But -k3 is NEGATIVE (-0.981) on token 0 AND closer to 0 (-0.281) on token 1 -> pushes q_s[0] DOWN!
    ratio_0 = p_t[0] / q_s[0]
    k3_token0 = (ratio_0 - 1.0) - math.log(ratio_0)
    signed_reward_token0 = -r_k1[0]   # +1.138 > 0 (reinforce underestimated teacher mode!)
    wrong_k3_reward_token0 = -k3_token0  # -0.981 < 0 (penalizes underestimated teacher mode!)

    return {
        "max_exact_vs_pg_diff": max_exact_vs_pg_diff,
        "max_naive_grad_norm": max_naive_grad_norm,
        "var_reduction_ratio": var_no_cv / var_with_cv,
        "signed_reward_token0": signed_reward_token0,
        "wrong_k3_reward_token0": wrong_k3_reward_token0,
    }


def verify_topk_tail_kl_and_gkd_jsd() -> Dict[str, float]:
    """3. Verify Top-K truncated KL negativity bug vs Tail-Aware (Ghost-Token) KL & GKD JSD endpoint limits."""
    # Vocab=6, Top-K=2. Teacher top-2 = {0, 1} with mass P_k = 0.70; Student over-allocates Q_k = 0.95 on {0, 1}!
    p_full = [0.45, 0.25, 0.10, 0.08, 0.07, 0.05]
    q_full = [0.60, 0.35, 0.02, 0.01, 0.01, 0.01]
    topk_idx = [0, 1]

    full_fkl = sum(p * math.log(p / q) for p, q in zip(p_full, q_full))
    trunc_topk_kl = sum(p_full[i] * math.log(p_full[i] / q_full[i]) for i in topk_idx)  # NEGATIVE (-0.2137)!

    p_mass = sum(p_full[i] for i in topk_idx)
    q_mass = sum(q_full[i] for i in topk_idx)
    tail_bucket_kl = (1.0 - p_mass) * math.log((1.0 - p_mass) / max(1.0 - q_mass, 1e-6))
    tail_aware_kl = trunc_topk_kl + tail_bucket_kl  # Exact (K+1)-class coarse-grained KL: 0 <= tail_aware <= full_fkl!

    # Verify TRL GKDTrainer generalized_jsd_loss convention:
    # beta == 0.0 yields Forward KL D(p_T || q_S), beta == 1.0 yields Reverse KL D(q_S || p_T) in TRL's code.
    fkl_exact = full_fkl
    rkl_exact = sum(q * math.log(q / p) for p, q in zip(p_full, q_full))

    def trl_generalized_jsd(p_t_dist: List[float], q_s_dist: List[float], beta: float) -> float:
        if beta == 0.0:
            # F.kl_div(input=student_log_probs, target=teacher_log_probs) = sum p_T * (log p_T - log q_S) = Forward KL
            return sum(pt * math.log(pt / qs) for pt, qs in zip(p_t_dist, q_s_dist))
        if beta == 1.0:
            # F.kl_div(input=teacher_log_probs, target=student_log_probs) = sum q_S * (log q_S - log p_T) = Reverse KL
            return sum(qs * math.log(qs / pt) for pt, qs in zip(p_t_dist, q_s_dist))
        mix = [(1.0 - beta) * qs + beta * pt for pt, qs in zip(p_t_dist, q_s_dist)]
        kl_t = sum(pt * math.log(pt / m) for pt, m in zip(p_t_dist, mix))
        kl_s = sum(qs * math.log(qs / m) for qs, m in zip(q_s_dist, mix))
        return beta * kl_t + (1.0 - beta) * kl_s

    jsd_b0 = trl_generalized_jsd(p_full, q_full, 0.0)
    jsd_b1 = trl_generalized_jsd(p_full, q_full, 1.0)
    jsd_mid = trl_generalized_jsd(p_full, q_full, 0.5)

    return {
        "full_fkl": full_fkl,
        "trunc_topk_kl": trunc_topk_kl,
        "tail_aware_kl": tail_aware_kl,
        "jsd_b0_diff_fkl": abs(jsd_b0 - fkl_exact),
        "jsd_b1_diff_rkl": abs(jsd_b1 - rkl_exact),
        "jsd_mid": jsd_mid,
    }


if __name__ == "__main__":
    eb = verify_fkl_vs_rkl_and_exposure_bias()
    assert eb["fkl_forbidden_mass"] > 0.70 and eb["rkl_forbidden_mass"] < 0.05
    assert eb["off_policy_errors"] > 4.0 * eb["on_policy_errors"]

    pg = verify_opd_gradient_estimators()
    assert pg["max_exact_vs_pg_diff"] < 1e-12, "Expected PG(k1 - baseline) must match exact Reverse KL gradient!"
    assert pg["max_naive_grad_norm"] < 1e-12, "Un-detached sampled k1 has zero expected teacher gradient!"
    assert pg["var_reduction_ratio"] > 1.5, "Closed-form KL baseline must reduce single-sample PG variance!"
    assert pg["signed_reward_token0"] > 0.0 and pg["wrong_k3_reward_token0"] < 0.0

    tk = verify_topk_tail_kl_and_gkd_jsd()
    assert tk["trunc_topk_kl"] < 0.0, "Uncorrected Top-K truncated KL can become negative!"
    assert 0.0 < tk["tail_aware_kl"] <= tk["full_fkl"] + 1e-12, "Tail-aware KL must satisfy data-processing inequality!"
    assert tk["jsd_b0_diff_fkl"] < 1e-12 and tk["jsd_b1_diff_rkl"] < 1e-12 and tk["jsd_mid"] > 0.0

    print(
        f"[Mode & Exposure] forbidden_mass: FKL={eb['fkl_forbidden_mass']:.1%} vs RKL={eb['rkl_forbidden_mass']:.2%}; "
        f"24-step errors: off_policy={eb['off_policy_errors']:.2f} vs on_policy={eb['on_policy_errors']:.2f}"
    )
    print(
        f"[OPD Estimators] |grad_exact - grad_PG_k1|={pg['max_exact_vs_pg_diff']:.1e}, "
        f"|E[grad_undetached]|={pg['max_naive_grad_norm']:.1e}, CV_var_reduction={pg['var_reduction_ratio']:.2f}x; "
        f"underest_mode_reward: -k1={pg['signed_reward_token0']:+.3f} vs -k3={pg['wrong_k3_reward_token0']:+.3f}"
    )
    print(
        f"[TopK-Tail & JSD] trunc_topk_kl={tk['trunc_topk_kl']:+.4f} (neg!) -> "
        f"tail_aware_kl={tk['tail_aware_kl']:.4f} <= full_fkl={tk['full_fkl']:.4f}; "
        f"TRL_JSD(beta=0.5)={tk['jsd_mid']:.4f}"
    )
```

运行输出：

```text
[Mode & Exposure] forbidden_mass: FKL=99.8% vs RKL=0.67%; 24-step errors: off_policy=2.78 vs on_policy=0.48
[OPD Estimators] |grad_exact - grad_PG_k1|=1.7e-16, |E[grad_undetached]|=7.6e-17, CV_var_reduction=1.80x; underest_mode_reward: -k1=+1.766 vs -k3=-3.083
[TopK-Tail & JSD] trunc_topk_kl=-0.2136 (neg!) -> tail_aware_kl=0.3240 <= full_fkl=0.3304; TRL_JSD(beta=0.5)=0.0595
```

## 延伸 / 追问

**追问 1：当师生使用完全不同的分词器（Cross-Tokenizer，如把 `DeepSeek-V3` 词表蒸馏到 `Qwen` 或端侧自研词表）时，为什么标准逐词元 OPD 直接失效？工程上有哪些可行解法？**

标准 OPD（无论是 `TRL` 的 `GKDTrainer` 还是 `veRL` 的 `forward_kl_topk_tail` / `k1`）都在初始化时强制校验 `student_vocab_size == teacher_vocab_size` 且要求同一字节序列切出完全一致的 Token 边界：因为逐位置散度 $D(\pi_\theta(\cdot|s_t) \| \pi_T(\cdot|s_t))$ 要求下标 $v$ 在师生词表中指代同一个离散事件，且第 $t$ 步条件前缀 $s_t$ 对应的字符切点严格对齐；一旦分词不同（例如教师把 `"1024"` 切成 1 个词元，学生切成 2 个词元），两边序列长度与条件概率空间彻底错位。工程上有三条主流出路：（1）**序列级 / 跨分词器最优传输对齐（如 ULD / GOLD / MinED）**：将学生采样出的解码文本重新喂给教师分词编码，按字符跨度（Character Span）对齐公共前缀切点，并在局部子词分布间通过动态时间规整（DTW）或 Wasserstein 最优传输距离替代逐 ID KL；（2）**字节级边缘化（Byte-Level Probability Marginalization）**：将师生词元概率统一投射到共享的 UTF-8 字节级自回归条件分布上再计算采样字节的 `k1` 对数比；（3）**黑盒 / 准则式 OPD（Black-Box / Rubric OPD）**：当教师甚至是完全不返回 Logprobs 的闭源 API 时，退化为由教师对学生自采样轨迹生成细粒度过程评判（Rubric / Critique）或局部改写，转为步级优势信号训练。

**追问 2：什么是“在线策略自蒸馏（On-Policy Self-Distillation, OPSD）”与“提示词蒸馏（Context / Prompt Distillation）”？没有更大参数量的外部教师时，学生模型为什么能“自己教自己”变强？**

两者的核心奥秘都在于**上下文信息的不对称性（Privileged Context Asymmetry）**：虽然教师和学生共享同一套（或同尺寸 EMA 冻结副本）模型权重，但教师端拥有学生推理时拿不到的“特权先验信息”。具体而言：（1）在 **提示词 / 上下文蒸馏（Prompt Distillation，如 Tinker Cookbook Recipe）** 中，教师输入挂载了长达数千字的超长复杂业务规则、Few-Shot 范例或安全宪法（$\pi_T(\cdot | c_{\text{sys}}, x, y_{<t})$），而学生只接收精简用户提问（$\pi_\theta(\cdot | x, y_{<t})$）；学生在无长系统提示词下自采样生成回答，并在自身访问的每个状态上对齐带完整规则的教师分布，从而把高昂的在线 Prompt KV Cache 成本永久“编译内化”进模型权重；（2）在 **推理自蒸馏（OPSD，`arXiv:2601.18734`）** 中，针对训练集中带标准参考解答 $y^\star$ 的数学/代码难题，教师侧在 Prompt 中额外注入参考答案或解题提示作为特权后验（$\pi_{\theta^-}(\cdot | x, y^\star, y_{<t})$），学生侧仅看裸题 $x$ 自采样轨迹 $y \sim \pi_\theta(\cdot|x)$——当学生推理走偏时，看过参考答案的同尺寸教师能立即在学生当前前缀上给出高信噪比的逐词元纠偏分布，无需昂贵的超大外部教师即可高效激活推理潜能。

**追问 3：多专才教师在线蒸馏（Multi-Teacher OPD, MOPD，如 MiMo-V2-Flash、GLM-5 与 Nemotron-Cascade 2）相比多奖励模型混合强化学习（Multi-RM Mixed RL）为什么成为旗舰基座整合阶段（Model Consolidation）的新宠？**

在旗舰模型发布的最后整合阶段，团队往往需要先分别针对数学推理、代码生成、SWE 多轮工具调用、创意写作与安全对齐训练出多个领域专才模型（Domain Specialists），再融合回单一全能基座。传统做法是在统一的多任务混合 RL 中同时挂载多个规则验证器与奖励模型，但这面临极其棘手的**跨领域奖励尺度冲突（Reward Scale Interference）与梯度稀疏失衡**：代码沙箱跑一次测试耗时数分钟只给一个 $0/1$ 分，而闲聊 RM 每条都给连续稠密分，稍有不慎某领域的优势方差就会吞没其他领域，或者引发跨领域遗忘。采用 **MOPD**（对照 `veRL` 的 `distillation.teacher_key="data_source"` 路由机制）时，不同领域的学生自采样轨迹被自动路由给对应的领域专才教师推理池计算逐词元对数概率或 Top-$K$ 尾桶 KL——所有领域被天然统一到**同一个无量纲物理尺度（纳特/词元的 KL 散度或对数概率比）**，每一步每个词元都享有同质的稠密分布监督，既消除了多 RM 调权炼丹，又彻底避开了离线权重平均（Model Soup）在非线性专才分化过大时的精度折损。

## 常见误区

- **误区一：认为 `DeepSeek-R1-Distill-Qwen` 或 `Gemma 2` 官方蒸馏流程就是 On-Policy Distillation（OPD）**。概念边界必须严格厘清：`DeepSeek-R1-Distill` 官方流水线是由 R1 教师离线生成 80 万条精选推理轨迹后对小模型做纯监督微调（Off-Policy Hard-Label SFT），既无学生自采样也无教师 KL 信号；`Gemma 2/3` 官方主蒸馏是在固定预训练/指令语料上匹配教师软分布（Off-Policy Soft-Target KD）。唯有包含**训练期学生在线自采样（$y \sim \pi_\theta$）+ 教师在学生状态上实时打分**（如 MiniLLM、GKD、Qwen3 小尺寸模型后训练第二阶段、MiMo-V2-Flash MOPD）才属于真正的 OPD；实战中离线 SFT 常作为 OPD 不可或缺的第一阶段冷启动底座。
- **误区二：写采样词元 OPD 时直接对 `log_pi_student(y_t) - log_pi_teacher(y_t)` 调用 `.backward()`，或者把 `veRL` 默认的非负 `k3` 散度直接取负塞进策略梯度奖励**。前者漏掉了 REINFORCE 得分函数法必需的 `stopgrad` 权重封装，由于教师项对学生参数导数为零，反传梯度变成纯 $\nabla_\theta \log \pi_\theta(y_t|s_t)$（期望恒为零，完全丢弃教师指导）；后者混淆了“直接对闭式可微代理损失求导”与“作为策略梯度标量奖励乘上 $\nabla_\theta \log \pi_\theta$”的符号要求——非负的 $k_3$ 对正负偏离一视同仁给出正惩罚，作为负奖励时连被学生低估的教师最优词元也会一并打压，PG-OPD 必须使用保留正负方向的 `k1` 对数概率差。
- **误区三：认为从分布式教师推理服拉回 Top-$K$ 对数概率后，直接算 $\sum_{v \in T_k} \pi_T(v) \log(\pi_T(v)/\pi_\theta(v))$ 就是合法的近似前向 KL**。由于截断后的子集概率质量之和小于 $1$，一旦学生在教师 Top-$K$ 词元上的总概率 $Q_k$ 超过教师总概率 $P_k$，该截断式就会算出负损失；用 `clamp(min=0)` 硬截断则会抹杀过估计词元的修正梯度并放任非 Top-$K$ 尾部失控。正确做法是引入第 $K+1$ 个聚合尾桶项 $(1-P_k)\log\frac{1-P_k}{\max(1-Q_k, \epsilon)}$（即 `forward_kl_topk_tail`），在零额外通信开销下恢复严格非负的粗粒化精确 KL。

## 参考

- [wanshuiyin/ARIS-in-AI-Offer — LLM On-Policy Distillation (OPD) 面试教程与 25 题解析（Pinned Commit `59636aab`）](https://github.com/wanshuiyin/ARIS-in-AI-Offer/blob/59636aab0042e8aef8baec9c4f2a3dd5bde07096/docs/tutorials/llm_opd_tutorial.md)（公开面试题线索来源一：涵盖前向/逆向 KL 寻峰、曝光偏差阶数、Route A/B 梯度估计、控制变量与生产塌缩模式；核实日期：2026-12-16）
- [bojieli/ai-infra-book — 2026 大模型 RL 与后训练面试题单深解（Pinned Commit `382e7feb`）](https://github.com/bojieli/ai-infra-book/blob/382e7febec1baa2e481c5820b6816e2d30ced355/references/interviews/2026-09-09/eleventh-pass/rl-secondary.md)（公开面试题线索来源二：涵盖 OPD 相比 SFT 与稀疏 RL 的状态对齐定位及系统吞吐边界；核实日期：2026-12-16）
- [Gu et al., *MiniLLM: Knowledge Distillation of Large Language Models* (ICLR 2024, arXiv:2306.08543)](https://arxiv.org/abs/2306.08543) 与 [microsoft/LMOps `minillm/losses.py` & `sampler.py`（Pinned Commit `1518d708`）](https://github.com/microsoft/LMOps/blob/1518d70818d2ae2a0344247315e14714996d493f/minillm/minillm/losses.py)
- [Agarwal et al., *On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes* (GKD, ICLR 2024, arXiv:2306.13649)](https://arxiv.org/abs/2306.13649) 与 [Hugging Face TRL `gkd_trainer.py`（Pinned Commit `35e348da`）](https://github.com/huggingface/trl/blob/35e348dad6577986df9ab7fd0731f12205d2ae8f/trl/experimental/gkd/gkd_trainer.py)
- [Yang et al., *Qwen3 Technical Report* (arXiv:2505.09388)](https://arxiv.org/abs/2505.09388)、[Song & Zheng, *A Survey of On-Policy Distillation for Large Language Models* (arXiv:2604.00626)](https://arxiv.org/abs/2604.00626) 与 [Li et al., *Rethinking On-Policy Distillation of Large Language Models* (arXiv:2604.13016)](https://arxiv.org/abs/2604.13016)
- [veRL Official Documentation & FSDP Distillation Losses — `docs/algo/opd.md`（Pinned Commit `3108bebc`）](https://github.com/verl-project/verl/blob/3108bebc2d2f2bbe4642cd95f82a778667252d39/docs/algo/opd.md)、[`verl/trainer/distillation/fsdp/losses.py`（Pinned Commit `4b10abad`）](https://github.com/verl-project/verl/blob/4b10abad366ab881636d279363ae77a01b11b51b/verl/trainer/distillation/fsdp/losses.py) 与 [Thinking Machines `tinker-cookbook` OPD Recipe（Pinned Commit `88fb643c`）](https://github.com/thinking-machines-lab/tinker-cookbook/blob/88fb643c913341279f7c7a666e1e8fbb5c6e8f63/tinker_cookbook/recipes/distillation/on_policy_distillation.py)
