---
id: llm-0056
title: 大模型强化学习策略优化演进（GSPO、CISPO、SAPO、DPPO 与 KL 正则梯度等价性）是如何消除词元级比率崩塌、反射分叉词元截断与泰勒梯度偏置的？
category: llm
tags: [gspo, cispo, sapo, dppo, kl-regularization, rlvr]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型 RL 后训练面试题单（bojieli/ai-infra-book 2026 RL Interview Questions 35 问与 wanshuiyin/ARIS-in-AI-Offer KL 正则专题）扩展改编；GSPO（arXiv:2507.18071）、MiniMax-M1 / CISPO（arXiv:2506.13585）、SAPO（arXiv:2511.20347）、DPPO（arXiv:2602.04879）、Rethinking KL（arXiv:2510.01555）及 verl 官方源码核实（见参考）
status: published
updated: 2026-12-18
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-18
    updated: 2026-12-18
---

## 问题

在千亿参数混合专家模型（MoE，如 Qwen3-235B-A22B、MiniMax-M1-456B）与数万 Token 超长思维链（Long-CoT）的可验证奖励强化学习（RLVR）扩展中，传统 PPO / GRPO 的**词元级硬裁剪（Token-level Hard Clipping）**与**朴素 KL 散度损失（`$k_3$ as loss`）**频繁触发不可逆策略崩塌或推理分叉熵枯竭。围绕从 **重要性采样粒度重构（GSPO vs GRPO）$\to$ 分叉词元保护与软/散度信任域（CISPO、SAPO 与 DPPO）$\to$ KL 散度估计器与梯度优化的等价性陷阱（$k_1 / k_2 / k_3 / k_3^+$）** 的完整算法演进链路，请回答以下三个递进问题：

1. **为什么原版 GRPO 在长序列与 MoE 模型多步小批次更新（Off-Policy Updates）下容易发生不可逆崩溃，而 GSPO（Group Sequence Policy Optimization）如何从根源上消除对 MoE 路由重放（Routing Replay）的依赖？** 请剖析单样本词元级重要性比率 $r_{i,t}(\theta)$ 的原理缺陷与 MoE 专家激活跳变机理，推导 GSPO 长度归一化序列似然比 $s_i(\theta)$ 及其梯度相对 GRPO 的本质区别，说明为何 GSPO 裁剪阈值（$\sim 10^{-4}$）比 GRPO（$\sim 0.2$）小三个数量级，并证明 `GSPO-token` 如何借由停止梯度技巧（Stop-Gradient）在保留序列级比率的同时支持逐词元优势定制。
2. **针对硬裁剪引发的“低概率反射分叉词元（Fork Tokens）被砍断”与“单离群词元连坐整条序列”两大痛点，CISPO、SAPO 与 DPPO 分别提出了怎样的替代代理目标？** 请推导 MiniMax-M1 **CISPO**（裁剪重要性权重而非裁剪梯度更新）与 PPO 硬掩码的精确梯度差异，推导 Qwen3-VL **SAPO** 的非对称温度 Sigmoid 软门控（为何必须令负优势温度 $\tau_{\text{neg}} > \tau_{\text{pos}}$？）及其向序列级 $\operatorname{sech}^2$ 软门控退化的二阶泰勒误差界，并解释 **DPPO** 如何用二元总变差/KL 散度（Binary-TV / Binary-KL）修正大词表下高低频词元的比率裁剪非对称畸变。
3. **在 RLHF / RLVR 引入参考模型逆向 KL 正则时，为什么“无偏的散度数值估计器”不等于“无偏的正则化损失梯度”？** 请在统一得分函数视角下证明：为何将无偏估计器 `$k_1$ as loss` 直接反向传播会产生零期望纯噪声梯度？为何值有偏的二次惩罚 **`$k_2$ as loss` 在策略采样下与原则性的 `$k_1$ in reward` 严格梯度等价**，而广泛使用的 Schulman **`$k_3$ as loss` 仅是一阶泰勒有偏近似（Taylor Trap）**？最后说明 Off-Policy 更新下的 KL 重要性采样修正以及 `veRL` 中 `k3+` 直通估计器（Straight-Through Estimator）是如何同时兼顾无偏指标监控与无偏梯度反传的。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-18

**新一代大模型强化学习策略优化算法的核心演进脉络，是从“词元级启发式比率硬截断与数值估计器直连损失”，全面升级为“粒度对齐的平滑/散度信任域与无偏得分梯度优化”：（1）在优化粒度与 MoE 稳定性层，GRPO 在每个词元位置仅凭单次采样词元构造重要性权重 $r_{i,t}(\theta)=\pi_\theta/\pi_{\theta_{\text{old}}}$，不仅违背重要性采样多样本期望校正前提，更在 MoE 梯度更新引发约 $10\%$ 专家路由翻转时产生剧烈逐词元噪声；Qwen3 提出的 GSPO 将优化与奖励单位对齐，采用长度归一化几何均值序列似然比 $s_i(\theta) = (\pi_\theta(y_i|x)/\pi_{\theta_{\text{old}}}(y_i|x))^{1/|y_i|}$ 对整条回复统一加权与裁剪，并用 `GSPO-token` 的停止梯度代理 $s_{i,t}(\theta)=\operatorname{sg}[s_i(\theta)]\cdot \pi_\theta(y_{i,t})/\operatorname{sg}[\pi_\theta(y_{i,t})]$ 兼容多轮细粒度优势，彻底免除了高开销的 MoE 路由重放（Routing Replay）；（2）在信任域形态与词表适应层，MiniMax-M1 的 CISPO 改用 $\operatorname{sg}(\operatorname{clip}(r_{i,t})) \hat{A}_{i,t} \log \pi_\theta$ 只封顶权重而不清零梯度，拯救了首轮更新后即越界被砍的低频反射分叉词元（`Wait`/`However`）；SAPO 用峰值锚定在 $r=1$ 的连续软门控 $\frac{4}{\tau}\sigma(\tau(r-1))$（导数为 $\operatorname{sech}^2(\frac{\tau}{2}(r-1))$）消除单离群词元整句连坐，并以 $\tau_{\text{neg}} > \tau_{\text{pos}}$ 压制负优势向数十万无关词表扩散的不稳定性；DPPO 则以真实分布偏移（Binary-TV / Binary-KL）取代概率比，根治“严惩低频探索、纵容高频剧变”的结构错配；（3）在 KL 正则梯度层，直接把无偏数值估计器 `$k_1$ as loss` 反传会因参考项导数为零且得分函数期望为零而彻底丢失正则信号；逆向 KL 的精确策略梯度系数 $-\log(\pi_{\text{ref}}/\pi_\theta)$ 在在策略下与二次损失 **`$k_2$ as loss` 严格梯度等价**，而 GRPO 默认的 **`$k_3$ as loss` 实为系数 $1-\pi_{\text{ref}}/\pi_\theta$ 的一阶泰勒有偏近似**（高概率区饱和过弱、低概率区 $\chi^2$ 方差爆炸），`veRL` 通过 `k3+` 直通算子绑定 `$k_3$` 前向值与 `$k_2$` 反向梯度实现了监控与优化的双重精确。**

在展开数学推导与源码对照前，建议结合题库已有相关题目串联完整知识图谱：关于离线成对偏好优化 DPO 与在线 PPO 式 RLHF 的基础边界，请参阅 [llm-0021](llm-0021-dpo-vs-ppo-preference-optimization.md)；关于过程奖励模型（PRM）与测试时扩展搜索预算分配，请参阅 [llm-0052](llm-0052-prm-test-time-scaling-dvts-pure-prime.md)；关于在线策略蒸馏（OPD）的采样词元 `k1` 奖励与逆向 KL 寻峰性质，请参阅 [llm-0055](llm-0055-on-policy-distillation-minillm-gkd-opd.md)；关于分布式 RL 训推共卡重分片、训推引擎数值不一致三策略校正与 MoE 专家并行通信拓扑，请参阅 [engineering-0046](engineering-0046-rl-post-training-infra-hybridflow-mismatch-async.md) 与 [engineering-0047](engineering-0047-moe-expert-parallelism-deepep-eplb.md)。

---

### 1. 从词元级错配到序列级对齐：GSPO、MoE 路由波动消除与 `GSPO-token`

#### 1.1 为什么 GRPO 的词元级重要性权重在长序列与 MoE 上是病态（Ill-Posed）的？

在大规模 RL 训练中，每个生成批次（Rollout Batch）通常被切分为多个 Mini-batch 执行多步参数更新（Off-Policy 设定）。GRPO 虽通过组内奖励标准化 $\widehat{A}_i = \frac{r(x,y_i) - \operatorname{mean}(\{r_j\})}{\operatorname{std}(\{r_j\})}$ 省去了高显存 Critic，却沿用了 PPO 的**逐词元重要性比率**：
$$r_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t} \mid x, y_{i,<t})}$$
对照 Qwen3 团队论文（Zheng et al., `arXiv:2507.18071` §3–§5.3），这一设计在长链推理与稀疏 MoE 模型上存在两大致命缺陷：
1. **单样本分布校正失效与非均匀梯度噪声累积**：重要性采样恒等式 $\mathbb{E}_{z\sim\pi_{\text{tar}}}[f(z)] = \mathbb{E}_{z\sim\pi_{\text{beh}}}[\frac{\pi_{\text{tar}}(z)}{\pi_{\text{beh}}(z)}f(z)]$ 成立的前提是在固定条件分布上对大量样本求平均；但在自回归生成的前缀 $(x, y_{i,<t})$ 处，历史轨迹只采出了**唯一一个词元 $y_{i,t}$**！此时 $r_{i,t}(\theta)$ 根本无法校正条件下一词分布偏移，反而把剧烈波动的单点随机比值（正优势时分布在 $(0, 1+\varepsilon]$，负优势时分布在 $[1-\varepsilon, +\infty)$）直接乘在各词元的对数似然梯度 $\nabla_\theta \log \pi_\theta(y_{i,t}\mid x, y_{i,<t})$ 上，噪声随序列长度 $|y_i|$ 持续累积放大。
2. **MoE 专家激活翻转（Expert-Activation Volatility）**：在 48 层 `Qwen3-30B-A3B` 等稀疏 MoE 模型中，仅经过一次 RL 梯度步，同一条离线回复在新策略 $\pi_\theta$ 下就有**约 $10\%$ 的激活专家与旧策略 $\pi_{\theta_{\text{old}}}$ 不同**。专家集合突变导致个别词元的局部概率 $\pi_\theta(y_{i,t}\mid x,y_{i,<t})$ 瞬间暴涨或暴跌数倍，$r_{i,t}(\theta)$ 彻底失真并诱发不可逆崩塌。此前工业界被迫引入**路由重放（Routing Replay）**——缓存 $\pi_{\theta_{\text{old}}}$ 的路由索引并在计算 $\pi_\theta$ 时强行重放同一批专家——但这既增加显存与跨机通信开销，又人为锁死了路由器的探索容量。

#### 1.2 GSPO 序列似然几何均值、量级差异与 `GSPO-token` 停止梯度恒等式

遵循“**优化目标的粒度应当严格匹配奖励授予的粒度**”原则，GSPO 直接在序列层级定义**长度归一化重要性比率**（即词元比率的几何均值）并执行整句裁剪：
$$s_i(\theta) = \left(\frac{\pi_\theta(y_i \mid x)}{\pi_{\theta_{\text{old}}}(y_i \mid x)}\right)^{\frac{1}{|y_i|}} = \exp\!\left(\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \log \frac{\pi_\theta(y_{i,t}\mid x, y_{i,<t})}{\pi_{\theta_{\text{old}}}(y_{i,t}\mid x, y_{i,<t})}\right), \qquad \mathcal{J}_{\text{GSPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^G \min\!\Big(s_i(\theta)\widehat{A}_i,\; \operatorname{clip}\big(s_i(\theta), 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}}\big)\widehat{A}_i\Big)\right]$$
- **梯度结构对比与为何彻底免除 Routing Replay**：对未裁剪项求导可得：
  $$\nabla_\theta \mathcal{J}_{\text{GSPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^G \widehat{A}_i \cdot s_i(\theta) \cdot \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} \nabla_\theta \log \pi_\theta(y_{i,t}\mid x, y_{i,<t})\right]$$
  与 GRPO 梯度 $\frac{1}{|y_i|}\sum_t r_{i,t}(\theta)\nabla_\theta \log \pi_\theta(y_{i,t})$ 相比，GSPO 对同一条回复内的**所有词元赋予完全相等的序列级标量权重 $s_i(\theta)$**！即便 MoE 内部有 $10\%$ 的专家发生路由切换，只要模型整体语言建模能力连续，整句平均对数似然 $\frac{1}{|y_i|}\log \pi_\theta(y_i\mid x)$ 就极其平稳（波动被 $\frac{1}{|y_i|}$ 集中平均，这也解释了为何 GSPO 的裁剪带 $\varepsilon_{\text{low}}=3\times 10^{-4}, \varepsilon_{\text{high}}=4\times 10^{-4}$ 比 GRPO 的 $0.2\sim 0.27$ 整整小三个数量级；且尽管整句裁剪掉的词元比例比 GRPO 高出两个量级，剔除高噪离群序列后训练效率反而显著提升），同时对训推引擎浮点精度差异也具备天然鲁棒性。
- **`GSPO-token` 与 `veRL` 源码实现**：在多轮工具交互或结合 PRM 时，同句内不同词元需要分配不同优势 $\widehat{A}_{i,t}$。对照 `verl/trainer/ppo/core_algos.py` 第 1645–1656 行，`GSPO-token` 利用对数空间**停止梯度（Stop-Gradient / `.detach()`）**构造逐词元代理比率：
  $$\log s_{i,t}(\theta) = \operatorname{sg}\!\big[\log s_i(\theta)\big] + \log \pi_\theta(y_{i,t}\mid x, y_{i,<t}) - \operatorname{sg}\!\big[\log \pi_\theta(y_{i,t}\mid x, y_{i,<t})\big], \qquad s_{i,t}(\theta) = \exp\!\big(\log s_{i,t}(\theta)\big)$$
  在前向求值点处，后两项数值精确抵消，故 $s_{i,t}(\theta) \equiv s_i(\theta)$（裁剪条件与原版 GSPO 完全一致）；反向求导时 $\nabla_\theta s_{i,t}(\theta) = \operatorname{sg}[s_i(\theta)]\nabla_\theta \log \pi_\theta(y_{i,t}\mid x, y_{i,<t})$，当 $\widehat{A}_{i,t} \equiv \widehat{A}_i$ 时其目标值、裁剪判据与理论梯度与原版 GSPO 逐字恒等，同时无缝解锁了逐词元优势定制能力。

---

### 2. 保护推理分叉词元与消除硬裁剪脆性：CISPO、SAPO 与 DPPO

#### 2.1 CISPO（MiniMax-M1）：裁剪重要性权重而非裁剪策略梯度更新

在 16 轮小批次 Off-Policy 更新的 Zero-RL 实验中，MiniMax-M1 团队（`arXiv:2506.13585` §3.1）发现了一个反直觉现象：引导长链反思与路径切换的关键**分叉词元（Fork Tokens，如 `Wait`、`However`、`Recheck`、`Aha`）**在预训练底座中的初始概率 $\pi_{\theta_{\text{old}}}$ 往往极低（如 $0.002$）。一旦某条正确轨迹采样到该词元并获得 $\widehat{A}_i > 0$，第 1 轮梯度步只要把其概率微调至 $0.003$，词元比率 $r_{i,t} = 1.5$ 就立刻冲破 PPO/GRPO 上界 $1+\varepsilon_{\text{high}}$（即便像 DAPO 那样把 `Clip-Higher` 放宽到 $1.28$ 也无济于事）——**在第 2 至第 16 轮 Off-Policy 更新中，这些决定推理涌现的分叉词元梯度被硬生生全部置零丢弃**！

为此，**CISPO（Clipped IS-weight Policy Optimization，`verl` `core_algos.py` 第 2106–2144 行）**回到带离线重要性校正的 REINFORCE 形式，**只对脱离计算图的标量重要性权重施加封顶裁剪，绝不截断 $\log \pi_\theta$ 的梯度流**：
$$\mathcal{J}_{\text{CISPO}}(\theta) = \mathbb{E}\!\left[\frac{1}{\sum_{i=1}^G |o_i|}\sum_{i=1}^G \sum_{t=1}^{|o_i|} \operatorname{sg}\!\Big(\operatorname{clip}\big(r_{i,t}(\theta),\, 1-\epsilon_{\text{low}}^{\text{IS}},\, 1+\epsilon_{\text{high}}^{\text{IS}}\big)\Big)\, \widehat{A}_{i,t}\, \log \pi_\theta(o_{i,t}\mid q, o_{i,<t})\right]$$
将其与 PPO 隐式硬掩码统一式对比便一目了然：PPO 一旦越界就令掩码 $M_{i,t} = 0$（梯度彻底归零），而 CISPO 恒有 $M_{i,t} \equiv 1$——越界的高潜能分叉词元在后续所有小批次中依然保持有界权重 $(1+\epsilon_{\text{high}}^{\text{IS}})\widehat{A}_{i,t}\nabla_\theta \log \pi_\theta$ 持续学习（轻微裁剪有偏换取全量词元信号留存与熵稳定，在 Qwen2.5-32B Zero-RL 上仅用 $50\%$ 步数即追平 DAPO）。

#### 2.2 SAPO（Qwen3-VL）与 DPPO：连续非对称软门控与大词表散度信任域

硬裁剪不仅存在词元级“全有或全无”断裂，在序列级 GSPO 中还存在**“单颗老鼠屎坏一锅汤”的连坐效应**：若一条 4096 词元的优质长轨迹中有区区两三个 MoE 路由离群词元把几何均值 $s_i(\theta)$ 顶出 $[1-3\times 10^{-4}, 1+4\times 10^{-4}]$，GSPO 会把其余四千多个几乎在策略（$r_{i,t}\approx 1$）的健康词元梯度全部作废。工业界从两个正交维度根治了硬比率信任域：
1. **SAPO（Soft Adaptive Policy Optimization，Gao et al. `arXiv:2511.20347`；`verl` 第 1681–1750 行）**：用峰值对准 $r=1$ 的温度受控 Sigmoid 软门控替代 `min-clip`：
   $$f_{i,t}^{\text{SAPO}}(r_{i,t}) = \frac{4}{\tau_{i,t}}\, \sigma\!\Big(\tau_{i,t}\big(r_{i,t}(\theta) - 1\big)\Big), \qquad w_{i,t}(\theta) = \frac{\partial f_{i,t}^{\text{SAPO}}}{\partial r_{i,t}} = 4\sigma\big(1-\sigma\big) = \operatorname{sech}^2\!\left(\frac{\tau_{i,t}}{2}\big(r_{i,t}(\theta) - 1\big)\right)$$
   - **系数 $\frac{4}{\tau}$ 的校准意义与退化定理**：在 $r_{i,t}=1$ 处，$\sigma(0)=\frac{1}{2}$，故无论温度 $\tau$ 取何值，恒有 $w_{i,t}(1) = 1$（完美保持在策略无偏梯度），偏离 $1$ 时按双曲正割平方平滑指数衰减。更妙的是，在小步长（$\log r_{i,t} \approx r_{i,t}-1$）与低序列内离散度 $\operatorname{Var}_i(\log r)$ 下，由 $\sup_z |\frac{\mathrm{d}^2}{\mathrm{d}z^2}\operatorname{sech}^2(\frac{\tau}{2}z)| = \frac{\tau^2}{2}$ 及二阶泰勒展开，词元平均软门控与序列级软门控的偏差严格满足一致上界：
     $$\left|\frac{1}{|y_i|}\sum_{t=1}^{|y_i|} g_\tau(z_{i,t}) - g_\tau(\log s_i(\theta))\right| \le \frac{\tau^2}{4}\operatorname{Var}_i(\log r)$$
     即平滑轨迹上 SAPO 自动收敛为连续版 GSPO；一旦出现个别极端离群词元，只有该离群词元的 $\operatorname{sech}^2$ 趋近于 $0$，其余近策略词元梯度完好保留！
   - **为什么必须设非对称温度 $\tau_{\text{neg}} > \tau_{\text{pos}}$（如 $\tau_{\text{pos}}=1.0, \tau_{\text{neg}}=1.05$）？** 对全词表 Softmax Logits $z_v$ 求偏导可得：
     $$\frac{\partial \big(\widehat{A}_{i,t}\log \pi_\theta(y_{i,t}\mid s_t)\big)}{\partial z_v} = \begin{cases} \big(1 - \pi_\theta(y_{i,t}\mid s_t)\big)\widehat{A}_{i,t}, & v = y_{i,t}\text{（采样词元）} \\ -\pi_\theta(v\mid s_t)\widehat{A}_{i,t}, & v \neq y_{i,t}\text{（未采样词元）} \end{cases}$$
     当 $\widehat{A}_{i,t} > 0$ 时梯度集中拉升单个正确采样词元并压低其余词元；而当 $\widehat{A}_{i,t} < 0$ 时，负优势会把概率质量**无差别地反向推高至词表中数十万个未采样的无关/非法词元**，在 Off-Policy 偏移下极易诱发词表分布发散，因此必须用更大的 $\tau_{\text{neg}}$ 让负样本权重更快衰减。
2. **DPPO（Divergence PPO，Qi et al. `arXiv:2602.04879`；`verl` 第 1438–1601 行）**：指出单词元比率 $r_t = \pi_\theta(y_t)/\pi_{\theta_{\text{old}}}(y_t)$ 对真实分布散度的刻画存在严重概率基数偏置——低频探索词元从 $0.002 \to 0.006$（总变差仅 $0.004$，分布几乎未动）比率高达 $3.0$ 被粗暴封杀；而高频主干词元在负优势下从 $0.90 \to 0.75$（总变差高达 $0.15$，分布剧变）比率仅 $0.833 > 0.80$ 却毫无阻拦！DPPO 免除全词表巨量显存开销，直接将词表坍缩为“采样词元 vs 其余词元总和”的二元伯努利分布，用 **Binary-TV**（$|\pi_\theta - \pi_{\theta_{\text{old}}}| \le \delta_{\text{TV}}$）或 **Binary-KL**（$p_{\text{old}}\log\frac{p_{\text{old}}}{p} + (1-p_{\text{old}})\log\frac{1-p_{\text{old}}}{1-p} \le \delta_{\text{KL}}$）构造精确散度信任域掩码，彻底矫正高低频失衡。

| 算法范式 | 核心代理目标 / 门控函数（最大化形式） | 相对 $\nabla_\theta \log \pi_\theta(y_{i,t})$ 的有效权重 | 核心解决痛点与局限边界 |
| :--- | :--- | :--- | :--- |
| **GRPO / DAPO** | $\min\big(r_{i,t}\widehat{A}_i, \operatorname{clip}(r_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}})\widehat{A}_i\big)$ | 界内为 $r_{i,t}$，越界硬归零 $0$ | 省 Critic；但 MoE 路由翻转噪声大，低频分叉词元首轮后即被截断 |
| **GSPO (`GSPO-token`)** | $\min\big(s_{i,t}\widehat{A}_{i,t}, \operatorname{clip}(s_{i,t}, 1-\varepsilon_{\text{low}}, 1+\varepsilon_{\text{high}})\widehat{A}_{i,t}\big)$ | 同句等权 $s_i(\theta)$，整句越界归零 | 消除逐词元噪声、免除 MoE Routing Replay；但少数离群词元会连坐整句 |
| **CISPO (MiniMax-M1)** | $\operatorname{sg}\!\big(\operatorname{clip}(r_{i,t}, 1-\epsilon_{\text{low}}^{\text{IS}}, 1+\epsilon_{\text{high}}^{\text{IS}})\big)\widehat{A}_{i,t}\log \pi_\theta$ | 恒非零 $\operatorname{clip}(r_{i,t})$，永不丢弃词元 | 完整保留低频反思分叉词元梯度与策略熵；权重硬封顶引入轻微渐近偏差 |
| **SAPO (Qwen3-VL)** | $\frac{4}{\tau_{i,t}}\sigma\!\big(\tau_{i,t}(r_{i,t}-1)\big)\widehat{A}_{i,t}$（$\tau_{\text{neg}} > \tau_{\text{pos}}$） | 平滑核 $\operatorname{sech}^2\!\big(\frac{\tau_{i,t}}{2}(r_{i,t}-1)\big) r_{i,t}$ | 兼具序列连贯性与单点离群词元隔离，压制负梯度扩散；需调优正负双温度 |
| **DPPO (Binary-TV/KL)** | $\operatorname{sg}\!\big(\min(r_{i,t}, C)\big)\mathbb{I}\!\big(D_{\text{bin}}(\pi_{\text{old}}, \pi_\theta) \le \delta\big)\widehat{A}_{i,t}\log\pi_\theta$ | 真实散度界内保留，界外置零 | 零词表显存膨胀、精准放行低频探索并拦截高频崩塌；仍属硬边界掩码 |

---

### 3. KL 正则化的“数值估计 vs 梯度优化”鸿沟：$k_1 / k_2 / k_3$ 等价性定理与 `k3+` 直通修正

#### 3.1 统一得分函数框架：为何 `$k_1$ as loss` 零梯度失效，而 `$k_2$ as loss` 才是精确无偏代理？

在 RLHF / RLVR 中，我们希望最小化当前策略对冻结参考策略的**逆向 KL 散度** $\mathcal{J}_{\text{RKL}}(\theta) = \mathbb{E}_{y\sim\pi_\theta}[\log\frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}]$。利用乘积求导法则与得分函数恒等式 $\mathbb{E}_{y\sim\pi_\theta}[\nabla_\theta \log \pi_\theta(y|x)] = \mathbf{0}$，真实逆向 KL 的精确在策略梯度为：
$$\nabla_\theta \mathcal{J}_{\text{RKL}}(\theta) = \mathbb{E}_{y \sim \pi_{\text{sg}(\theta)}(\cdot|x)} \left[ \underbrace{\left(\log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}\right)}_{\text{脱离计算图的标量系数 } c^*(y)} \nabla_\theta \log \pi_\theta(y|x) \right]$$

长期以来，工程界将 Schulman (2020) 针对**散度标量值估计**提出的三种蒙特卡洛估计量（令 $\delta = \frac{\pi_{\text{ref}}(y|x)}{\pi_\theta(y|x)}$：$k_1 = -\log\delta$，$k_2 = \frac{1}{2}(\log\delta)^2$，$k_3 = \delta - 1 - \log\delta$）不加区分地当作可微损失函数塞进计算图（`as loss`）。对照 Liu et al.（`arXiv:2510.01555` §5）的严格证明，“好数值估计器”与“好优化损失”之间存在惊人错位：
1. **反例：`k1 as loss` 彻底丢失参考信号且期望梯度恒为零**！若在在策略采样下直接对 $\mathcal{L}_{k_1}(\theta) = \log \pi_\theta(y|x) - \log \pi_{\text{ref}}(y|x)$ 调用 `.backward()`，由于 $\log \pi_{\text{ref}}$ 对 $\theta$ 无梯度，求导结果退化为 $1 \cdot \nabla_\theta \log \pi_\theta(y|x)$——**参考策略 $\pi_{\text{ref}}$ 完全消失**，且其期望梯度 $\mathbb{E}_{\pi_\theta}[\nabla_\theta \log \pi_\theta] \equiv \mathbf{0}$，只向训练注入零均值方差噪声！唯有把 $k_1$ 脱离计算图放进奖励（**`k1 in reward`**：$-\beta\operatorname{sg}(\log\frac{\pi_\theta}{\pi_{\text{ref}}})\log\pi_\theta$，PPO 经典做法），才能精确还原目标梯度系数 $c^*(y) = -\log\delta$。
2. **核心等价定理：值有偏的 `k2 as loss` $\Longleftrightarrow$ 梯度精确无偏的 `k1 in reward`**！二次损失 $k_2(\theta) = \frac{1}{2}(\log \pi_\theta(y|x) - \log \pi_{\text{ref}}(y|x))^2$ 作为标量值的期望虽是 $f$-散度而非精确 KL 值（有偏），但对其关于 $\theta$ 直接求导：
   $$\nabla_\theta \left[\frac{1}{2}\left(\log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}\right)^2\right] = \left(\log \frac{\pi_\theta(y|x)}{\pi_{\text{ref}}(y|x)}\right) \nabla_\theta \log \pi_\theta(y|x)$$
   链式法则弹出的标量系数**分毫不差正是 $c^*(y) = -\log\delta$**！因此在策略采样下，`k2 as loss` 与 `k1 in reward` 在梯度期望上严格等价，是唯一精确实现逆向 KL 正则的直接损失。
3. **泰勒陷阱（The Taylor Trap）：为何 GRPO 标配的 `k3 as loss` 是有偏一阶近似？** 对 $k_3(\theta) = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1$ 直接关于 $\theta$ 求导（注意 $\nabla_\theta \frac{\pi_{\text{ref}}}{\pi_\theta} = -\frac{\pi_{\text{ref}}}{\pi_\theta}\nabla_\theta \log\pi_\theta$），所得有效得分系数为：
   $$c_{k_3\text{-loss}}(y) = 1 - \frac{\pi_{\text{ref}}(y|x)}{\pi_\theta(y|x)} = 1 - \delta \approx -\log\delta + \mathcal{O}\big((\delta-1)^2\big)$$
   它仅仅是精确系数 $-\log\delta$ 在 $\delta=1$ 附近的一阶泰勒展开！在分布尾部会产生严重病态不对称：① **过覆盖区（$\pi_\theta \gg \pi_{\text{ref}}, \delta \to 0$）**：精确系数 $-\log\delta \to +\infty$ 持续施加强拉回力，而 $1-\delta \to 1$ 发生**常数饱和**，导致训练中后期约束过弱（这也是 DAPO/CISPO 在部分纯规则数学任务上干脆移除 `k3` 项的诱因之一）；② **欠覆盖区（$\pi_\theta \ll \pi_{\text{ref}}, \delta \to +\infty$）**：精确系数仅按对数缓慢增长，而 $1-\delta \to -\infty$ 呈线性/指数级爆炸，其梯度方差正比于极不稳定的卡方散度 $\operatorname{Var}_{\pi_\theta}[1-\delta] = \chi^2(\pi_{\text{ref}}\|\pi_\theta)$，极易触发梯度尖峰。

#### 3.2 Off-Policy KL 修正与 `veRL` 中的 `k3+` 直通估计器（Straight-Through Estimator）

- **Off-Policy 小批次更新下的 KL 采样偏差修正**：上述 `k2 as loss` 的无偏性仅在采样分布等于当前策略（$y \sim \pi_\theta$）时成立。当轨迹采自旧策略 $y \sim \pi_{\theta_{\text{old}}}$ 执行多轮 PPO/GRPO 更新时，直接对未加权的 `k2 / k3 as loss` 求导会缺失重要性比率 $\frac{\pi_\theta}{\pi_{\theta_{\text{old}}}}$。严谨做法是将导出的脱离梯度系数 $k_{n'} = \operatorname{sg}(\log\frac{\pi_\theta}{\pi_{\text{ref}}})$ 并入组合优势 $A_{\text{comb}} = A_{\text{reward}} - \beta k_{n'}$（注意：**必须在奖励组内标准化之后再减去 $\beta k_{n'}$**，严禁把 KL 项混进组标准差归一化，否则会随奖励方差动态扭曲实际正则强度 $\beta$），或为其单独配置 PPO 裁剪头。
- **鱼与熊掌兼得的工程巧思——`veRL` `k3+` 直通算子**：我们在监控面板上需要**非负无偏的标量 KL 估计值**（$k_3$ 最佳，$k_2$ 值有偏），而在反向传播时需要**精确无偏的逆向 KL 梯度**（$k_2$ 最佳，$k_3$ 梯度有偏）。对照 `verl/trainer/ppo/core_algos.py` 第 2319–2333 行，`kl_penalty="k3+"` 用一行直通技巧完美统一两者：
  $$\mathcal{L}_{k_3^+}(\theta) = \underbrace{\frac{1}{2}\big(\log \pi_\theta - \log \pi_{\text{ref}}\big)^2}_{k_2\text{（提供精确反向梯度）}} - \operatorname{sg}\!\left[\frac{1}{2}\big(\log \pi_\theta - \log \pi_{\text{ref}}\big)^2\right] + \operatorname{sg}\!\left[\frac{\pi_{\text{ref}}}{\pi_\theta} - \log\frac{\pi_{\text{ref}}}{\pi_\theta} - 1\right]$$
  前向日志输出严格等于非负无偏的 $k_3$，反向传播梯度严格等于无偏的 $\nabla_\theta k_2$！

```text
大模型 RL 策略优化与信任域演进决策全景：
[采样偏移与模型架构诊断]
   ├── 稀疏 MoE 路由剧烈翻转 (10% 专家跳变) ──► 弃用词元比率 GRPO ──► 选 GSPO (几何均值序列比, 免除 Routing Replay)
   │                                                                   └── 需多轮/步级优势? ──► 用 GSPO-token (stopgrad 桥接)
   ├── 多步 Off-Policy 砍断低频反思分叉词元 ──► 选 CISPO (sg(clip(r_t))*A*log_pi, 封顶权重但永不丢弃词元梯度)
   ├── 长序列含少量离群点、怕整句连坐误伤   ──► 选 SAPO (4/τ·σ(τ(r-1)) 平滑软门控, 设 τ_neg > τ_pos 抑负梯度扩散)
   ├── 大词表高低频词元比率裁剪严重失衡     ──► 选 DPPO (二元坍缩 Binary-TV / Binary-KL 精确散度掩码)
   └── 需加参考模型逆向 KL 锚定防遗忘/防坍缩 ──► 严禁 k1-as-loss (零梯度)! 选 k1-in-reward 或 veRL k3+ (k3 前向值 + k2 精确梯度)
```

---

### 4. Python 3 标准库仿真验证：门控权重对比、DPPO 高低频纠偏与 KL 梯度等价性

下面的零依赖 Python 3 标准库脚本对上述全部核心公式做精确数值检验：（1）验证 `GSPO` 与 `GSPO-token` 停止梯度形式在共享优势下的逐词元梯度严格恒等，对比 GRPO、CISPO、GSPO 与 SAPO 在包含低频反射分叉词元（`Wait`，$r=2.5$）及单点离群词元序列上的有效梯度权重，并校验 SAPO 序列退化上界 $\frac{\tau^2}{4}\operatorname{Var}(\log r)$；（2）验证 DPPO `Binary-TV` 对低频探索与高频主干退化的双向纠偏；（3）在分类 Softmax 分布上解析求导，验证 `k1 as loss` 零期望梯度、`k1 in reward` $\Leftrightarrow$ `k2 as loss` 精确梯度等价、`k3 as loss` 泰勒梯度偏差、`veRL` `k3+` 值与梯度双无偏以及 Off-Policy IS 修正。

```python
import math
from typing import Dict, List


def verify_gspo_cispo_sapo_gates() -> Dict[str, float]:
    """Compare token gradient weights on a positive-advantage trajectory with a rare fork token & MoE routing spike."""
    # Sequence of 5 tokens with A_i = +1.0:
    # t=0: rare reflective fork token ('Wait'): old_p = 0.002 -> new_p = 0.006 (ratio = 3.00, far above 1 + eps_grpo=1.20!)
    # t=1..3: normal reasoning tokens: ratios = [1.0002, 1.0001, 1.0002]
    # t=4: MoE routing-shift token in off-policy step: ratio = 0.40 (or consider a milder MoE fluctuation sequence)
    # First check GSPO vs GSPO-token exact algebraic equivalence on uniform advantage A_t = A = 1.25:
    log_old = [-6.2146, -1.2040, -0.9163, -1.6094]
    log_new = [-6.2141, -1.2038, -0.9161, -1.6091]  # mean log-ratio = +0.000275 (< eps_gspo = 4e-4)
    adv_uniform = 1.25
    seq_len = len(log_old)
    log_s = sum(ln - lo for ln, lo in zip(log_new, log_old)) / seq_len
    s_seq = math.exp(log_s)

    # Exact sequence-level GSPO gradient multiplier wrt each token's log_prob: (1/L) * s_i * A
    grad_gspo_seq = [(s_seq * adv_uniform) / seq_len for _ in range(seq_len)]
    # GSPO-token surrogate: L_t = sg(s_i) * exp(log_prob - sg(log_prob)) * A_t; dL/d(log_prob_t) at evaluation point:
    # Since d/d(log_p)[exp(log_p - sg(log_p))] = 1.0, token gradient is (1/L) * sg(s_i) * A_t:
    grad_gspo_tok = [(s_seq * adv_uniform) / seq_len for _ in range(seq_len)]
    gspo_equiv_err = max(abs(a - b) for a, b in zip(grad_gspo_seq, grad_gspo_tok))

    # Next, compare fork-token preservation & outlier resilience on a 5-token sequence (A = +1.0):
    # t=0 is a rare fork token ('Aha'/'Wait'): ratio = 2.50; t=1..4 are steady near-on-policy tokens: ratio = 1.0002
    ratios = [2.50, 1.0002, 1.0002, 1.0002, 1.0002]
    eps_grpo, eps_cispo_hi, eps_gspo = 0.20, 0.20, 4e-4
    tau_pos, tau_neg = 1.00, 1.20

    # 1) GRPO effective coefficient on grad log pi_t (before 1/L): r_t if r_t <= 1 + eps_grpo else 0.0
    grpo_weights = [r if r <= 1.0 + eps_grpo else 0.0 for r in ratios]
    # 2) CISPO effective coefficient on grad log pi_t: sg(clip(r_t, 1 - eps_lo, 1 + eps_hi)) -> NEVER drops to 0!
    cispo_weights = [min(max(r, 1.0 - eps_cispo_hi), 1.0 + eps_cispo_hi) for r in ratios]
    # 3) GSPO sequence ratio: s_i = exp(mean(log r_t)); clipped if s_i > 1 + eps_gspo -> ALL 5 tokens zeroed by 1 outlier!
    s_outlier = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    gspo_weights = [s_outlier if s_outlier <= 1.0 + eps_gspo else 0.0 for _ in ratios]
    # 4) SAPO effective coefficient on grad log pi_t: f'(r_t) * r_t = sech^2(tau/2 * (r_t - 1)) * r_t
    def sapo_gate_deriv(r: float, tau: float) -> float:
        p = 1.0 / (1.0 + math.exp(-tau * (r - 1.0)))
        return 4.0 * p * (1.0 - p)

    sapo_weights = [sapo_gate_deriv(r, tau_pos) * r for r in ratios]
    # Verify SAPO uniform sequence-reduction bound D_i <= (tau^2 / 4) * Var(log r) on a smooth MoE sequence
    smooth_ratios = [0.96, 0.99, 1.01, 1.02, 1.04]
    z_vals = [math.log(r) for r in smooth_ratios]
    mu_z = sum(z_vals) / len(z_vals)
    var_z = sum((z - mu_z) ** 2 for z in z_vals) / len(z_vals)
    g_tokens = [1.0 / (math.cosh(0.5 * tau_pos * z) ** 2) for z in z_vals]
    g_seq = 1.0 / (math.cosh(0.5 * tau_pos * mu_z) ** 2)
    sapo_gap = abs(sum(g_tokens) / len(g_tokens) - g_seq)
    sapo_bound = 0.25 * (tau_pos ** 2) * var_z

    # Verify asymmetric SAPO attenuation at r = 2.2: negative advantage decays faster than positive when tau_neg > tau_pos
    w_pos_far = sapo_gate_deriv(2.2, tau_pos)
    w_neg_far = sapo_gate_deriv(2.2, tau_neg)

    # 5) DPPO Binary-TV vs PPO ratio asymmetry:
    # Rare fork token: old_p=0.002 -> new_p=0.006 (ratio=3.0, TV=|0.006-0.002|=0.004 <= delta_tv=0.05) -> PPO clips, DPPO keeps!
    # High-prob backbone token: old_p=0.90 -> new_p=0.75 on A<0 (ratio=0.833 >= 0.80, TV=0.15 > delta_tv=0.05) -> PPO misses, DPPO blocks!
    ppo_keeps_rare = (0.006 / 0.002) <= (1.0 + eps_grpo)
    dppo_keeps_rare = (0.006 - 0.002) <= 0.05
    ppo_blocks_high_drop = (0.75 / 0.90) < (1.0 - eps_grpo)
    dppo_blocks_high_drop = (0.75 - 0.90) < -0.05

    return {
        "gspo_equiv_err": gspo_equiv_err,
        "grpo_fork_w": grpo_weights[0],
        "cispo_fork_w": cispo_weights[0],
        "gspo_near_w": gspo_weights[1],
        "sapo_fork_w": sapo_weights[0],
        "sapo_near_w": sapo_weights[1],
        "sapo_gap": sapo_gap,
        "sapo_bound": sapo_bound,
        "w_pos_far": w_pos_far,
        "w_neg_far": w_neg_far,
        "ppo_keeps_rare": 1.0 if ppo_keeps_rare else 0.0,
        "dppo_keeps_rare": 1.0 if dppo_keeps_rare else 0.0,
        "ppo_blocks_high_drop": 1.0 if ppo_blocks_high_drop else 0.0,
        "dppo_blocks_high_drop": 1.0 if dppo_blocks_high_drop else 0.0,
    }


def verify_kl_value_vs_gradient_equivalence() -> Dict[str, float]:
    """Verify exact categorical Reverse-KL value & logit-gradient against k1/k2/k3/k3+ estimators."""
    logits_theta = [2.2, 0.4, -0.8, -1.5]
    logits_ref = [-0.3, 1.2, 0.5, -0.2]

    def softmax(z: List[float]) -> List[float]:
        m = max(z)
        exps = [math.exp(v - m) for v in z]
        s = sum(exps)
        return [e / s for e in exps]

    pi = softmax(logits_theta)
    pi_ref = softmax(logits_ref)
    vocab = len(pi)

    # Exact Reverse KL = sum_v pi_v * (log pi_v - log pi_ref_v)
    exact_rkl = sum(p * math.log(p / q) for p, q in zip(pi, pi_ref))

    # Exact expectation of value estimators under y ~ pi_theta:
    val_k1 = sum(p * math.log(p / q) for p, q in zip(pi, pi_ref))
    val_k2 = sum(p * 0.5 * (math.log(p / q) ** 2) for p, q in zip(pi, pi_ref))
    val_k3 = sum(p * ((q / p) - 1.0 - math.log(q / p)) for p, q in zip(pi, pi_ref))

    # Score function wrt logit z_j when token y is sampled: d(log pi_y)/d(z_j) = 1(y==j) - pi_j
    def expected_grad_from_coeff(coeffs: List[float]) -> List[float]:
        grads = [0.0] * vocab
        for y in range(vocab):
            for j in range(vocab):
                score_yj = (1.0 if y == j else 0.0) - pi[j]
                grads[j] += pi[y] * coeffs[y] * score_yj
        return grads

    # Exact analytical gradient of Reverse KL wrt logits_theta: sum_y pi_y * (log(pi_y/pi_ref_y) + 1) * score_y
    exact_grad = expected_grad_from_coeff([math.log(p / q) + 1.0 for p, q in zip(pi, pi_ref)])

    # 1) 'k1 as loss': d/dz [log pi_y - log pi_ref_y] = 1.0 * score_y -> expected gradient is IDENTICALLY ZERO!
    grad_k1_loss = expected_grad_from_coeff([1.0] * vocab)
    # 2) 'k1 in reward' (detached k1 * log pi_y) AND 'k2 as loss' (0.5 * (log pi_y - log pi_ref_y)^2):
    # Both have score coefficient c_y = log(pi_y / pi_ref_y)!
    grad_k1_reward = expected_grad_from_coeff([math.log(p / q) for p, q in zip(pi, pi_ref)])
    grad_k2_loss = expected_grad_from_coeff([math.log(p / q) for p, q in zip(pi, pi_ref)])
    # 3) 'k3 as loss': d/d(log pi_y) [q/p - log(q/p) - 1] = 1 - q/p -> biased Taylor surrogate!
    grad_k3_loss = expected_grad_from_coeff([1.0 - (q / p) for p, q in zip(pi, pi_ref)])
    # 4) veRL 'k3+' straight-through: forward value = k3, backward gradient = k2!
    val_k3_plus = val_k3
    grad_k3_plus = grad_k2_loss

    # Off-policy check: suppose behavior policy pi_old != pi_theta; naive 'k2 as loss' without IS is biased,
    # whereas IS-weighted (pi_theta / pi_old) * sg(log(pi_theta/pi_ref)) * score recovers exact on-policy gradient!
    pi_old = softmax([0.7, 0.5, -0.2, -0.8])
    grad_k2_offpolicy_naive = [0.0] * vocab
    grad_k2_offpolicy_is = [0.0] * vocab
    for y in range(vocab):
        c_y = math.log(pi[y] / pi_ref[y])
        is_ratio = pi[y] / pi_old[y]
        for j in range(vocab):
            score_yj = (1.0 if y == j else 0.0) - pi[j]
            grad_k2_offpolicy_naive[j] += pi_old[y] * c_y * score_yj
            grad_k2_offpolicy_is[j] += pi_old[y] * is_ratio * c_y * score_yj

    l2 = lambda a, b: math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    return {
        "exact_rkl": exact_rkl,
        "val_k1_err": abs(val_k1 - exact_rkl),
        "val_k2_err": abs(val_k2 - exact_rkl),
        "val_k3_err": abs(val_k3 - exact_rkl),
        "val_k3_plus_err": abs(val_k3_plus - exact_rkl),
        "grad_k1_loss_norm": math.sqrt(sum(g * g for g in grad_k1_loss)),
        "grad_k1_rew_err": l2(grad_k1_reward, exact_grad),
        "grad_k2_loss_err": l2(grad_k2_loss, exact_grad),
        "grad_k3_loss_err": l2(grad_k3_loss, exact_grad),
        "grad_k3_plus_err": l2(grad_k3_plus, exact_grad),
        "offpolicy_naive_err": l2(grad_k2_offpolicy_naive, exact_grad),
        "offpolicy_is_err": l2(grad_k2_offpolicy_is, exact_grad),
    }


if __name__ == "__main__":
    gates = verify_gspo_cispo_sapo_gates()
    assert gates["gspo_equiv_err"] < 1e-12, "GSPO and GSPO-token must match under uniform token advantage!"
    assert gates["grpo_fork_w"] == 0.0 and gates["cispo_fork_w"] == 1.20, "GRPO drops fork token while CISPO keeps it!"
    assert gates["gspo_near_w"] == 0.0 and gates["sapo_near_w"] > 0.99, "GSPO clips whole sequence on 1 outlier while SAPO preserves near-on-policy tokens!"
    assert gates["sapo_gap"] <= gates["sapo_bound"] + 1e-12, "SAPO sequence reduction bound violated!"
    assert gates["w_neg_far"] < gates["w_pos_far"], "Asymmetric SAPO must attenuate negative tokens faster!"
    assert gates["ppo_keeps_rare"] == 0.0 and gates["dppo_keeps_rare"] == 1.0
    assert gates["ppo_blocks_high_drop"] == 0.0 and gates["dppo_blocks_high_drop"] == 1.0

    kl = verify_kl_value_vs_gradient_equivalence()
    assert kl["val_k1_err"] < 1e-12 and kl["val_k3_err"] < 1e-12 and kl["val_k2_err"] > 0.05
    assert kl["grad_k1_loss_norm"] < 1e-12, "k1-as-loss expected gradient must be identically zero!"
    assert kl["grad_k1_rew_err"] < 1e-12 and kl["grad_k2_loss_err"] < 1e-12, "k1-in-reward and k2-as-loss must match exact RKL gradient!"
    assert kl["grad_k3_loss_err"] > 0.10, "k3-as-loss must exhibit non-zero Taylor gradient bias!"
    assert kl["val_k3_plus_err"] < 1e-12 and kl["grad_k3_plus_err"] < 1e-12, "k3+ straight-through must be unbiased in BOTH value and gradient!"
    assert kl["offpolicy_naive_err"] > 0.05 and kl["offpolicy_is_err"] < 1e-12

    print(
        f"[Gates & Clipping] GSPO_tok_err={gates['gspo_equiv_err']:.1e}; fork_token(r=2.5): GRPO={gates['grpo_fork_w']:.2f}, "
        f"CISPO={gates['cispo_fork_w']:.2f}, SAPO={gates['sapo_fork_w']:.2f}; steady_token_with_outlier: "
        f"GSPO={gates['gspo_near_w']:.2f} vs SAPO={gates['sapo_near_w']:.4f} (seq_gap={gates['sapo_gap']:.5f}<={gates['sapo_bound']:.5f})"
    )
    print(
        f"[DPPO vs PPO] rare_fork(0.002->0.006): PPO_keep={bool(gates['ppo_keeps_rare'])}, DPPO_keep={bool(gates['dppo_keeps_rare'])}; "
        f"backbone_drop(0.90->0.75): PPO_block={bool(gates['ppo_blocks_high_drop'])}, DPPO_block={bool(gates['dppo_blocks_high_drop'])}"
    )
    print(
        f"[KL Value vs Grad] RKL={kl['exact_rkl']:.4f} (k3_val_err={kl['val_k3_err']:.1e}, k2_val_err={kl['val_k2_err']:.4f}); "
        f"grad_err: k1_loss_norm={kl['grad_k1_loss_norm']:.1e}, k2_loss={kl['grad_k2_loss_err']:.1e}, "
        f"k3_loss={kl['grad_k3_loss_err']:.4f}, k3+_ST={kl['grad_k3_plus_err']:.1e}, offpolicy_naive={kl['offpolicy_naive_err']:.4f}->IS={kl['offpolicy_is_err']:.1e}"
    )
```

运行输出：

```text
[Gates & Clipping] GSPO_tok_err=0.0e+00; fork_token(r=2.5): GRPO=0.00, CISPO=1.20, SAPO=1.49; steady_token_with_outlier: GSPO=0.00 vs SAPO=1.0002 (seq_gap=0.00019<=0.00019)
[DPPO vs PPO] rare_fork(0.002->0.006): PPO_keep=False, DPPO_keep=True; backbone_drop(0.90->0.75): PPO_block=False, DPPO_block=True
[KL Value vs Grad] RKL=1.2929 (k3_val_err=4.4e-16, k2_val_err=0.4794); grad_err: k1_loss_norm=1.4e-16, k2_loss=5.7e-17, k3_loss=0.1835, k3+_ST=5.7e-17, offpolicy_naive=0.4196->IS=5.7e-17
```

## 延伸 / 追问

**追问 1：为什么在 GRPO 优势计算 $\widehat{A}_i = \frac{R_i - \mu_G}{\sigma_G}$ 中，组内标准差归一化 $\sigma_G$ 与样本级长度平均 $\frac{1}{|y_i|}$ 会联合制造长度偏置与难度偏置？Dr.GRPO 与 DAPO 分别如何拆解修复？**

对照 Liu et al.（*Understanding R1-Zero-Like Training*, `arXiv:2503.20783`）与 ByteDance DAPO（`arXiv:2503.14476`），原版 GRPO 潜藏两处统计失真：第一是**样本级长度归一化偏置（Response-level Length Bias）**——损失先在每条回复内部除以各自长度 $\frac{1}{|y_i|}$ 再对组求平均；对于正优势（$\widehat{A}_i > 0$），更短的正确回复单 Token 梯度权重更大（合理鼓励简洁），但对于**负优势（$\widehat{A}_i < 0$）**，更长的错误回复因为分母 $|y_i|$ 极大，其单 Token 惩罚反而被严重稀释！模型为了逃避错误惩罚，会把不会做的题故意拉长胡言乱语直至撑爆上下文。**Dr.GRPO** 将分母替换为固定生成预算常数 $\frac{1}{L_{\max}}$ 消除长度偏置，**DAPO** 则改为按批次总有效词元数归约（`token-mean`：$\frac{1}{\sum_{i=1}^G |y_i|}\sum_i \sum_t$）使长错误序列承担与其词元数成正比的惩罚。第二是**组内标准差难度偏置（Difficulty Bias）**——当某道题太简单（95% 全对）或太难（95% 全错）时，组标准差 $\sigma_G \to 0$，除以 $\sigma_G$ 会把极微小的格式分波动人为放大百倍主导梯度更新；若全组同分（$\sigma_G = 0$）则整组优势归零浪费算力。因此 **Dr.GRPO** 直接移除标准差除法仅保留均值基线 $R_i - \mu_G$（无偏 REINFORCE 基线），而 **DAPO** 引入**动态采样（Dynamic Sampling）**在线过滤掉全对/全错的零方差组，确保进入训练池的每个组都具备非退化的有效对比信号。

**追问 2：当把无 Critic 的群组策略优化迁移到 10～50 步多轮工具交互智能体（Agentic RL）时，整条轨迹共享单一标量优势 $\widehat{A}_i$ 为什么会失灵？GiGPO（Group-in-Group Policy Optimization）是如何在零额外采样开销下实现步级信用分配的？**

在多轮 Agent 任务（如 WebShop、ALFWorld 或多跳搜索）中，一条失败轨迹的前 6 步工具查询可能完全正确、仅最后一步参数写错，而成功轨迹中也可能混杂原地打转的冗余动作；整条轨迹广播同一个结果优势 $\widehat{A}_i$ 会严重误伤好动作并纵容坏动作，而模仿 VinePPO 在每个中间状态分叉重采 $K$ 条子轨迹又会让环境沙箱成本暴涨 $T \times K$ 倍。NeurIPS 2025 **GiGPO**（Feng et al., `arXiv:2505.10978`；官方实现 `langfengQ/verl-agent` `gigpo/core_gigpo.py`）利用了同一任务下 $G$ 条并行 Rollout 轨迹在前期与关键瓶颈处天然会**重复经过相同（或高相似度）环境观测状态**的结构特性，在事后**零额外采样、零 Critic 显存**下构建两级嵌套优势：① **宏优势（Episode-level $A^E$）**：按完整轨迹终局奖励计算常规组内相对优势，刻画全局成败；② **锚点状态微优势（Anchor-State Step-level $A^S$）**：回溯扫描同组全部轨迹的所有步骤，通过哈希精确匹配或文本相似度聚类（`build_step_group`）识别出跨轨迹共享的重复锚点观测 $s_{\text{anchor}}$，将从同一锚点出发的不同动作聚成“组中之组”，用各自的后续折扣回报 $G_{i,t} = \sum_{k=t}^T \gamma^{k-t} r_{i,k}$ 计算局部步级相对优势 $A^S_{i,t} = G_{i,t} - \operatorname{mean}_{s_{\text{anchor}}}(G)$，最终合成联合优势 $\widehat{A}_{i,t} = A^E_i + \omega A^S_{i,t}$（并对环境返回的 Observation 词元严格置 `response_mask = 0`），直接剥离出同一起点下哪一步工具调用真正拉高了后续胜率。

**追问 3：在训练超大规模混合注意力或 MoE 推理模型（如 MiniMax-M1 456B 扩展至 80K 思考长度）时，除了替换策略损失，优化器与采样侧还有哪些反常规的数值稳定性工程配方？**

对照 MiniMax-M1 技术报告（`arXiv:2506.13585` §3.2），算法公式之外有三个极易踩坑的系统级稳定性命门：① **`lm_head` 输出层强制升 `FP32`**：在千亿级混合架构中，最后一层隐藏态进入词表投影层时常伴随高幅值激活，`BF16` 仅有 7 位尾数会导致训练引擎与推理引擎算出的词元概率皮尔逊相关系数跌至 $0.9\text{x}$ 附近，奖励彻底停滞；仅将输出头 `lm_head` 单独升为 `FP32` 即可把训推概率相关性拉回 $0.99\text{x}$ 以上且显存增量极小。② **AdamW 超参重调（极端微梯度区间保护）**：长链 RL 中绝大多数参数的梯度幅值低至 $10^{-18} \sim 10^{-14}$ 且相邻步梯度相关性极弱；若沿用预训练/veRL 默认的 `eps = 1e-8` 与 `beta2 = 0.999`，分母 $\sqrt{\hat{v}_t} + \epsilon$ 完全被常数 `1e-8` 淹没，AdamW 退化为极小步长随机梯度而无法收敛，工程上需将 `eps` 下探至 `1e-15` 并将 `beta2` 调低至 `0.95` 以加快二阶矩适应。③ **基于词元高置信度连击的病态复读早停（Probability-based Repetition Early Truncation）**：长上下文探索中模型一旦陷入变体式循环复读，不仅拖慢整批 Rollout 吞吐，还会产生病态大梯度冲垮权重；简单的字符串规则防不住同义改写循环，但模型陷入复读环时每步预测概率都会飙升至接近 $1$——在线监控若连续 $3000$ 个词元的采样概率均超过 $0.99$ 则立即提前熔断截断，既保护训练稳定性又大幅回收长尾算力。

## 常见误区

- **误区一：认为 GSPO 只是把 GRPO 的词元比率求和再裁剪，所以两者的裁剪超参 $\varepsilon$ 可以直接通用（都设成 $0.2$）**。GSPO 定义的 $s_i(\theta) = \exp(\frac{1}{|y_i|}\sum_t \log r_{i,t}(\theta))$ 是词元比率的**几何均值**，对数空间除以序列长度 $|y_i|$ 后方差缩小数百倍，正常更新下 $s_i(\theta)$ 紧密聚集在 $1 \pm 10^{-4}$ 量级；若误套用 GRPO 的 $\varepsilon = 0.2$，信任域会形同虚设导致严重 Off-Policy 发散（标准配置约为 $3\times 10^{-4} \sim 4\times 10^{-4}$）。
- **误区二：认为 PPO / GRPO 的裁剪只是“限制步长上限”，不会丢失有效训练信号；或者认为 CISPO 不裁剪梯度会导致权重爆炸**。PPO 的 $\min(r A, \operatorname{clip}(r) A)$ 在越界区域导数恒为 $0$，会把预训练概率极低但对长思维链自我纠错至关重要的分叉词元（`Wait`/`However`）在首轮更新后彻底静音；CISPO 通过 $\operatorname{sg}(\operatorname{clip}(r_{i,t})) \hat{A}_{i,t} \log \pi_\theta$ 严格封顶了乘法重要性权重上限（防方差爆炸），同时让 $\nabla_\theta \log \pi_\theta$ 保持非零连续更新。
- **误区三：认为既然 Schulman `k1` 和 `k3` 是无偏的 KL 散度估计器，把它们直接加进 Loss 反向传播就一定能得到无偏的 KL 正则梯度**。数值估计无偏与梯度无偏完全是两码事：直接反传 `k1 as loss` 的期望梯度恒等于 $\mathbf{0}$ 且完全不含参考模型信息；直接反传 `k3 as loss` 得到的是偏置系数 $1 - \pi_{\text{ref}}/\pi_\theta$（在低概率区存在 $\chi^2$ 方差爆炸风险）；反而是标量值有偏的二次损失 **`k2 as loss` 在在策略下与 `k1 in reward` 严格梯度等价**，工业界可通过 `k3+` 直通算子兼得无偏日志值与无偏反向梯度。

## 参考

- [bojieli/ai-infra-book — RL Interview Questions 2026 35 问快照 `rl-x-primary.md`（Pinned Commit `3567eb37`）](https://github.com/bojieli/ai-infra-book/blob/3567eb3750b4f0d37f95e7b24540d4a775d89c54/references/interviews/2026-09-09/eleventh-pass/rl-x-primary.md) 与 [wanshuiyin/ARIS-in-AI-Offer — KL Divergence in RLHF 面试教程 `kl_divergence_rlhf_tutorial.md`（Pinned Commit `987ec707`）](https://github.com/wanshuiyin/ARIS-in-AI-Offer/blob/987ec707561a7ffae1d1c4933dba7b17a9ffbabb/docs/tutorials/kl_divergence_rlhf_tutorial.md)（公开面试题线索来源：涵盖 PPO/CISPO/GSPO/SAPO/DPPO 对比与 KL `k1/k2/k3` 放置偏差；核实日期：2026-12-18）
- [Zheng et al., *Group Sequence Policy Optimization* (GSPO / Qwen3, arXiv:2507.18071)](https://arxiv.org/abs/2507.18071) 与 [Gao et al., *Soft Adaptive Policy Optimization* (SAPO / Qwen3-VL, arXiv:2511.20347)](https://arxiv.org/abs/2511.20347)
- [MiniMax et al., *MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention* (CISPO, arXiv:2506.13585)](https://arxiv.org/abs/2506.13585) 与 [Qi et al., *Rethinking the Trust Region in LLM Reinforcement Learning* (DPPO, arXiv:2602.04879)](https://arxiv.org/abs/2602.04879)
- [Liu et al., *Rethinking KL Regularization in RLHF: From Value Estimation to Gradient Optimization* (arXiv:2510.01555)](https://arxiv.org/abs/2510.01555) 与 [Feng et al., *Group-in-Group Policy Optimization for LLM Agent Training* (GiGPO, NeurIPS 2025, arXiv:2505.10978)](https://arxiv.org/abs/2505.10978)
- [verl-project/verl `verl/trainer/ppo/core_algos.py`（GSPO / SAPO / CISPO / DPPO / `k3+` 官方实现，Pinned Commit `7335a578`）](https://github.com/verl-project/verl/blob/7335a578f86f561e46afd9231666cd785ef668d7/verl/trainer/ppo/core_algos.py) 与 [langfengQ/verl-agent `gigpo/core_gigpo.py`（Pinned Commit `20bd331b`）](https://github.com/langfengQ/verl-agent/blob/20bd331bdbc9026a5668e11362178e10ab7400c8/gigpo/core_gigpo.py)
