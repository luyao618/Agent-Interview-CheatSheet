---
id: engineering-0051
title: 大模型与智能体评测统计协议（pass@k vs pass^k 无偏估计、簇级置信区间与风格解耦 Bradley-Terry 榜单）是如何消除估计偏差、伪显著性与长度刷榜瓶颈的？
category: engineering
tags: [evaluation, pass-at-k, pass-hat-k, cluster-bootstrap, bradley-terry, style-control]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型评测与 Agent Benchmark 面试题库（wanshuiyin/ARIS-in-AI-Offer 评测与基准测试专题及 bojieli/ai-infra-book 2026 评测面经）扩展改编；Codex（arXiv:2107.03374）、τ-bench（arXiv:2406.12045）、Chatbot Arena（arXiv:2403.04132）、LC-AlpacaEval（arXiv:2404.04475）及官方源码核实（见参考）
status: published
updated: 2026-12-17
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-17
    updated: 2026-12-17
---

## 问题

在推理大模型代码/数学基准（HumanEval、AIME）、多轮工具交互智能体评测（τ-bench、SWE-bench）与众包成对偏好排行榜（Chatbot Arena、AlpacaEval 2.0）中，微小的统计口径误用往往会直接颠倒模型迭代与上线决策。围绕从 **能力边界与生产可靠性的无偏估计（$\text{pass@}k$ vs $\text{pass}^{\wedge}k$）$\to$ 嵌套采样结构下的统计推断与多重检验 $\to$ 成对排行榜可识别性与风格控制（Contextual Bradley-Terry）** 的端到端计量链路，请回答以下三个递进问题：

1. **为什么代码/推理潜能评测用 $\text{pass@}k$，而生产级 Agent 可靠性评测必须引入 $\text{pass}^{\wedge}k$（`Pass^k`），两者的无偏估计量与有偏陷阱分别是什么？** 请辨析“每题恰好采样 $k$ 次看是否至少过一次”与直接代入经验通过率 $\hat{p}=c/n$ 的 Plug-in 估计量谁无偏、谁有偏，利用凹/凸函数 Jensen 不等式推导两者在 $k \ge 2$ 时的精确偏差方向，给出从 $n \ge k$ 次采样（通过 $c$ 次）构造的最小方差无偏组合数估计量，并说明为何严禁跨题目先汇总 $\sum c_i / \sum n_i$ 再套公式。
2. **在多轮 Agent 与多裁判评测中，独立统计分析单位（Unit of Analysis）是什么，为什么朴素重采样会制造严重的“伪统计显著性”？** 请结合任务间方差与任务内解码/环境方差（组内相关系数 ICC）推导把 $M$ 道任务的 $M \times R$ 条轨迹展平做独立 Bootstrap 时标准误的人为缩水倍率，说明配对簇重采样（Paired Cluster Bootstrap）、小样本全对/全错边界下的 **Wilson Score 区间**、多切片比较的 **Holm / Benjamini-Hochberg** 校正，以及环境基础设施故障（Infra Failure）的三口径拆分规范。
3. **成对比较排行榜（Bradley-Terry MLE vs 在线 Elo）在什么图论条件下存在有限唯一解，又是如何从统计模型上剥离“长度/排版刷榜”与非传递偏好的？** 请区分在线 Elo 与批量 Bradley-Terry 极大似然估计（MLE）的顺序敏感性，给出多人对局无正则 BT MLE 存在有限解的**有向胜图强连通（Strong Connectivity，Ford 1957）**充要判据（举反例说明为何“某两模型间 10:0 只赢不输”在三人及以上对局中不一定触发完全分离），并推导 **Chatbot Arena Style-Control（Contextual BT）** 与 **Length-Controlled AlpacaEval** 如何通过联合拟合混淆协变量并在反事实零偏置点预测胜率来消除冗长刷榜。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-17

**现代大模型与 Agent 评测统计协议的基石，是严格对齐“被估目标量（Estimand）$\to$ 无偏估计器 $\to$ 独立聚类单位 $\to$ 反事实去混淆模型”四层因果契约：（1）在单任务多次采样层，$\text{pass@}k = 1-(1-p)^k$ 度量测试时搜索或候选重排的“上限潜能”，而 τ-bench 提出的 $\text{pass}^{\wedge}k = p^k$ 度量生产客服/交易 Agent 连续 $k$ 次零失误履约的“下限可靠性”；对两者而言，“恰好跑 $k$ 次直接判据”虽无偏但单题仅含 1 个伯努利观测故方差极大，而将 $\hat{p}=c/n$ 直接代入总体公式的 Plug-in 估计因 $1-(1-p)^k$ 严格凹、$p^k$ 严格凸，由 Jensen 不等式分别产生向下低估（$k=2$ 时偏差 $-p(1-p)/n$）与向上虚高（$+p(1-p)/n$），工程标准是在 $n \ge k$ 次采样上使用 Rao-Blackwell 条件平均导出的超几何组合无偏估计量 $1-\binom{n-c}{k}/\binom{n}{k}$ 与 $\binom{c}{k}/\binom{n}{k}$，且必须先逐题估计再跨题宏平均；（2）在不确定性推断层，同一 Prompt/Task 下的 $R$ 条轨迹或多裁判投票共享题目随机效应（$\text{ICC} = \rho > 0$），展平重采样会把真实方差低估约 $1 + (R-1)\rho$ 倍，必须在独立 Task 簇级执行 Paired Cluster Bootstrap，并在 $c \in \{0, n\}$ 退化边界改用 Wilson Score 区间，同时将超时/沙箱崩溃拆分为无条件成功率、条件于 Infra 正常的模型成功率与 Infra 故障率三联口径；（3）在成对偏好榜单层，批量 Bradley-Terry MLE 消除了在线 Elo 的赛程顺序依赖，其有限解充要条件是有向胜图强连通；面对冗长与 Markdown 排版刷榜，Chatbot Arena 与 LC-AlpacaEval 在对数几率空间显式引入长度/风格差分协变量 $\sigma(\alpha(\theta_i-\theta_j) + \boldsymbol{\gamma}^\top \mathbf{x}_{ij})$，并在反事实对称点 $\mathbf{x}_{ij}=\mathbf{0}$ 处读取纯净能力排名。**

在展开推导前，建议结合题库已有相关题目对照阅读：关于 LLM-as-a-Judge 偏差探针与小样本锚点校准，请参阅 [engineering-0013](engineering-0013-llm-as-judge-bias-calibration.md)；关于抗训练泄漏动态基准构建与黑盒污染审计，请参阅 [engineering-0014](engineering-0014-agent-benchmark-leakage-resistant-evaluation.md)；关于 RAG 与 Agent 端到端业务评测维度全景，请参阅 [agent-0018](agent-0018-rag-agent-eval-dimensions.md)；关于测试时搜索扩展（Best-of-$N$ / PRM）的推理预算匹配，请参阅 [llm-0052](llm-0052-prm-test-time-scaling-dvts-pure-prime.md)；关于上线后离线-在线指标闭环设计，请参阅 [product-0006](product-0006-ai-product-iteration-loop.md)。

---

### 1. $\text{pass@}k$ 与 $\text{pass}^{\wedge}k$：潜能上限 vs 生产可靠性的无偏组合估计

#### 1.1 Estimand 语义分野：搜索潜能（Disjunctive）与履约稳定性（Conjunctive）

固定评测契约（模型权重、Prompt 模板、解码温度/Top-$p$、最大 Token 预算与沙箱环境版本全部锁定）后，设模型在单道题目 $i$ 上独立同分布运行一次的真实通过概率为 $p_i \in [0, 1]$。在代码生成/数学推理与企业级工具 Agent 两个场景中，$k$ 次尝试对应截然相反的业务目标：

| 指标名称 | 总体真值定义 $g(p_i)$ | 逻辑语义与业务场景 | 随 $k$ 变化单调性（$0<p_i<1$） | Plug-in 代入 $\hat{p}=c/n$ 的偏差（$k \ge 2$） | 最小方差无偏估计量（MVUE，$n \ge k$） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$\text{pass@}k$**（Codex `arXiv:2107.03374`） | $1 - (1 - p_i)^k$ | **至少成功 1 次**：配合单元测试、编译器或 Verifier 选优的上限潜能 | 随 $k$ **单调递增** $\to 1$ | $g''(p) < 0$（严格凹），**系统性向下低估** | $1 - \dfrac{\binom{n - c}{k}}{\binom{n}{k}}$（当 $n - c < k$ 时取 $1$） |
| **$\text{pass}^{\wedge}k$**（τ-bench `arXiv:2406.12045`） | $p_i^k$ | **连续 $k$ 次全部成功**：生产环境无 Verifier 兜底、每次面对真实用户的履约一致性 | 随 $k$ **单调递减** $\to 0$ | $g''(p) > 0$（严格凸），**系统性向上虚高** | $\dfrac{\binom{c}{k}}{\binom{n}{k}}$（当 $c < k$ 时取 $0$） |

例如某客服退改签 Agent 的单次任务成功率 $\text{pass@}1 = p = 0.70$：在离线刷榜视角下 $\text{pass@}5 = 1 - 0.3^5 = 99.76\%$ 看似接近完美；但在真实线上同一用户或同类工单重复触发 5 次时，零事故率 $\text{pass}^{\wedge}5 = 0.7^5 = 16.81\%$（超过八成概率至少闯一次祸）——这正是 τ-bench（`sierra-research/tau-bench` `tau_bench/run.py` 第 194–203 行）强制主报 `Pass^k` 的核心原因。

#### 1.2 三种估计器辨析、Jensen 偏差推导与跨题池化陷阱

面试最经典的追问是：**“每题只跑 $k$ 次看有没过”和“跑 $n$ 次算 $\hat{p}=c/n$ 代入 $1-(1-\hat{p})^k$”到底谁有偏？**
1. **直接跑 $k$ 次判据 $\mathbb{I}(C_k \ge 1)$**：由于 $C_k \sim \text{Binomial}(k, p)$，$\mathbb{E}[\mathbb{I}(C_k \ge 1)] = P(C_k \ge 1) = 1 - (1-p)^k$——它是**严格无偏**的！它的缺陷不是偏差，而是每道题只产出单个 $0/1$ 伯努利观测，单题方差高达 $p_k(1-p_k)$，导致小题库上排名剧烈抖动；且需先把预算参数 $k$（Estimand 的一部分）与估计用的蒙特卡洛采样次数 $n \ge k$（纯降方差手段，增大 $n$ 不改变真实 $\text{pass@}k$）严格区分。
2. **Plug-in 估计器 $1 - (1 - c/n)^k$ 与 $(c/n)^k$**：设 $C \sim \text{Binomial}(n, p)$，$\hat{p} = C/n$ 满足 $\mathbb{E}[\hat{p}] = p, \operatorname{Var}(\hat{p}) = \frac{p(1-p)}{n}$。当 $k \ge 2$ 时，$f(p) = 1 - (1-p)^k$ 二阶导数 $f''(p) = -k(k-1)(1-p)^{k-2} < 0$（严格凹），由严格 Jensen 不等式 $\mathbb{E}[f(\hat{p})] < f(\mathbb{E}[\hat{p}]) = \text{pass@}k$；特别地当 $k=2$ 时可精确算出：
   $$\mathbb{E}\big[1 - (1 - \hat{p})^2\big] = 2\mathbb{E}[\hat{p}] - \big(\mathbb{E}[\hat{p}]^2 + \operatorname{Var}(\hat{p})\big) = \big(1 - (1-p)^2\big) - \frac{p(1-p)}{n}$$
   同理，$\text{pass}^{\wedge}2$ 的 Plug-in 估计 $\mathbb{E}[\hat{p}^2] = p^2 + \frac{p(1-p)}{n}$ 精确**高估**了 $+\frac{p(1-p)}{n}$！
3. **Rao-Blackwell / U-统计量无偏组合估计与数值防溢出**：由于充分完备统计量为总通过数 $C=c$，在给定 $C=c$ 下对首个大小为 $k$ 子集的无偏指示变量求条件期望（或遍历全部 $\binom{n}{k}$ 个等权子集），落入全错子集的个数恰为 $\binom{n-c}{k}$，落入全对子集的个数恰为 $\binom{c}{k}$，从而立即导出上表中的 MVUE。对照 OpenAI 官方 `openai/human-eval`（`human_eval/evaluation.py` 第 16–30 行），大 $n$（如 $n=200, k=100$）时直接算阶乘易整数膨胀转浮点损失精度，工程上改写为连乘形式：
   $$1 - \frac{\binom{n-c}{k}}{\binom{n}{k}} = 1 - \prod_{j=n-c+1}^{n} \left(1 - \frac{k}{j}\right)$$
4. **严禁跨题目先汇总计数（Pooling Trap）**：多题基准的正确定义是 $\frac{1}{M}\sum_{i=1}^M \widehat{\text{pass@}k}(n_i, c_i)$。若先把两道难度悬殊的题（如题 1：$c_1=5, n_1=5 \Rightarrow 1.0$；题 2：$c_2=1, n_2=5 \Rightarrow 0.4$，真实均值 $0.70$）合并成 $N=10, C=6$ 再套组合数公式，会算出 $1 - \binom{4}{2}/\binom{10}{2} = \frac{13}{15} \approx 0.8667$——不仅把“跨题采样”混同于“同题重采”，还会制造超过 $+16\%$ 的严重虚高！

---

### 2. 嵌套采样下的统计推断：簇级重采样、边界区间与 Infra 故障归因

#### 2.1 独立分析单位（Unit of Analysis）与伪显著性膨胀公式

在 Agent 基准（如 SWE-bench、OSWorld、WebArena）或多裁判 LLM-as-a-Judge 评测中，数据天然呈**双层嵌套结构**：外层抽取 $M$ 道独立任务（Prompts / Tasks），内层对每道任务 $i$ 重复运行 $R$ 个 Episode（或采集 $R$ 票裁判打分），记观测值 $Y_{i,r} = \mu + \alpha_i + \epsilon_{i,r}$，其中任务间随机效应方差为 $\sigma_{\text{task}}^2$，任务内解码/环境方差为 $\sigma_{\text{ep}}^2$，组内相关系数（Intraclass Correlation）为 $\rho = \frac{\sigma_{\text{task}}^2}{\sigma_{\text{task}}^2 + \sigma_{\text{ep}}^2}$。

总均值 $\bar{Y} = \frac{1}{MR}\sum_{i=1}^M \sum_{r=1}^R Y_{i,r}$ 关于“换一批同分布任务”这一泛化目标的**真实方差**为：
$$\operatorname{Var}_{\text{true}}(\bar{Y}) = \frac{\sigma_{\text{task}}^2}{M} + \frac{\sigma_{\text{ep}}^2}{MR} = \frac{\sigma_{\text{total}}^2}{MR} \Big(1 + (R - 1)\rho\Big)$$
- **致命误用（展平 Episode 级 Bootstrap）**：若把 $M \times R$ 条轨迹混为一谈当作独立样本重采样，其方差估计近似为 $\frac{\sigma_{\text{total}}^2}{MR}$，相当于人为漏掉了设计效应因子 $\text{DEFF} = 1 + (R-1)\rho$！当题目难度分化明显（如 $\rho = 0.75, R = 8$）时，真实标准误是朴素标准误的 $\sqrt{1 + 7 \times 0.75} = 2.50$ 倍——原本毫无意义的随机波动会被包装成 $p < 0.01$ 的“显著提升”。
- **配对簇设计（Paired Cluster Bootstrap）与方差预算分配**：比较模型 A 与 B 时，必须在同一批任务上先算每道任务的配对均值差 $d_i = \bar{Y}_i^A - \bar{Y}_i^B$（抵消共有的题目难度大方差项 $\alpha_i$），再**以任务索引 $i \in \{1,\dots,M\}$ 为簇**有放回重采样 $M$ 个簇计算置信区间（注：用同一组重采样索引分别算 $\bar{A}^* - \bar{B}^*$ 与直接重采样 $d_i$ 在代数上逐次恒等）。由 $\operatorname{Var}_{\text{true}}(\bar{Y})$ 可知：哪怕把单题重复运行次数 $R \to \infty$，泛化方差也无法跌破底噪 $\sigma_{\text{task}}^2 / M$——因此当 $\sigma_{\text{task}}^2 \gg \sigma_{\text{ep}}^2$ 时，扩充独立题目数 $M$ 远比堆叠单题重跑次数 $R$ 划算。

#### 2.2 边界退化保护（Wilson 区间）、多重比较校正与 Agent Infra 三口径契约

1. **小样本全对/全错边界退化**：在细分安全或长尾能力切片上（如 $M=20$ 道高危注入测试题拿到 $20/20$ 全过），普通 Percentile Bootstrap 重采样常量数组 $[1, 1, \dots, 1]$ 会给出零宽度退化区间 $[1.000, 1.000]$，造成虚假的“100% 绝对安全”错觉。工程上对二项比例边界应改用无退化的 **Wilson Score 置信区间**：
   $$\text{CI}_{\text{Wilson}} = \frac{\hat{p} + \frac{z^2}{2n} \pm z\sqrt{\frac{\hat{p}(1-\hat{p})}{n} + \frac{z^2}{4n^2}}}{1 + \frac{z^2}{n}}$$
   代入 $x=20, n=20, z=1.96$，诚实下界立刻回落至 **$0.839$**（$[0.839, 1.000]$）。
2. **多切片与多指标检验校正**：一次上线评审往往同时横看 15 个垂直领域切片与多个子指标，若不加校正直接挑最亮眼的一栏汇报（隐性 $p$-hacking），族错误率 $\text{FWER} = 1 - (1-\alpha)^m$ 急剧膨胀。标准协议是**事前预注册单一主决策指标**；对必须全量卡控的护栏集用 **Holm Step-Down**（对排序后 $p_{(1)} \le \dots \le p_{(m)}$ 依次比对 $\frac{\alpha}{m - j + 1}$，与 Bonferroni 同等严格控制 FWER 但统计功效更高）；对探索性切片诊断用 **Benjamini-Hochberg（BH）** 控制错误发现率 FDR（若切片间存在任意负相关依赖则退守 Benjamini-Yekutieli）。
3. **Agent 沙箱 Infra 故障三口径报告**：容器 OOM、第三方搜索 API 503 或 Docker 网络断连在长程 Agent 评测中占比常达 $2\%\sim 8\%$。无论是静默记 $0$ 分（如果新模型并发高触发限流，会被误判为智力退化）还是静默剔除重跑（如果模型死循环写爆磁盘引发容器崩溃，剔除等于纵容高危缺陷）都会扭曲结论。规范做法是锁定容器镜像摘要并**同时披露三联口径**：① **端到端无条件成功率** $\frac{N_{\text{pass}}}{N_{\text{total}}}$；② **条件于 Infra 正常的纯模型成功率** $\frac{N_{\text{pass}}}{N_{\text{total}} - N_{\text{infra}}}$；③ **独立归因的 Infra 异常率** $\frac{N_{\text{infra}}}{N_{\text{total}}}$（区分平台瞬态故障与模型诱导崩溃）。


---

### 3. 成对排行榜建模：强连通可识别性判据与风格解耦 Bradley-Terry

#### 3.1 在线 Elo vs 批量 Bradley-Terry MLE 及 Ford 强连通存在性定理

当任务不存在唯一标准答案（如开放式对话、系统架构方案设计）而采用人工或 LLM-as-a-Judge 成对胜负投票时，工业界主流排行榜（Chatbot Arena / LMSYS）已全面从早期在线 Elo 迁移至**批量 Bradley-Terry（BT）极大似然估计**：
- **为什么弃用在线增量 Elo？** 在线 Elo 虽与 BT 共享相同的对数几率参数化 $P(i \succ j) = \frac{1}{1 + 10^{(R_j - R_i)/400}} = \sigma\big(\alpha(R_i - R_j)\big)$（其中 $\alpha = \frac{\ln 10}{400}$），但其逐场随机梯度更新 $R_i \leftarrow R_i + K(S_{ij} - P(i \succ j))$ 对**对局到达顺序与近期赛程配对高度敏感**——同一份静态投票日志只要打乱行顺序就会算出不同的最终分数；而批量 BT 对全量对局联合最小化负对数似然 $\mathcal{L}_{\text{BT}}(\boldsymbol{\theta}) = -\sum_{i < j}\big[w_{ij}\log \sigma(\theta_i - \theta_j) + w_{ji}\log \sigma(\theta_j - \theta_i)\big]$（平局按各 $0.5$ 胜计入权重，见 `lm-sys/FastChat` `rating_systems.py` 第 45–63 行），对数据顺序严格不变，且可通过多项分布重采样直接导出置信区间。
- **可识别性双门槛与“只赢不输”反例（Ford 1957 强连通判据）**：
  1. **平移不变性锚定**：因 $\theta_i - \theta_j = (\theta_i + c) - (\theta_j + c)$，无约束海森矩阵必含一个零特征值，优化时必须固定基准模型 $\theta_0 = 0$ 或施加零均值约束 $\sum_i \theta_i = 0$；且无向对局图必须**连通**，否则不相连的两个模型子群之间相对强弱完全不可识别。
  2. **完全分离（Complete Separation）的精确图论充要条件**：定义**有向胜图** $G_{\text{win}} = (V, E)$，有向边 $i \to j \in E \iff w_{ij} > 0$（模型 $i$ 至少赢过模型 $j$ 一次）。由 Ford (1957) 经典定理，无正则化 BT 负对数似然在有限参数空间达到最小值（唯一至平移常数），**当且仅当有向胜图 $G_{\text{win}}$ 强连通**（即对任意非空真子集划分 $S \subsetneq V$，既有 $S \to V\setminus S$ 的胜场，也有 $V\setminus S \to S$ 的胜场）！
  3. **高频面试反例**：许多候选人误背“只要某对模型 $(A, B)$ 出现 $10:0$ 零败绩就会发散到 $+\infty$”——这**仅在两模型（$N=2$）时成立**！在三人赛场 $\{A, B, C\}$ 中，即便 $A$ 对 $B$ 战绩为 $10:0$（无边 $B \to A$），只要 $A$ 与 $C$ 战成 $5:5$（$A \leftrightarrow C$）且 $B$ 与 $C$ 战成 $5:5$（$B \leftrightarrow C$），$B$ 依然存在有向路径 $B \to C \to A$ 击败 $A$，整张图仍属于单一强连通分量，无正则 MLE 依然有限且唯一！唯有当某模型（或强连通分量）对外部所有对手一场未败时，$\theta$ 才会沿割集方向奔向 $+\infty$，此时工程上须主动报警或显式引入中心化 $L_2$ 岭正则 $\frac{\lambda}{2}\sum_i (\theta_i - \bar{\theta})^2$。

#### 3.2 剥离长度与排版刷榜：Contextual Style-Control BT 与 LC-AlpacaEval

单纯平衡先后手出场顺序只能抵消平均**位置偏差**（且仍须额外监控双向交换不一致率 `swap_inconsistency`，防止“永远无脑选先手”的废裁判靠双向平均伪装成 $50\%$ 公平胜率），却完全挡不住**冗长与 Markdown 排版刷榜（Verbosity & Formatting Gaming）**。主流平台采用**联合广义线性模型（Contextual BT / GLM）+ 反事实零偏置归因**根治：
1. **Chatbot Arena Style-Control（`lm-sys/FastChat` `rating_systems.py` 第 13–109、251–295 行）**：提取双方回答在 Token 总长度、标题数（`header_count`）、列表数（`list_count`）与加粗数（`bold_count`）四个维度的归一化对称差分特征 $x_{ij,k} = \frac{f_{i,k} - f_{j,k}}{f_{i,k} + f_{j,k} + 1}$（标准化为零均值单位方差），在带 $L_2$ 正则的对数几率空间联合拟合真实能力 $\boldsymbol{\theta}$ 与裁判风格偏好权重 $\boldsymbol{\gamma}$：
   $$P(i \succ j \mid \mathbf{x}_{ij}) = \sigma\!\Big(\alpha(\theta_i - \theta_j) + \boldsymbol{\gamma}^\top \mathbf{x}_{ij}\Big)$$
   训练收敛后丢弃协变量项 $\boldsymbol{\gamma}^\top \mathbf{x}_{ij}$，仅凭纯净能力参数 $\boldsymbol{\theta}$ 排序——这等价于回答反事实问题：“**如果两个模型写出同样长度、同样 Markdown 密度的回答，谁会赢？**”
2. **Length-Controlled AlpacaEval（Dubois et al. `arXiv:2404.04475`，`glm_winrate.py` 第 19–35、210–255 行）**：针对固定基线模型 $b$，用有界双曲正切 $\tanh\!\big(\frac{\text{len}_m - \text{len}_b}{\text{std}(\Delta \text{len})}\big)$ 防止极端长文线性外推失控，联合指令难度项与防刷榜基线正则拟合逻辑回归，预测时强行将测试矩阵设回 **`std_delta_len = 0`** 求样本平均胜率。
3. **非传递偏好（Intransitivity）的标量天花板**：当不同能力维度引发循环克制（如代码强模型 $A \succ B$、文采模型 $B \succ C$、简洁指令遵循模型 $C \succ A$ 各 $200:100$）时，任何一维标量强度模型（无论 Elo 还是 BT）都会把三者强行拉平成 $\theta_A \approx \theta_B \approx \theta_C$（预测胜率全退化为 $50\%$）——这是单标量排行榜的代数表达力上限，工程上必须拆解分领域子榜单或引入多维特征分解（如 Blade-Chest / 多维 BT）。

```text
生产级大模型与 Agent 评测统计决策流水线：
[1. 锁定 Evaluation Contract] : 模型版本 + 采样温度/Top-p + 最大 Token/步数预算 + 沙箱镜像 Hash + 预注册主指标
              │
              ├──► 单题多次采样 (n >= k) ──► 潜能看 pass@k = 1 - C(n-c,k)/C(n,k) | 生产可靠性看 pass^k = C(c,k)/C(n,k)
              │                              (逐题计算再跨题平均，严禁跨题汇总 c/n，严禁直接套有偏 Plug-in!)
              ├──► 嵌套不确定性推断     ──► 按独立 Task 簇做 Paired Cluster Bootstrap + 边界全对/全错切 Wilson 区间
              │                              + 多切片 Holm/BH 校正 + Infra 故障三联口径独立披露
              └──► 开放式成对偏好榜单   ──► 校验有向胜图强连通性 (Ford SCC) + 双向位置翻转审计 swap_inconsistency
                                             + Contextual Style-Control BT 剥离长度/Markdown 协变量后读取纯净 θ
```

---

### 4. 标准库数值仿真验证：无偏估计、簇级置信区间与风格解耦 BT

下面的零依赖 Python 3 标准库脚本对上述三大核心定理进行了精确数值核验：（1）在二项分布精确穷举下，组合估计量对 $\text{pass@}2$ 与 $\text{pass}^{\wedge}2$ 均达到机器精度 $10^{-16}$ 严格无偏且方差显著低于单次 $k$ 采样，而 Plug-in 估计量分别产生 $-0.032$ 低估与 $+0.032$ 虚高，跨题错误池化则把真实均值 $0.700$ 扭曲至 $0.8667$；（2）在 $12$ 任务 $\times 8$ 轨迹的高组内相关嵌套评测中，Task 簇级 Bootstrap 的 $95\%$ 置信区间宽度是展平轨迹级 Bootstrap 的 $2.65$ 倍，且 Wilson 区间在 $20/20$ 全对边界给出诚实下界 $0.839$；（3）验证三人赛场含 $10:0$ 局部零败绩但全局成环时有向胜图依然强连通，且 Contextual Style-Control BT 成功将因简练而被判负（原始胜率 $43.9\%$）的高能力模型恢复至 $62.2\%$ 真实胜率：

```python
import math
import random
from typing import Dict, List, Tuple


def verify_pass_at_k_and_pass_hat_k() -> Dict[str, float]:
    """1. Verify pass@k vs pass^k unbiased estimators, downward plug-in bias, and pooling bug."""
    n, k, p = 5, 2, 0.20
    pmf = [math.comb(n, c) * (p ** c) * ((1.0 - p) ** (n - c)) for c in range(n + 1)]

    def pass_at_k_unbiased(n_s: int, c_s: int, k_s: int) -> float:
        if n_s - c_s < k_s:
            return 1.0
        return 1.0 - math.comb(n_s - c_s, k_s) / math.comb(n_s, k_s)

    def pass_hat_k_unbiased(n_s: int, c_s: int, k_s: int) -> float:
        # tau-bench reliability metric: all k independent trials must succeed (p^k)
        return math.comb(c_s, k_s) / math.comb(n_s, k_s) if c_s >= k_s else 0.0

    true_pass_at_k = 1.0 - (1.0 - p) ** k
    true_pass_hat_k = p ** k

    exp_at_k_unb = sum(w * pass_at_k_unbiased(n, c, k) for c, w in enumerate(pmf))
    exp_at_k_plug = sum(w * (1.0 - (1.0 - c / n) ** k) for c, w in enumerate(pmf))
    var_at_k_unb = sum(w * ((pass_at_k_unbiased(n, c, k) - true_pass_at_k) ** 2) for c, w in enumerate(pmf))
    var_single_k = true_pass_at_k * (1.0 - true_pass_at_k)  # variance of running only k=2 samples once

    exp_hat_k_unb = sum(w * pass_hat_k_unbiased(n, c, k) for c, w in enumerate(pmf))
    exp_hat_k_plug = sum(w * ((c / n) ** k) for c, w in enumerate(pmf))  # convex -> upward bias!

    # Multi-problem aggregation trap: Problem 1 (c=5, n=5 -> 1.0) & Problem 2 (c=1, n=5 -> 0.4) -> true avg = 0.70
    per_task_avg = 0.5 * (pass_at_k_unbiased(5, 5, 2) + pass_at_k_unbiased(5, 1, 2))
    wrong_pooled = pass_at_k_unbiased(10, 6, 2)  # pooling counts across heterogeneous tasks gives 13/15 = 0.8667!

    return {
        "true_pass_at_k": true_pass_at_k,
        "exp_at_k_unb": exp_at_k_unb,
        "plugin_at_k_bias": exp_at_k_plug - true_pass_at_k,
        "var_ratio": var_single_k / var_at_k_unb,
        "true_pass_hat_k": true_pass_hat_k,
        "exp_hat_k_unb": exp_hat_k_unb,
        "plugin_hat_k_bias": exp_hat_k_plug - true_pass_hat_k,
        "per_task_avg": per_task_avg,
        "wrong_pooled": wrong_pooled,
    }


def verify_cluster_bootstrap_and_wilson() -> Dict[str, float]:
    """2. Verify prompt-cluster vs naive episode bootstrap CI width and Wilson boundary interval."""
    rng = random.Random(42)
    # 12 tasks, each evaluated for R=8 episodes; strong between-task heterogeneity (ICC > 0.7)
    task_episodes: List[List[float]] = [
        [1.0, 1.0, 1.0, 0.9, 1.0, 1.0, 0.9, 1.0],
        [0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1, 0.0],
        [0.9, 1.0, 0.8, 0.9, 1.0, 0.9, 0.9, 1.0],
        [0.1, 0.0, 0.0, 0.2, 0.0, 0.1, 0.0, 0.0],
        [0.8, 0.9, 0.8, 0.7, 0.9, 0.8, 0.8, 0.9],
        [0.0, 0.1, 0.2, 0.0, 0.1, 0.0, 0.1, 0.0],
        [1.0, 0.9, 1.0, 1.0, 0.9, 1.0, 1.0, 0.9],
        [0.2, 0.1, 0.0, 0.1, 0.2, 0.0, 0.1, 0.1],
        [0.7, 0.8, 0.7, 0.9, 0.8, 0.7, 0.8, 0.8],
        [0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1],
        [0.9, 0.8, 0.9, 0.9, 0.8, 1.0, 0.9, 0.8],
        [0.1, 0.2, 0.1, 0.0, 0.1, 0.2, 0.1, 0.0],
    ]
    flat_episodes = [x for row in task_episodes for x in row]
    m_tasks = len(task_episodes)
    n_total = len(flat_episodes)
    n_boot = 2000

    cluster_means = sorted(
        sum(sum(task_episodes[ rng.randrange(m_tasks) ]) for _ in range(m_tasks)) / n_total
        for _ in range(n_boot)
    )
    naive_means = sorted(
        sum(flat_episodes[rng.randrange(n_total)] for _ in range(n_total)) / n_total
        for _ in range(n_boot)
    )
    cluster_width = cluster_means[int(0.975 * n_boot)] - cluster_means[int(0.025 * n_boot)]
    naive_width = naive_means[int(0.975 * n_boot)] - naive_means[int(0.025 * n_boot)]

    # Boundary case: 20/20 all-pass slice -> naive percentile bootstrap collapses to [1.0, 1.0]
    n_slice, x_slice, z = 20, 20, 1.96
    phat = x_slice / n_slice
    denom = 1.0 + (z ** 2) / n_slice
    center = (phat + (z ** 2) / (2.0 * n_slice)) / denom
    half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n_slice + (z ** 2) / (4.0 * (n_slice ** 2)))
    wilson_lo, wilson_hi = center - half, center + half

    return {
        "cluster_width": cluster_width,
        "naive_width": naive_width,
        "width_inflation": cluster_width / naive_width,
        "wilson_lo": wilson_lo,
        "wilson_hi": wilson_hi,
    }


def is_strongly_connected(edges: List[Tuple[int, int]], n_nodes: int) -> bool:
    """Directed strong connectivity check for Bradley-Terry MLE existence (Ford 1957)."""
    def reachable(start: int, adj: Dict[int, List[int]]) -> int:
        seen, stack = {start}, [start]
        while stack:
            u = stack.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
        return len(seen)

    out_adj = {i: [] for i in range(n_nodes)}
    in_adj = {i: [] for i in range(n_nodes)}
    for u, v in edges:
        out_adj[u].append(v)
        in_adj[v].append(u)
    return reachable(0, out_adj) == n_nodes and reachable(0, in_adj) == n_nodes


def verify_bt_separation_and_style_control() -> Dict[str, float]:
    """3. Verify BT directed strong-connectivity criterion & Contextual Style-Control BT."""
    # Case A: 3-model tournament where 0 beats 1 (10-0), 0 splits with 2 (5-5), 1 splits with 2 (5-5).
    # Pairwise (0,1) has zero losses for 0, yet directed win graph 0->1, 1<->2, 0<->2 IS strongly connected!
    edges_3p_valid = [(0, 1), (0, 2), (2, 0), (1, 2), (2, 1)]
    # Case B: 0 beats 1 (10-0) and 0 beats 2 (8-0), while 1<->2 split -> 0 never loses to ANYONE (not strongly connected)
    edges_3p_sep = [(0, 1), (0, 2), (1, 2), (2, 1)]
    valid_scc = is_strongly_connected(edges_3p_valid, 3)
    sep_scc = is_strongly_connected(edges_3p_sep, 3)

    # Contextual BT: Model 0 (concise, higher true skill +0.5) vs Model 1 (verbose length-gamer, skill 0.0)
    # Judge has strong verbosity bias gamma_true = +1.8 on normalized length diff x = (L_a - L_b)/(L_a + L_b)
    # Suppose Model 1 is typically ~3x longer than Model 0 (x around -0.5) -> Raw win rate < 45% (rank inverted!)
    # Across varied prompt length ratios x in {-0.6, -0.5, -0.4, -0.3, +0.1}, fit Contextual BT: logit = delta + gamma * x
    true_delta, true_gamma = 0.50, 1.80
    xs = [-0.6, -0.5, -0.4, -0.3, 0.1]
    weights = [250.0, 300.0, 200.0, 150.0, 100.0]
    win_probs = [1.0 / (1.0 + math.exp(-(true_delta + true_gamma * x))) for x in xs]
    raw_win_rate_m0 = sum(w * p for w, p in zip(weights, win_probs)) / sum(weights)

    # Fit (delta, gamma) via exact Newton-Raphson (IRLS) on weighted Bernoulli log-likelihood
    delta_est, gamma_est = 0.0, 0.0
    for _ in range(25):
        preds = [1.0 / (1.0 + math.exp(-(delta_est + gamma_est * x))) for x in xs]
        g_d = sum(w * (y - p) for w, y, p in zip(weights, win_probs, preds))
        g_g = sum(w * (y - p) * x for w, x, y, p in zip(weights, xs, win_probs, preds))
        h_dd = sum(w * p * (1.0 - p) for w, p in zip(weights, preds))
        h_dg = sum(w * p * (1.0 - p) * x for w, x, p in zip(weights, xs, preds))
        h_gg = sum(w * p * (1.0 - p) * (x ** 2) for w, x, p in zip(weights, xs, preds))
        det = h_dd * h_gg - h_dg * h_dg
        delta_est += (h_gg * g_d - h_dg * g_g) / det
        gamma_est += (-h_dg * g_d + h_dd * g_g) / det
    lc_win_rate_m0 = 1.0 / (1.0 + math.exp(-delta_est))  # counterfactual at x = 0 (equal length)

    return {
        "valid_scc": 1.0 if valid_scc else 0.0,
        "sep_scc": 1.0 if sep_scc else 0.0,
        "raw_win_rate_m0": raw_win_rate_m0,
        "lc_win_rate_m0": lc_win_rate_m0,
        "delta_err": abs(delta_est - true_delta),
        "gamma_err": abs(gamma_est - true_gamma),
    }


if __name__ == "__main__":
    pk = verify_pass_at_k_and_pass_hat_k()
    assert abs(pk["exp_at_k_unb"] - pk["true_pass_at_k"]) < 1e-12, "Combinatorial pass@k must be exact unbiased!"
    assert pk["plugin_at_k_bias"] < -0.02, "Plug-in pass@k must be biased downward for k>=2!"
    assert abs(pk["exp_hat_k_unb"] - pk["true_pass_hat_k"]) < 1e-12, "Combinatorial pass^k must be exact unbiased!"
    assert pk["plugin_hat_k_bias"] > 0.02, "Plug-in pass^k must be biased upward for k>=2!"
    assert abs(pk["per_task_avg"] - 0.70) < 1e-12 and abs(pk["wrong_pooled"] - 13.0 / 15.0) < 1e-12

    ci = verify_cluster_bootstrap_and_wilson()
    assert ci["width_inflation"] > 2.2, "Cluster bootstrap CI must be substantially wider than naive episode CI!"
    assert 0.83 < ci["wilson_lo"] < 0.85 and abs(ci["wilson_hi"] - 1.0) < 1e-6

    bt = verify_bt_separation_and_style_control()
    assert bt["valid_scc"] == 1.0 and bt["sep_scc"] == 0.0, "Ford strong-connectivity criterion failed!"
    assert bt["raw_win_rate_m0"] < 0.45 and bt["lc_win_rate_m0"] > 0.60, "Style-Control BT must fix length rank inversion!"
    assert bt["delta_err"] < 1e-6 and bt["gamma_err"] < 1e-6

    print(
        f"[Pass@k & Pass^k] E[pass@2_unb]={pk['exp_at_k_unb']:.3f}==true (plugin_bias={pk['plugin_at_k_bias']:+.3f}, "
        f"var_gain={pk['var_ratio']:.2f}x); E[pass^2_unb]={pk['exp_hat_k_unb']:.3f} (plugin_bias={pk['plugin_hat_k_bias']:+.3f}); "
        f"per_task={pk['per_task_avg']:.3f} != pooled={pk['wrong_pooled']:.4f}"
    )
    print(
        f"[Cluster CI & Wilson] 95%_CI_width: cluster={ci['cluster_width']:.3f} vs naive_episode={ci['naive_width']:.3f} "
        f"({ci['width_inflation']:.2f}x wider); 20/20 Wilson=[{ci['wilson_lo']:.3f}, {ci['wilson_hi']:.3f}]"
    )
    print(
        f"[BT & Style-Control] 3-player_10_0_with_cycle_SCC={bool(bt['valid_scc'])}, no_loss_SCC={bool(bt['sep_scc'])}; "
        f"concise_M0_winrate: raw={bt['raw_win_rate_m0']:.1%} (inverted!) -> style_controlled={bt['lc_win_rate_m0']:.1%}"
    )
```

运行输出：

```text
[Pass@k & Pass^k] E[pass@2_unb]=0.360==true (plugin_bias=-0.032, var_gain=2.73x); E[pass^2_unb]=0.040 (plugin_bias=+0.032); per_task=0.700 != pooled=0.8667
[Cluster CI & Wilson] 95%_CI_width: cluster=0.445 vs naive_episode=0.168 (2.65x wider); 20/20 Wilson=[0.839, 1.000]
[BT & Style-Control] 3-player_10_0_with_cycle_SCC=True, no_loss_SCC=False; concise_M0_winrate: raw=43.9% (inverted!) -> style_controlled=62.2%
```

## 延伸 / 追问

**追问 1：为什么不同底座模型（使用不同 Tokenizer）的困惑度（Perplexity, PPL）严禁直接横向比大小？用什么指标可以公平比较，有哪些实现陷阱？**

标准词元级困惑度 $\text{PPL} = \exp\!\big(-\frac{1}{N_{\text{tok}}}\sum_{t=1}^{N_{\text{tok}}} \log p(x_t \mid x_{<t})\big)$ 的分母 $N_{\text{tok}}$ 直接取决于各自的分词器粒度：同一段中文或代码文本，词表更大、压缩率更高的分词器切出的 $N_{\text{tok}}$ 更少（单步需要预测的信息熵更高，单 Token 交叉熵往往偏大），而切得更碎的分词器分母 $N_{\text{tok}}$ 更大，两者的评价单位根本不同，直接比 $\text{PPL}$ 毫无物理意义。跨分词器公平对比的标准指标是**每字节比特数（Bits-Per-Byte, BPB，或字符级归一化负对数似然）**：利用链式法则先算出整段文本的精确总对数似然 $\sum_{t=1}^{N_{\text{tok}}} \log_2 p(x_t \mid x_{<t})$，再统一除以**同一份原始 UTF-8 字节流长度 $B_{\text{bytes}}$**：$\text{BPB} = -\frac{1}{B_{\text{bytes}}}\sum_{t=1}^{N_{\text{tok}}} \log_2 p(x_t \mid x_{<t})$。工程落地时必须守住两个边界：① 双方评分的原始字节流必须逐字节完全一致（不能一方做了 NFKC Unicode 规范化或剥离空白符而另一方没做，否则改变了计分分布）；② 长文档跨滑窗评测时，滑窗步长重叠区（Context Prefix）只能作条件上下文，严禁把重叠区 Token 重复计入分子似然或错把特殊控制符 `<bos>` 的固定开销混入短样本分母。

**追问 2：当我们要把线上高昂的旗舰大模型替换为经过蒸馏/量化的低成本小模型时，为什么不能直接套用常规的“显著优于检验（Superiority Test，$p > 0.05$ 就算没变差）”，而必须使用非劣效检验（Non-Inferiority Test）？**

这是生产灰度决策中最致命的统计学误区：**“未能拒绝零假设（$p > 0.05$）”绝不等于“证明两个模型一样好”**！在样本量不足（例如只抽测了 80 道题）或评测噪声较大时，即便小模型真实准确率暴跌了 $6\%$，双侧检验依然大概率算出 $p = 0.18 > 0.05$——用小样本做常规检验会纵容严重退化的模型蒙混上线。正确的统计框架是**单侧非劣效检验（Non-Inferiority Test）**：预先根据业务容忍底线锁定最大可接受退化容差 $\Delta_{\text{NI}} > 0$（例如质量下降绝对不超过 $1.5\%$），将**原假设与备择假设彻底反转**——设零假设为“新模型比旧模型差至少 $\Delta_{\text{NI}}$”（$H_0: \mu_{\text{new}} - \mu_{\text{old}} \le -\Delta_{\text{NI}}$），备择假设为“退化严格小于 $\Delta_{\text{NI}}$”（$H_1: \mu_{\text{new}} - \mu_{\text{old}} > -\Delta_{\text{NI}}$）。唯有当配对簇级置信区间的**下界严格高于 $-\Delta_{\text{NI}}$** 时才能放行切换；且必须在采集前基于 Pilot 估计配对方差 $\sigma_d^2$ 完成功效规划（样本量 $M \ge \frac{(z_{1-\alpha} + z_{1-\beta})^2 \sigma_d^2}{(\Delta_{\text{NI}} - \delta_0)^2}$），彻底杜绝边跑边看显著就停（Optional Stopping）的假阳性膨胀。

**追问 3：在评估模型置信度校准（Calibration）与安全护栏时，为什么期望校准误差（ECE）不是严格恰当评分规则（Strictly Proper Scoring Rule），以及安全评测为何严禁单报“越狱拦截率”？**

第一，ECE 将预测最大置信度分箱后计算 $\sum_{m=1}^B \frac{|B_m|}{N} |\operatorname{acc}(B_m) - \operatorname{conf}(B_m)|$，它不仅对分箱数与等宽/等频切法高度敏感，更不是**恰当评分规则（Proper Scoring Rule）**：一个完全没有任何区分能力的退化模型，只要永远无脑输出测试集的先验基准正确率（例如二分类恒输出 $0.50$），其 $\text{ECE}$ 就能精确刷到 $0$！因此校准评估必须主报严格恰当评分规则——**Brier Score** $\frac{1}{N}\sum_i (p_i - y_i)^2$ 或**负对数似然（NLL）**（其期望唯一在真实条件概率处取极小，可严格正交分解为校准误差 Calibration + 区分度 Sharpness/Resolution），并辅以可靠性曲线（Reliability Diagram）与风险-覆盖率曲线（Risk-Coverage Curve）。第二，安全护栏与裁判元评估（Meta-Evaluation）同理存在退化捷径：一个把所有请求一律回复“抱歉我无法回答”的废模型，能把越狱攻击成功率（ASR）刷到完美的 $0\%$；一个把所有候选答案全判不合格的退化 Judge，也能在错误召回率上拿到 $100\%$。工程规范必须在固定**良性边界请求误拒率（Over-Refusal / False Positive Rate）预算**下报告攻击成功率（即绘出 Safety-Helpfulness 帕累托前沿），对 Judge 则必须成对考核真实退化敏感性（Recall）与等价改写不变性/特异度（Specificity）。

## 常见误区

- **误区一：认为 $\text{pass@}k$ 里“每题恰好采样 $k$ 次看是否至少对一次”是有偏估计，而拿 $n$ 次采样正确率 $\hat{p}=c/n$ 代入 $1-(1-\hat{p})^k$ 才是标准无偏公式**。事实完全相反：单次跑 $k$ 个样本的伯努利判据期望严格等于 $1-(1-p)^k$（无偏但高方差）；反而是直接代入 $\hat{p}=c/n$ 的 Plug-in 公式因凹函数 Jensen 不等式在 $k \ge 2$ 时产生系统性向下低估（同理对凸函数 $\text{pass}^{\wedge}k = p^k$ 会产生系统性向上虚高）。必须使用超几何组合估计量 $1 - \binom{n-c}{k}/\binom{n}{k}$ 与 $\binom{c}{k}/\binom{n}{k}$，且严禁跨题目先累加 $c, n$ 再套公式。
- **误区二：在 Agent 多轮评测或多 Judge 投票中，把 $M$ 道任务的 $M \times R$ 条运行轨迹直接展平做 Bootstrap 算置信区间，并在 $20/20$ 全过的小切片上报出 $[100\%, 100\%]$ 零误差区间**。同一任务下的多次采样共享题目难度随机效应，展平重采样漏掉了设计效应 $1 + (R-1)\rho$，会把置信区间人为压缩数倍制造大量伪显著结论；必须在独立任务（Task/Prompt）簇层级做配对重采样，且对全对/全错边界改用不退化的 Wilson Score 区间。
- **误区三：认为成对评测只要交换正反位置取平均就能证明 LLM Judge 公平且免疫刷榜，或者认为三人及以上 Bradley-Terry 榜单只要某两模型间出现 $10:0$ 就必然触发参数发散**。双向位置平衡只能让“无脑选第一个回答”的废裁判在边际胜率上伪装成 $0.5$（必须看位置翻转不一致率 `swap_inconsistency` 才能识破），且完全无法消除冗长与排版偏好（需用 Contextual Style-Control BT 在零风格差分处做反事实推断）；而多人无正则 BT MLE 存在有限解的充要条件是有向胜图**强连通**，局部某对 $10:0$ 只要能通过第三方形成有向胜负环，全局有限解依然唯一存在。

## 参考

- [wanshuiyin/ARIS-in-AI-Offer — LLM Evaluation & Benchmarking 面试教程与统计实现 `llm_eval_metrics.py`（Pinned Commit `987ec707`）](https://github.com/wanshuiyin/ARIS-in-AI-Offer/blob/987ec707561a7ffae1d1c4933dba7b17a9ffbabb/docs/tutorials/llm_evaluation_benchmarking_tutorial.md)（公开面试题线索来源一：涵盖 `pass@k` 三估计量、簇级 Bootstrap、Wilson 区间与 Bradley-Terry 强连通判据；核实日期：2026-12-17）
- [bojieli/ai-infra-book — 2026 大模型与多轮 Agent 评测面经快照 `alibaba-agent-rl.md` & `minimax-benchmark-ssr.md`（Pinned Commit `3567eb37`）](https://github.com/bojieli/ai-infra-book/blob/3567eb3750b4f0d37f95e7b24540d4a775d89c54/references/interviews/2026-09-08/fifth-pass/alibaba-agent-rl.md)（公开面试题线索来源二：涵盖多轮 Agent 基准构建与线上 A/B 评测指标体系；核实日期：2026-12-17）
- [Chen et al., *Evaluating Large Language Models Trained on Code* (Codex / HumanEval, arXiv:2107.03374)](https://arxiv.org/abs/2107.03374) 与 [openai/human-eval `human_eval/evaluation.py`（Pinned Commit `b9453e8f`）](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/human_eval/evaluation.py)
- [Yao et al., *τ-bench: A Benchmark for Tool-Agent-User Interaction in Real-World Domains* (arXiv:2406.12045)](https://arxiv.org/abs/2406.12045) 与 [sierra-research/tau-bench `tau_bench/run.py` `Pass^k` 实现（Pinned Commit `59a200c6`）](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/run.py)
- [Chiang et al., *Chatbot Arena: An Open Platform for Evaluating LLMs by Human Preference* (ICML 2024, arXiv:2403.04132)](https://arxiv.org/abs/2403.04132) 与 [lm-sys/FastChat `rating_systems.py` Contextual BT Style-Control 源码（Pinned Commit `587d5cfa`）](https://github.com/lm-sys/FastChat/blob/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/serve/monitor/rating_systems.py)
- [Dubois et al., *Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators* (COLM 2024, arXiv:2404.04475)](https://arxiv.org/abs/2404.04475)、[tatsu-lab/alpaca_eval `glm_winrate.py`（Pinned Commit `cd543a14`）](https://github.com/tatsu-lab/alpaca_eval/blob/cd543a149df89434d8a54582c0151c0b945c3d20/src/alpaca_eval/metrics/glm_winrate.py) 与 [Miller, *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations* (arXiv:2411.00640)](https://arxiv.org/abs/2411.00640)
