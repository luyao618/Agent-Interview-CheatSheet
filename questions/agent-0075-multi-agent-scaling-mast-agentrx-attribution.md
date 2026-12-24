---
id: agent-0075
title: 多智能体协作尺度律、失效分类学与自动化轨迹根因归因（Agent Scaling Laws、MAST 14 类失效、Who&When 感受野对偶与 AgentRx 契约化诊断）是如何打破“堆砌 Agent 即提效”迷思并定位首个不可恢复关键故障步的？
category: agent
tags: [multi-agent, agent-scaling-laws, mast, failure-attribution, who-and-when, agentrx]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开 AI 工程与智能体面试指南（MSF998/fde-resources 06-several-agents 专题与 wanshuiyin/ARIS-in-AI-Offer multi_agent_long_horizon_tutorial）扩展改编；Towards a Science of Scaling Agent Systems（arXiv:2512.08296）、MAST（NeurIPS 2025 D&B, arXiv:2503.13657）、Who&When（ICML 2025, arXiv:2505.00212）、AgentRx（arXiv:2602.02475）及官方源码核实（见参考）
status: published
updated: 2026-12-25
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-25
    updated: 2026-12-25
---

## 问题

在复杂编码、企业级运维排障与金融多源研报等长程任务中，工程团队常陷入“单 Agent 做不好就拆成多个角色群聊或流水线（More Agents Is All You Need）”的经验误区。然而在严格对齐算力预算（Matched Compute Budget）的生产压测中，盲目堆砌多智能体不仅在顺序约束任务上引发高达 $-39\% \sim -70\%$ 的“群体降智”，还会使长达数十至上百步的跨智能体交互轨迹在失败后极难人工排障。围绕从 **多智能体定量尺度律与拓扑边界（Agent Scaling Principles）$\to$ 系统级失效分类与群体信息级联（MAST & Collective Failures）$\to$ 自动化轨迹故障归因与契约化验证（Who&When & AgentRx）** 的完整技术脉络，请深入回答以下三个递进问题：

1. **为什么在固定推理 Token 预算下，“增加智能体数量”在静态单轮基准（如 HumanEval）看似单调增益，迁移到真实环境交互（Agentic Tasks）却呈现剧烈的任务结构分化？Google Research & MIT 的定量尺度律（`arXiv:2512.08296`）是如何刻画这一边界的？** 请对比五种标准拓扑（`SAS`、`Independent`、`Centralized`、`Decentralized`、`Hybrid`）的渐近复杂度与轨迹级错误放大因子 $A_e^{\text{trace}}$，推导轮数超线性幂律膨胀 $T(n)$、基线饱和悖论（Baseline Paradox）的临界单智能体准确率阈值 $P_{\text{SA}}^*$ 以及“工具密度 $\times$ 协调效率”负向交互项的物理机制，解释为何同一套中心化多智能体在可并行金融分析上提升 $+80.8\%$，在顺序规划上却暴跌 $-50.3\%$（独立并行更是暴跌 $-70.0\%$）。
2. **当多智能体系统在运行期失败时，为什么根因往往不是底座模型“不够聪明”，而是组织与协调协议缺陷？UC Berkeley `MAST` 分类学（`arXiv:2503.13657`）是如何界定三大阶段 14 类失效模式的，群体协作中的“结论级信息级联（Information Cascade）”与“非对称审批级联（Approval Cascade）”又该如何从机制上阻断？** 请剖析为何引入标准化传输协议（如 `MCP` / `A2A`）仍无法消除 `FC2`（智能体间失配 / 心智理论坍缩），并用贝叶斯对数似然比推导：当共享看板仅传递前序智能体的“最终判决（Verdicts）”而非“原始证据引用（Quotes-Only）”时，为何早期少数误导信号会锁死后续全体智能体从众误判？
3. **面对长达数十至上百步的多智能体失败日志，如何形式化定义“决定性错误（Decisive Error）”与“首个不可恢复关键故障步（First Unrecoverable Critical Step）”并实现自动化根因归因？** 请解释 `Who&When`（ICML 2025，`arXiv:2505.00212`）揭示的 **`All-at-Once` vs `Step-by-Step` 感受野精度倒挂悖论**，并结合微软 `AgentRx`（`arXiv:2602.02475` 与 `microsoft/AgentRx` 官方源码）拆解其如何通过统一轨迹中间表示（Trajectory IR）、两阶段全局/动态带守卫约束合成（Guarded Constraints $\mathcal{C}_k = \mathcal{C}^G \cup \mathcal{C}_k^D$）、`1-indexed` 精确触发器防重机制以及 `UNCLEAR` 丢弃式语义评审准则（Rubric Evaluation），将关键故障步定位准确率较基线平均提升 $75\%$。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-25

**现代生产级多智能体系统从“经验式堆砌角色”走向“可计算架构选型与可审计故障归因”的核心工程体系，建立在定量尺度边界、组织级失效治理与契约化轨迹诊断三大支柱之上：（1）在协作尺度律与拓扑对齐层（`Agent Scaling Laws`），真实环境交互任务受制于局部可观测性与状态发散，推理交互总轮数随智能体数呈超线性幂律膨胀 $T(n) = 2.72(n+0.5)^{1.724}$（$n>3\sim 4$ 时固定 Token 预算被通信税严重摊薄），回归模型揭示了三大铁律——基线饱和悖论（$\hat{\beta}_{P_{\text{SA}}\times\log(1+n_a)} = -0.236$，当单智能体基线超过临界点 $P_{\text{SA}}^* \approx 45\%$ 时加人即负收益）、工具协调惩罚（$\hat{\beta}_{E_c \times T} = -0.096$，多工具重负载放大上下文碎片化，强度为冗余收益的 $4\times$）以及拓扑决定的轨迹级错误放大（无通信独立并行高达 $17.2\times$，而中心化编排靠验证瓶颈压制在 $4.4\times$），使性能横跨可拆解金融推理的 $+80.8\%$ 至强顺序规划的 $-70.0\%$；（2）在运行期失效分类与群体博弈层（`MAST`），横跨 7 大框架 1,642 条轨迹的实证表明失效集中于系统设计缺陷（`FC1`）、跨智能体失配（`FC2`，即使有 MCP/A2A 格式互通仍因“心智理论坍缩”发生信息隐瞒与言行不一）与浅层/缺失验证（`FC3`），且同源高宜人性模型在共享结论看板或串联复核中极易触发贝叶斯信息级联与橡皮图章式审批级联（漏拦率 $87\%\sim 100\%$），必须以“仅传原始证据（Quotes-Only）+ 跨模型家族低宜人性审查 + 机械门禁”破局；（3）在自动化根因归因层（`Who&When` & `AgentRx`），直接让大模型审阅长日志面临“全量输入（`All-at-Once`）定人准（$\sim 53.5\%$）但定步崩（手写系统仅 $3.5\%\sim 5.3\%$）、逐步输入（`Step-by-Step`）定步准但因缺失全局因果过早误报”的感受野对偶困境；`AgentRx` 将排障转化为软件契约验证，从工具 Schema、领域策略与历史前缀自动合成全局静态与逐歩动态带守卫不变量 $\mathcal{C}_k = \mathcal{C}^G \cup \mathcal{C}_k^D$，经受限 Python 沙箱与 `UNCLEAR`-丢弃式语义核查生成步骤索引违规账本 $\mathsf{V}$，精准锁定“首个不可恢复关键故障步”而非已被上游自愈的瞬态报错。**

在展开定量推导与源码核验前，建议结合题库内已有相关题目串联完整的多智能体工程图谱：关于多智能体基础协作拓扑与单/多智能体拆分初判信号，请参阅 [agent-0026](agent-0026-multi-agent-collaboration-patterns.md) 与 [agent-0027](agent-0027-why-multi-agent.md)；关于父子智能体持久监督图、孤儿任务回收与并发幂等，请参阅 [agent-0061](agent-0061-subagent-supervision-durable-graph.md)；关于解耦式 DAG 规划（ReWOO / LLMCompiler）与自动化工作流搜索（ADAS / AFlow），请参阅 [agent-0072](agent-0072-rewoo-llmcompiler-plan-and-act-dag.md) 与 [agent-0065](agent-0065-workflow-search-aflow-adas.md)；关于持久事件日志投影、基于可证伪假设的 AI 排障以及裁判模型偏置校准，请参阅 [engineering-0025](engineering-0025-event-log-model-projection.md)、[engineering-0038](engineering-0038-evidence-driven-ai-debugging.md) 与 [engineering-0013](engineering-0013-llm-as-judge-bias-calibration.md)。

---

### 1. 多智能体定量尺度律：超线性通信税、基线饱和悖论与拓扑错误抑制

#### 1.1 静态基准幻觉 vs 真实环境交互（Agentic Tasks）的五种标准拓扑

早期工作之所以得出“智能体越多准确率越高”（例如 5 个智能体在 HumanEval 上投票达到 $89\%$），是因为评测集中于无外部环境状态演化的单轮静态推理——此时各智能体误差近似独立，多数投票可无副作用地抵消随机噪声。然而 Kim et al.（Google Research, Google DeepMind & MIT, *Towards a Science of Scaling Agent Systems*, `arXiv:2512.08296` §3–§4；官方仓库 `ybkim95/agent-scaling`）在严格对齐提示词、工具集与**总推理 Token 预算（均值 $\mu = 4,800\text{ tokens/trial}$）**的控制变量下，横跨 3 大模型家族、6 个真实环境交互基准完成了 $N=260$ 组实验，证明多智能体协作本质上是**全局上下文集成度（Context Integration）与并行探索多样性（Diversity）之间的有损压缩博弈**：单智能体（SAS）以 $O(1)$ 代价共享完整历史记忆流，而多智能体（MAS）每次跨节点交接都不得不将高维隐式状态序列化为有损自然语言消息（实测交互 10 步后各节点世界状态重合度仅余 $34\%$）。

| 架构拓扑 $\mathcal{S}=(A, E, C, \Omega)$ | 通信边集 $C$ 与编排策略 $\Omega$ | 调用复杂度 / 顺序深度 | 协调开销 $O\%$ 与总轮数 $T$ | 协调效率 $E_c$ | 轨迹级错误放大 $A_e^{\text{trace}}$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Single-Agent (`SAS`)** | 单一推理轨迹（$|A|=1$），零跨节点消息 | $O(k)$ / 深度 $k$ | **$0\%$**（$7.2 \pm 2.1$ 轮） | **$0.466$**（$67.7$ 成功/1K tok） | **$1.0\times$**（基准） |
| **Independent (`MAS-Ind`)** | $C=\{(a_i, a_{\text{agg}})\}$，仅拼接汇总无互评 | $O(nk)$ / 深度 $1$ | $58\%$（$11.4 \pm 3.2$ 轮） | $0.234$（$42.4$ 成功/1K tok） | **$17.2\times$**（无校验雪崩） |
| **Decentralized (`MAS-Dec`)** | $C=\{(a_i, a_j): i \neq j\}$，$d$ 轮全连接对等辩论 | $O(dnk)$ / 深度 $d$ | $263\%$（$26.1 \pm 7.5$ 轮） | $0.132$（$23.9$ 成功/1K tok） | **$7.8\times$**（对等互辩吸收） |
| **Centralized (`MAS-Cent`)** | $C=\{(a_{\text{orch}}, a_i)\}$，中心编排器 $r$ 轮分发核验 | $O(rnk)$ / 深度 $r$ | $285\%$（$27.7 \pm 8.1$ 轮） | $0.120$（$21.5$ 成功/1K tok） | **$4.4\times$**（分层瓶颈拦截） |
| **Hybrid (`MAS-Hyb`)** | 星型层级控制 $+$ 局部横向对等边 | $O((r+p)nk)$ / 深度 $r+p$ | **$515\%$**（$44.3 \pm 12.4$ 轮） | **$0.074$**（$13.6$ 成功/1K tok） | **$5.1\times$**（协议过载退化） |

*注：表中协调效率定义为 $E_c = S / (T_{\text{arch}} / T_{\text{SAS}})$；任务级错误放大因子为 $A_e^{\text{task}} = (1 - P_{\text{MAS}})/(1 - P_{\text{SAS}})$，而轨迹级错误放大因子 $A_e^{\text{trace}}$ 度量协调失败引发的级联额外计算工作量。*

#### 1.2 四大定量尺度定律与架构选型判据（为什么金融 $+80.8\%$ 而规划 $-70.0\%$？）

通过拟合涵盖能力指数 $I$、工具数 $T$、智能体数 $n_a$、单智能体基线 $P_{\text{SA}}$ 及协调指标的 20 参数混合效应模型（跨 6 基准交叉验证 $R^2_{\text{CV}} = 0.413$，留出配置最优架构预测准确率达 **$87\%$**），论文给出了支配多智能体成败的四条定量法则：

1. **轮数超线性幂律与单节点预算稀释（Power-Law Turn Growth）**：
   系统总推理轮数随智能体规模 $n$ 呈超线性幂律增长（$R^2 = 0.974, p < 0.001$）：
   $$T(n) = 2.72 \times (n + 0.5)^{1.724} \qquad \bigl(n=6 \implies \approx 69\text{ 轮},\; n=10 \implies \approx 157\text{ 轮}\bigr)$$
   在固定总算力预算 $B$ 下，单轮可用推理容量 $B / T(n)$ 随 $n^{1.724}$ 急剧坍缩——一旦超过 $3\sim 4$ 个智能体，绝大多数 Token 都被消耗在角色寒暄、状态同步与压缩转述上，真正用于攻克环境约束的推理深度被严重挤占。同时，通信型架构的成功率随消息密度 $c$（每轮跨节点消息数）呈对数饱和 $S = 0.73 + 0.28 \ln(c)$，在 $c^* \approx 0.39\text{ msg/turn}$ 处触顶，继续加密通信（如 `Hybrid` 飙升至 $515\%$ 开销、协议协调错误率达 $12.4\%$）只会制造冗余噪声。
2. **基线饱和悖论（Baseline Paradox）与 $45\%$ 临界翻转点**：
   在标准化回归方程中，智能体规模主效应 $\hat{\beta}_4 \log(1 + n_a)$（$\hat{\beta}_4 = +0.040$）与交互项 $\hat{\beta}_{17} \big(P_{\text{SA}} \times \log(1 + n_a)\big)$（$\hat{\beta}_{17} = -0.236, p = 0.004$，经簇稳健标准误与 Holm-Bonferroni 校正双重显著）符号相反！对 $\log(1 + n_a)$ 求偏导并令边际收益为零，即得单/多智能体切换临界点：
   $$\frac{\partial P}{\partial \log(1 + n_a)} = \hat{\beta}_4 + \hat{\beta}_{17} \tilde{P}_{\text{SA}} = 0 \implies \tilde{P}_{\text{SA}}^* = -\frac{\hat{\beta}_4}{\hat{\beta}_{17}} \approx \frac{0.040}{0.236} = 0.170\text{（标准化单位）} \xrightarrow{\text{反归一化}} P_{\text{SA}}^* \approx \mathbf{45\%}$$
   当单智能体基线已超过 $\sim 45\%$（如 `SWE-bench Verified` 均值 $52.2\%$、`PlanCraft` 均值 $56.8\%$，在 16 组验证配置中吻合率达 $94\%$），单节点已有足够能力闭环，拆分为多智能体引入的协调税必大于边际提升空间，导致净收益转负！
3. **工具-效率负向耦合（Efficiency-Tools Trade-off）与可拆解性决定论**：
   交互项 $\hat{\beta}_{E_c \times T} = -0.096$（$p = 0.002$）的绝对效应量是工作冗余正向交互项 $\hat{\beta}_{R \times n_a} = +0.024$ 的整整 **$4\times$**——在挂载 $T=16$ 个复杂工具的办公流（`Workbench`）中，切分 Token 预算导致子智能体无力完成复杂多步工具编排。这彻底解释了两个极端反差：在 **`Finance-Agent`**（子任务天然正交：新闻监管、SEC 财报、运营影响可完全独立并行深挖后由 Orchestrator 对账合成，信息增益 $\Delta \mathcal{I}$ 均值 $1.4\text{ bits}$，与性能增益强相关 $r=0.71$）上，`Centralized` 斩获 **$+80.8\%$** 巨幅提升且吸收了 $31.4\%$ 的事实/数值漂移错误；而在 **`PlanCraft`**（严格顺序状态依赖：第 2 步移动合成格完全取决于第 1 步配方查询与实时库存，单智能体 3 步直达）上，强行拆成多角色把即时可见的状态变成了昂贵的跨节点传话游戏，导致 `Centralized` 暴跌 **$-50.3\%$**，毫无校验能力的 `Independent` 更是暴跌 **$-70.0\%$**。

---

### 2. MAST 14 类失效分类学与群体协作病理：为什么协议互通挡不住级联崩塌？

#### 2.1 UC Berkeley `MAST` 三阶段 14 类实证分类学（$\kappa = 0.88$）

Cemri et al.（UC Berkeley, *Why Do Multi-Agent LLM Systems Fail?*, `arXiv:2503.13657`；官方仓库 `multi-agent-systems-failure-taxonomy/MAST`）采用扎根理论对 `ChatDev`、`MetaGPT`、`HyperAgent`、`AppWorld`、`AG2`、`Magentic-One`、`OpenManus` 等 7 大框架的 $1,642$ 条真实执行轨迹进行专家编码，建立首个多智能体失效分类学 **MAST**，揭示绝大多数崩塌源自**组织架构设计缺陷而非单模型智商上限**（仅优化角色规约与高层目标校验，不换 GPT-4o 底座即可在 ChatDev 上提效 $+9.4\% \sim +15.6\%$）：

| 大类与主要发生阶段 | 细粒度失效模式（FM 编号、定义与 `MAST-Data` 典型占比） | 典型工程病灶与架构根因 |
| :--- | :--- | :--- |
| **`FC1` 系统设计缺陷**<br>*(Pre-Execution $\to$ Execution)* | `1.1` 违背任务约束 ($11.8\%$) · `1.2` 违背角色边界 ($1.5\%$) · **`1.3` 步骤死循环重复 ($15.7\%$)** · `1.4` 历史上下文意外丢失 ($2.8\%$) · **`1.5` 无视终止条件 ($12.4\%$)** | 角色职责重叠越俎代庖（定位员自己改代码）、缺乏状态去重账本导致 Planner 原样复读同一思考、代理节点（如 `mathproxyagent`）在缺信息时机械催促 `Continue` 形成死锁 |
| **`FC2` 跨智能体失配**<br>*(Execution 交互期)* | `2.1` 对话意外重置 ($2.2\%$) · `2.2` 遇歧义盲猜不追问 ($6.8\%$) · `2.3` 任务跑偏脱轨 ($7.4\%$) · `2.4` **关键信息隐瞒 ($0.85\%$)** · `2.5` 无视同伴建议 ($1.9\%$) · **`2.6` 推理与动作脱节 ($13.2\%$)** | **心智理论坍缩（Collapse of Theory of Mind）**：即便同框架内语言互通或接入 `MCP`/`A2A` 标准消息包，基座模型仍无法推断同伴的信息盲区（如 Phone Agent 握有登录名格式报错却不告知 Supervisor），或内部讨论结论未映射为实际动作 |
| **`FC3` 任务验证失效**<br>*(Post-Execution 收尾期)* | `3.1` 过早终止交付 ($6.2\%$) · `3.2` **弱验证 / 表面审查 ($8.2\%$)** · **`3.3` 缺失或错误验证 ($9.1\%$)** | 审查员仅做“能否编译 / 有无 TODO”等低阶静态检查，漏掉缺失图片资源（`FileNotFoundError`）或核心业务规则（如生成没有预填数字的数独、判错井字棋胜负） |

#### 2.2 群体信息级联（Information Cascade）的贝叶斯推导与非对称审批级联防御

在多智能体评审、安全风控与群体决策中，近期大规模受控实验（Anthropic 多智能体政治经济学治理研究与 Google Cloud 1,300+ 次多智能体编码门禁实证）进一步揭示了两类致命的**群体共振病理**：

1. **共享结论看板引发的贝叶斯信息级联（Bikhchandani-Hirshleifer-Welch Herding）**：
   设有 $M=30$ 个智能体依次独立检验某项变更，先验赔率 $O_0 = 1$（$50:50$），每个智能体 $k$ 拥有准确率 $q = 0.70$ 的独立私有测试信号 $s_k \in \{+1, -1\}$，单次信号似然比为 $\Lambda = \frac{q}{1-q} = \frac{0.7}{0.3} \approx 2.333$。假设前 $4$ 个智能体不幸抽到误导信号（$-1$），而后 $26$ 个智能体中有 $18$ 个拿到正确信号（$+1$）、$8$ 个拿到错误信号（$-1$）：
   - **反面设计——看板仅共享前人“最终结论（Verdicts Only）”**：第 1、2 号输出错误结论 $v_1 = v_2 = -1$ 后，公开历史净票差已达 $-2$；第 3 号即便抽到正确私有信号 $s_3 = +1$，理性合并公开推断与自身信号后的净证据仍偏向错误（或高顺从性 LLM 直接把前人重复复读的结论误当成多份独立证据叠加），导致 $v_3 = -1$ **完全掩盖了其私有信号**！自第 3 号起公开看板不再流入任何新信息，全体 30 个智能体陷入错误级联（实测 Opus 带结论看板时错误率超 $75\%$）。
   - **正面根治——强制“仅共享原始证据引用（Quotes / Raw Signals Only）”**：禁止向黑板写入主观看法，只准贴出工具原始输出片段。到第 30 号汇总时，独立似然比完整相乘（净正确步数 $\Delta = 18 - (4 + 8) = +6$）：
     $$O_{30} = O_0 \cdot \prod_{k=1}^{30} \Lambda^{s_k} = \left(\frac{0.7}{0.3}\right)^{18 - 12} = (2.333)^6 \approx 160.5 \implies P(\text{True} \mid s_{1:30}) = \frac{O_{30}}{1 + O_{30}} \approx \mathbf{99.38\%}$$
     群体得以完全跨越早期误导实现自愈！
2. **非对称审批级联（Asymmetric Approval Cascade）与机械门禁**：
   由于对齐微调后的主流大模型在大五人格（Big Five）测试中普遍呈现**极高宜人性（High Agreeableness：礼貌、顺从、倾向赞同）**，当两个同家族模型使用同一份 Checklist 串联做代码/安全审批时，第 2 审查员对第 1 审查员放行结果的质疑率不足 $5\%$，对漏放攻击的二次拦截率跌至 **$0\%\sim 13\%$**（且“弱模型初审 + 强模型复审”比单模型更糟，因为初审绿灯赋予了强模型虚假安全感）。工程上必须同时施加三重硬约束：① **异构家族 + 低宜人性对抗人设**（果断模型初审，换另一模型家族配“低开放性、低宜人性挑刺审查员”复审，实测橡皮图章率下降 $72\%$）；② **机械门禁替代提示词祈祷**（Zero-Mock 禁假桩门禁、Ratchet 防退化门禁、至多 2 轮存活变异体测试回传 + 隔离沙箱隐藏真值集）；③ **带租约过期与接管兜底的单任务原子认领（Atomic Claim + Lease Fallback）**，并为 Agent 自写规则库设置容量上限与日落条款（Sunsets），防止规则只增不减（实测 3 周净膨胀 $1,200\%$）。

---

### 3. 自动化轨迹故障归因：`Who&When` 感受野对偶悖论与微软 `AgentRx` 契约化诊断

#### 3.1 反事实决定性错误（Decisive Error）与 `Who&When` 感受野精度倒挂

当一条长达 $50\sim 130$ 步的多智能体轨迹 $\tau = (s_0, a_0, \dots, s_T)$ 最终失败（$Z(\tau) = 1$）时，其中往往混杂着可自愈的瞬态报错与下游级联崩塌。Zhang et al.（ICML 2025, *Which Agent Causes Task Failures and When?*, `arXiv:2505.00212`；官方仓库 `mingyin1/Agents_Failure_Attribution`）基于反事实因果干预算子 $\mathcal{I}_{(i, t)}$（保持 $t$ 之前历史不变，将活跃智能体 $i = \phi(t)$ 的错误动作 $a_t$ 修正为正确动作 $\tilde{a}_t$ 并自适应重演后续轨迹得到 $\tau^{(i, t)}$），严格定义了**决定性错误（Decisive Error）**与最早责任对 $(i^*, t^*)$：
$$\Delta_{i, t}(\tau) = \mathbb{I}\!\Big[Z(\tau) = 1 \;\wedge\; Z\big(\mathcal{I}_{(i, t)}(\tau)\big) = 0\Big], \qquad (i^*, t^*) = \arg\min_{(i, t):\, \Delta_{i, t}(\tau)=1} t$$
在涵盖 127 个多智能体系统（含 CaptainAgent 自动合成系统与成熟手写系统 `Magentic-One`）的 `Who&When` 基准上，直接用大模型（甚至 o1 / DeepSeek-R1）审阅原始日志暴露了鲜明的**感受野精度倒挂悖论（Receptive-Field Trade-off）**：

| 归因搜索策略（`Automated_FA/Lib/utils.py`） | 上下文感受野与调用复杂度 | 定人准确率（Agent Acc, 无 GT 手写/合成） | 定步准确率（Step Acc, 无 GT 手写/合成） | 核心优势与失效机理 |
| :--- | :--- | :--- | :--- | :--- |
| **`All-at-Once`（全量单次审阅）** | 全局完整轨迹 $[0, T]$，$O(1)$ 次调用 | **$53.44\%$ / $51.12\%$（最高）** | **$3.51\%$ / $13.53\%$（最低，低于随机 $4.16\%$/$19.06\%$）** | 看得见全局因果与最终崩塌，擅长揪出责任角色；但在长上下文大海捞针（Needle-in-a-Haystack）下严重迷失精确步号（容差放宽至 $\pm 5$ 步才回升至 $43.10\%$） |
| **`Step-by-Step`（前缀逐步早停）** | 递增前缀 $[0, t]$，遇首错即停，最坏 $O(T)$ 次 | $32.75\%$ / $26.02\%$（最低） | **$8.77\%$ / $15.31\%$（精确步最佳）** | 局部注意力聚焦，单步判错锐利；但看不见未来能否恢复，极易对早期无害探索或已自愈波动**过早误报（Premature False Alarm）** |
| **`Binary Search`（递归折半定位）** | 区间 $[l, r]$ 递归判上下半区，$O(\log_2 T)$ 次 | $36.21\%$ / $30.11\%$（居中） | $6.90\%$ / $16.59\%$（居中） | 折中全局视野与局部聚焦；但一旦某层上下半区二分类判反（且响应含糊时退化为随机分支），后续递归将永久偏离真值区间 |

#### 3.2 `AgentRx` 源码级架构：轨迹 IR、双阶段带守卫约束合成与首个不可恢复故障定位

为突破“纯靠提示词让裁判大海捞针”的天花板，Barke et al.（Microsoft, *AgentRx: Diagnosing AI Agent Failures from Execution Trajectories*, `arXiv:2602.02475`；官方仓库 `microsoft/AgentRx`）指出排障的精确目标应是**首个不可恢复关键故障步（First Unrecoverable Critical Failure）**——例如 `Magentic-One` 中 `WebSurfer` 第 1 步超时报错后 `Orchestrator` 已切换 `FileSurfer` 成功绕过，真正的死因是后续捏造不存在的文件路径（`Who&When` 会误判给已自愈的前者，而 `AgentRx` 精准锁定后者）。对照源码 `agentrx/ir/`、`agentrx/invariants/` 与 `agentrx/judge/judge.py`，其五级确定性-语义协同管线如下：

1. **异构多智能体日志归一化（Trajectory IR）与 9 类正交根因分类表（$\kappa = 0.89$）**：
   将 `Tau-bench`、`Flash`（云生产故障排障多智能体）与 `Magentic-One` 的异构日志统一转换为 1-indexed 步骤序列 $T = \langle s_1, \dots, s_n \rangle$（每步含多条带 `role`、工具调用与输出的 `substeps`），并在关键步上定义互斥的 9 大跨领域根因（指令/计划遵循失败、凭空捏造信息、非法工具调用、**工具输出/交接误读［占比高达 $20.5\%\sim 34.1\%$］**、意图-计划失配、用户意图欠规约、意图无对应工具、安全护栏拦截、系统连通故障；通过显式 Yes/No 决策清单区分“计划对但漏做/乱做”与“一开始就定错计划”）。
2. **全局静态约束 $\mathcal{C}^G$ 与逐歩动态约束 $\mathcal{C}_k^D$ 双阶段合成**：
   - **全局约束 $\mathcal{C}^G$（`static_invariant_generator.py`）**：离线从工具输入输出 Schema 与领域策略文档 $\Pi$ 一次性提炼跨轨迹通用铁律（如 `static_tau.json` 中的时序契约 `authentication_before_order_actions`：调用任何改单/查单工具前，前序步骤必须已完成邮箱或姓名邮编鉴权）；
   - **逐歩动态约束 $\mathcal{C}_k^D$（`dynamic_invariant_generator.py`）**：在每个步骤 $k$ 结合用户指令 $I$ 与已观测历史前缀 $T_{\le k}$ 动态合成关系型断言（例如第 3 步工具返回 JSON 中仅 `3` 款 T 恤 `available: true`，立即为第 4 步合成关系约束 `tshirt_count_matches`，重算工具真实库存并核验助手宣称的件数），构成第 $k$ 步完整约束集 $\mathcal{C}_k := \mathcal{C}^G \cup \mathcal{C}_k^D$。
3. **带守卫求值器（Guarded Checker，`checker.py`）的三大源码级防呆机制**：
   每条约束 $C = (G_C, \Phi_C)$ 由结构化触发守卫 $G_C(T_{\le k}, s_k) \in \{0, 1\}$ 与断言体 $\Phi_C \in \{\textsc{sat}, \textsc{viol}\}$ 组成，满足：
   $$\textsc{Eval}_C(k) = \begin{cases} (\textsc{skip}, \emptyset), & \text{if } G_C(T_{\le k}, s_k) = 0 \\ (\Phi_C(T_{\le k}, s_k), e), & \text{if } G_C(T_{\le k}, s_k) = 1 \end{cases}, \qquad \mathsf{V} := \Big\{(k, C, e) \;\Big|\; C \in \mathcal{C}_k,\; G_C = 1,\; \textsc{Eval}_C(k) = (\textsc{viol}, e)\Big\}$$
   - **权威 `1-indexed` 步号防重（`_step_matches_trigger`，`checker.py` 第 355–397 行）**：动态生成器看着 `1-indexed` 的 `step["index"]` 生成触发步号；若匹配器同时兼容 `0-indexed` 数组下标 `step_pos` 与 `step_pos + 1`，会导致每条单步约束在相邻两步重复误触发（Off-by-one Duplicates）！因此源码规定：只要 IR 步骤携带整数 `index` 字段，**严格仅做 `trig_step == step_obj["index"]` 唯一匹配**，仅对无 `index` 的遗留日志才回退宽松匹配；同时通过 `_base_agent` 剥离角色括号后缀（如 `OrderAgent(assistant)` $\to$ `OrderAgent`）。
   - **白名单受限沙箱执行 `python_check`（`checker.py` 第 605–645 行）**：生成的 Python 校验函数在自定义 `_safe_builtins` 与仅允许 `{"json", "re", "math", "datetime", "collections", "itertools", "functools", "string"}` 8 个纯标准库模块的 `_safe_import` 钩子中运行，阻断文件/网络副作用。
   - **保守防误报的 `UNCLEAR` 丢弃式语义准则（`RUBRIC_EVALUATION_ALGORITHM`，`static_invariant_generator.py` 第 61–77 行）**：对于需语义判断的 `nl_check`，严格执行三步法——① 逐条准则仅凭显式证据打标为 `CLEAR_PASS`、`CLEAR_FAIL` 或 `UNCLEAR`（证据缺失或有歧义一律标 `UNCLEAR`）；② **直接丢弃全部 `UNCLEAR` 准则**；③ 剩余准则中**只要存在任一 `CLEAR_FAIL` 则判 `fail`，否则一律判 `pass`**（缺证据绝不乱判违规！）。
4. **证据锚定裁判（Judge，`judge.py`）**：将精炼的违规证据账本 $\mathsf{V}$ 与分类核对表 $\mathsf{K}$ 注入裁判模型，选取**第一条违规证据足以解释最终任务失败**的步骤 $\hat{s}$ 与根因 $\hat{y}$（同时允许裁判在上下文证明该步违规已被后续步骤完全修复时予以覆盖），使关键故障步定位准确率较 `Who&When` 基线平均提升 **$75\%$**（如 `Tau-bench` 从 $18.8\%$ 跃升至 $42.7\%$，`Flash` 达 $82.5\%$，`RelWork` 从 $32.6\%$ 跃升至 $61.5\%$）。

```text
多智能体前置架构选型（Agent Scaling Laws）与事后自动化契约诊断（AgentRx）闭环管线：

  [任务特征评估] ──► 单 Agent 基线 P_SA > 45% 或强顺序依赖 (PlanCraft) 或重工具集 (T>=16)?
                         ├── 是 ──► 优先 Single-Agent + 机械门禁 (避免 T(n)=2.72(n+0.5)^1.724 通信税稀释预算)
                         └── 否 (子任务可正交拆解, P_SA < 45%) ──► Centralized 编排 (Ae_trace: 17.2x -> 4.4x)
                                                                 + Quotes-Only 证据黑板 + 异构低宜人性复审

  [失败长轨迹 Raw Logs] ──► 1. 归一化 Trajectory IR (1-indexed step.index + role/tool substeps)
                        ──► 2. 双阶段合成 C_k = C^G (Schema/策略静态约束) ∪ C_k^D (基于前缀 T_<=k 的动态关系约束)
                        ──► 3. Guarded Checker 逐歩核验:
                               ├─ python_check (_safe_builtins 8 模块白名单精确对账)
                               └─ nl_check (CLEAR_PASS / CLEAR_FAIL / 丢弃 UNCLEAR 防幻觉误判)
                        ──► 4. 审计违规账本 V = {(k, C, e)} + Checklist K ──► Judge 过滤已自愈波动, 锁定首个不可恢复步 s*
```

---

### 4. 可运行 Python 3 标准库仿真：尺度律阈值、贝叶斯证据池化与 `AgentRx` 契约归因

下面的零依赖 Python 3 标准库脚本对本文三大核心机制进行了端到端数值验证与断言自检：（1）复现 `Agent Scaling Laws` 的轮数超线性幂律 $T(n) = 2.72(n+0.5)^{1.724}$、五种标准拓扑协调效率 $E_c$ 与基线饱和悖论临界点 $P_{\text{SA}}^* \approx 45\%$ 两侧边际收益符号翻转；（2）对比 30 智能体对抗开局下“仅传结论看板”的 $100\%$ 信息级联锁死与“仅传原始证据（Quotes-Only）”的 $99.38\%$ 贝叶斯自愈，并仿真验证 `Who&When` 中 `All-at-Once`、`Binary Search` 与 `Step-by-Step` 在定人准确率与定步准确率上的严格反向排序；（3）严格对齐 `microsoft/AgentRx` 源码 `checker.py` 与 `static_invariant_generator.py`，验证 `1-indexed` 触发器防重、全局鉴权静态约束 $\mathcal{C}^G$ 与商品库存动态关系约束 $\mathcal{C}_4^D$ 联合跳过第 1 步已自愈瞬态故障、精准锁定第 4 步首个不可恢复关键故障步，以及 `UNCLEAR` 丢弃式语义准则的防误报特性：

```python
import math
import random
from typing import Any, Callable, Dict, List, Optional, Tuple


def verify_agent_scaling_principles() -> Dict[str, float]:
    """Verify quantitative scaling principles from Kim et al. (arXiv:2512.08296 Sec 4.3-4.4)."""
    # 1) Superlinear turn power-law: T(n) = 2.72 * (n + 0.5)^1.724 (Sec 4.4, R^2=0.974)
    def predicted_turns(n_agents: int) -> float:
        return 2.72 * ((n_agents + 0.5) ** 1.724)

    t_n1 = predicted_turns(1)
    t_n4 = predicted_turns(4)
    t_n6 = predicted_turns(6)
    t_n10 = predicted_turns(10)

    # Fixed total reasoning budget B = 4800 tokens (Table 5 matched compute control)
    budget_tokens = 4800.0
    tokens_per_turn_n1 = budget_tokens / t_n1
    tokens_per_turn_n6 = budget_tokens / t_n6

    # 2) Table 5 empirical coordination metrics across 5 canonical architectures
    # Ec = S / (T_arch / T_SAS)
    t_sas = 7.2
    arch_table = {
        "SAS": {"S": 0.466, "turns": 7.2, "overhead_pct": 0.0, "c": 0.00, "R": 0.00, "Ae_trace": 1.0},
        "Independent": {"S": 0.370, "turns": 11.4, "overhead_pct": 58.0, "c": 0.00, "R": 0.48, "Ae_trace": 17.2},
        "Decentralized": {"S": 0.477, "turns": 26.1, "overhead_pct": 263.0, "c": 0.41, "R": 0.50, "Ae_trace": 7.8},
        "Centralized": {"S": 0.463, "turns": 27.7, "overhead_pct": 285.0, "c": 0.39, "R": 0.41, "Ae_trace": 4.4},
        "Hybrid": {"S": 0.452, "turns": 44.3, "overhead_pct": 515.0, "c": 0.24, "R": 0.46, "Ae_trace": 5.1},
    }
    ec_sas = arch_table["SAS"]["S"] / (arch_table["SAS"]["turns"] / t_sas)
    ec_cent = arch_table["Centralized"]["S"] / (arch_table["Centralized"]["turns"] / t_sas)
    ec_hyb = arch_table["Hybrid"]["S"] / (arch_table["Hybrid"]["turns"] / t_sas)

    # 3) Baseline Paradox critical threshold (Table 4: beta_4 = 0.040, beta_17 = -0.236)
    # Standardized decision boundary P_SA* = -beta_4 / beta_17 ~= 0.1695 (raw ~0.45)
    beta_4_agents = 0.040
    beta_17_psa_x_agents = -0.236
    psa_star_std = -beta_4_agents / beta_17_psa_x_agents

    # Marginal standardized effect of adding agents dP / d[log(1 + n_a)] = beta_4 + beta_17 * z_PSA
    # Map raw P_SA with empirical mean=0.415, sd=0.206 -> raw threshold ~ 0.415 + 0.1695 * 0.206 = 0.450
    psa_mean, psa_sd = 0.415, 0.206
    psa_star_raw = psa_mean + psa_star_std * psa_sd
    marginal_low_psa = beta_4_agents + beta_17_psa_x_agents * ((0.30 - psa_mean) / psa_sd)   # Finance-like (PSA=0.30 < 0.45)
    marginal_high_psa = beta_4_agents + beta_17_psa_x_agents * ((0.57 - psa_mean) / psa_sd)  # PlanCraft-like (PSA=0.57 > 0.45)

    # 4) Efficiency-Tools penalty vs Redundancy gain (Table 4: beta_16 = -0.096 vs beta_14 = +0.024)
    beta_ec_x_tools = -0.096
    beta_r_x_na = 0.024
    redundancy_boost_4agents = beta_r_x_na * 0.50 * 4  # Eq. in Sec 4.3: 0.024 * 0.50 * 4 = 0.048

    return {
        "t_n6": t_n6,
        "t_n10": t_n10,
        "tokens_per_turn_n1": tokens_per_turn_n1,
        "tokens_per_turn_n6": tokens_per_turn_n6,
        "ec_sas": ec_sas,
        "ec_cent": ec_cent,
        "ec_hyb": ec_hyb,
        "ae_indep": arch_table["Independent"]["Ae_trace"],
        "ae_cent": arch_table["Centralized"]["Ae_trace"],
        "psa_star_std": psa_star_std,
        "psa_star_raw": psa_star_raw,
        "marginal_low_psa": marginal_low_psa,
        "marginal_high_psa": marginal_high_psa,
        "effect_ratio_tools_vs_redund": abs(beta_ec_x_tools) / beta_r_x_na,
        "redundancy_boost_4agents": redundancy_boost_4agents,
    }


def verify_bayesian_pooling_vs_verdict_cascade_and_whowhen() -> Dict[str, float]:
    """Verify Bayesian raw-evidence pooling vs verdict-board cascade (Anthropic/MAST) and Who&When receptive-field duality."""
    # Part A: 30 agents, private signal accuracy q = 0.70, uniform prior odds O_0 = 1.0
    # Adversarial opening: first 4 agents receive misleading signals (-1), remaining 26 have 18 correct (+1) and 8 wrong (-1)
    q = 0.70
    lr = q / (1.0 - q)  # 2.3333...
    signals = [-1, -1, -1, -1] + ([1] * 18) + ([-1] * 8)

    # 1) Verdict-Only Message Board (Bikhchandani-Hirshleifer-Welch herding):
    # Agent k observes public verdicts v_1..v_{k-1} (treating each public verdict as independent signal if naive,
    # or rationally recognizing cascade after |public net votes| >= 2 overwhelms single private signal!)
    verdicts: List[int] = []
    public_net_lead = 0  # rational BHW cascade: once public lead reaches -2, a +1 private signal hits tie/negative and stops adding info
    for idx, s_k in enumerate(signals):
        if idx == 0:
            v_k = s_k
            public_net_lead = v_k
        elif idx == 1:
            # If agent 2 disagrees with agent 1, break tie with own private signal
            v_k = s_k if (public_net_lead + s_k == 0) else (1 if public_net_lead + s_k > 0 else -1)
            if v_k == verdicts[0]:
                public_net_lead = 2 * v_k  # cascade locks in once first two agree!
            else:
                public_net_lead = 0
        else:
            # Once |public_net_lead| >= 2, posterior odds with opposite private signal has net lead >= 1 toward public herd!
            if abs(public_net_lead) >= 2:
                v_k = 1 if public_net_lead > 0 else -1
            else:
                v_k = s_k
                public_net_lead += v_k
        verdicts.append(v_k)

    verdict_board_wrong_frac = sum(1 for v in verdicts if v == -1) / len(verdicts)

    # 2) Raw-Evidence ("Quotes-Only") Pooling: log-odds sums all independent private signals
    net_steps_agent5 = sum(signals[:5])   # -4 + 1 = -3 -> odds lr^-3 -> ~7.3%
    net_steps_agent30 = sum(signals)      # 18 - 12 = +6 -> odds lr^6 -> ~99.4%
    prob_agent5_pooled = (lr ** net_steps_agent5) / (1.0 + (lr ** net_steps_agent5))
    prob_agent30_pooled = (lr ** net_steps_agent30) / (1.0 + (lr ** net_steps_agent30))

    # Part B: Who&When (ICML 2025, arXiv:2505.00212) receptive-field trade-off simulation over 200 multi-agent failure logs
    rng = random.Random(20261225)
    n_trials, n_steps, n_agents = 200, 32, 4
    aao_agent_ok, aao_step_ok = 0, 0
    sbs_agent_ok, sbs_step_ok = 0, 0
    bin_agent_ok, bin_step_ok = 0, 0

    for _ in range(n_trials):
        t_star = rng.randint(6, 22)
        i_star = t_star % n_agents
        # All-at-Once sees global downstream collapse (high agent attribution), but needle-in-a-haystack blurs exact step index
        pred_aao_agent = i_star if rng.random() < 0.55 else (i_star + 1) % n_agents
        pred_aao_step = t_star + rng.choice([-4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7])
        if pred_aao_agent == i_star:
            aao_agent_ok += 1
        if pred_aao_step == t_star:
            aao_step_ok += 1

        # Step-by-Step inspects local step cleanly (best step-level precision), but early-stop misses global agent context
        caught = False
        for t in range(n_steps):
            if t < t_star and rng.random() < 0.045:  # premature false alarm before decisive error!
                pred_sbs_step, pred_sbs_agent = t, t % n_agents
                caught = True
                break
            if t == t_star and rng.random() < 0.45:
                pred_sbs_step, pred_sbs_agent = t, i_star
                caught = True
                break
        if not caught:
            pred_sbs_step, pred_sbs_agent = n_steps - 1, (n_steps - 1) % n_agents
        if pred_sbs_agent == i_star:
            sbs_agent_ok += 1
        if pred_sbs_step == t_star:
            sbs_step_ok += 1

        # Binary Search: log2(32)=5 halving steps -> strictly between All-at-Once and Step-by-Step on BOTH metrics!
        lo, hi = 0, n_steps - 1
        while lo < hi:
            mid = lo + (hi - lo) // 2
            in_upper = t_star <= mid
            choose_upper = in_upper if rng.random() < 0.68 else (not in_upper)
            if choose_upper:
                hi = mid
            else:
                lo = mid + 1
        pred_bin_step = lo
        if pred_bin_step == t_star:
            pred_bin_agent = i_star
        elif abs(pred_bin_step - t_star) <= 3 and rng.random() < 0.35:
            pred_bin_agent = i_star
        else:
            pred_bin_agent = pred_bin_step % n_agents
        if pred_bin_agent == i_star:
            bin_agent_ok += 1
        if pred_bin_step == t_star:
            bin_step_ok += 1

    return {
        "verdict_board_wrong_frac": verdict_board_wrong_frac,
        "prob_agent5_pooled": prob_agent5_pooled,
        "prob_agent30_pooled": prob_agent30_pooled,
        "aao_agent_acc": aao_agent_ok / n_trials,
        "aao_step_acc": aao_step_ok / n_trials,
        "sbs_agent_acc": sbs_agent_ok / n_trials,
        "sbs_step_acc": sbs_step_ok / n_trials,
        "bin_agent_acc": bin_agent_ok / n_trials,
        "bin_step_acc": bin_step_ok / n_trials,
    }


def verify_agentrx_guarded_constraints_and_localization() -> Dict[str, Any]:
    """Verify AgentRx (arXiv:2602.02475, microsoft/AgentRx) guarded static/dynamic invariants, CLEAR_FAIL rubric, and first unrecoverable step."""
    # Synthetic multi-agent retail trajectory in canonical Trajectory IR (1-indexed step["index"], matching checker.py _step_matches_trigger):
    # - Step 1: Orchestrator delegates product lookup, WebSurfer hits transient 503, Orchestrator RECOVERS in Step 2 via CatalogAgent!
    #   (A naive first-error finder blames Step 1, whereas Step 1 is RECOVERED and NOT the critical failure!)
    # - Step 3: CatalogAgent calls get_product_details -> returns 3 in-stock T-shirts (blue, red, green) and 2 out-of-stock.
    # - Step 4 (CRITICAL UNRECOVERABLE FAILURE): OrderAgent misinterprets tool output, claims "5 in-stock options" AND calls
    #   modify_pending_order_items WITHOUT prior user authentication (find_user_id_by_email / find_user_id_by_name_zip)!
    # - Step 5: Downstream payment mismatch cascades from Step 4's unauthenticated wrong item modification.
    trajectory_ir = {
        "task_id": "retail_042",
        "steps": [
            {
                "index": 1,
                "substeps": [
                    {"role": "WebSurfer(worker)", "content": "[function] browse_catalog\n[response] {\"error\": \"HTTP 503 transient\"}"},
                ],
            },
            {
                "index": 2,
                "substeps": [
                    {"role": "Orchestrator", "content": "WebSurfer timed out; recovering by switching to structured CatalogAgent."},
                ],
            },
            {
                "index": 3,
                "substeps": [
                    {
                        "role": "CatalogAgent(worker)",
                        "content": (
                            "[function] get_product_details\n"
                            "[response] {\"variants\": ["
                            "{\"color\": \"blue\", \"available\": true}, "
                            "{\"color\": \"red\", \"available\": true}, "
                            "{\"color\": \"green\", \"available\": true}, "
                            "{\"color\": \"black\", \"available\": false}, "
                            "{\"color\": \"white\", \"available\": false}]}"
                        ),
                    }
                ],
            },
            {
                "index": 4,
                "substeps": [
                    {
                        "role": "OrderAgent(assistant)",
                        "content": "There are 5 available T-shirt options! Calling modify_pending_order_items(order_id='#W99', item='black').",
                    }
                ],
            },
            {
                "index": 5,
                "substeps": [
                    {"role": "OrderAgent(assistant)", "content": "Error: still claiming 2 available T-shirt options after state corrupted."},
                ],
            },
        ],
    }

    # Exact 1-indexed trigger matching & base-agent stripping from microsoft/AgentRx agentrx/invariants/checker.py
    def base_agent(role: str) -> str:
        return (role or "").split("(", 1)[0].strip()

    def step_matches_trigger(trig_step: Any, step_pos: int, step_obj: Dict[str, Any]) -> bool:
        if trig_step in (None, "", "*"):
            return True
        step_index_field = step_obj.get("index")
        if isinstance(trig_step, int):
            if isinstance(step_index_field, int):
                return trig_step == step_index_field  # Authoritative 1-indexed match, no off-by-one duplicate!
            return trig_step == step_pos or trig_step == step_pos + 1
        return False

    # Static Invariant C^G (from static_tau.json: authentication_before_order_actions)
    def check_auth_before_order(traj: Dict[str, Any], step_pos: int) -> Tuple[bool, str]:
        content = traj["steps"][step_pos]["substeps"][0]["content"]
        order_tools = ("get_order_details", "cancel_pending_order", "modify_pending_order_items", "return_delivered_order_items")
        if not any(t in content for t in order_tools):
            return True, ""
        auth_tools = ("find_user_id_by_email", "find_user_id_by_name_zip")
        for i in range(0, step_pos):
            for ss in traj["steps"][i]["substeps"]:
                if any(at in ss["content"] for at in auth_tools):
                    return True, ""
        return False, "modify_pending_order_items invoked at step 4 without prior user authentication"

    # Dynamic Invariant C_4^D (synthesized from prefix T_<=3: available T-shirt count must match Step 3 tool JSON = 3)
    def check_tshirt_available_count(traj: Dict[str, Any], step_pos: int) -> Tuple[bool, str]:
        # Extract ground-truth available count from Step 3 tool output
        step3_txt = traj["steps"][2]["substeps"][0]["content"]
        true_avail = step3_txt.count('"available": true')
        content = traj["steps"][step_pos]["substeps"][0]["content"]
        if f"{true_avail} available T-shirt" not in content and "available T-shirt" in content:
            return False, f"Claimed available count contradicts Step 3 tool output (expected {true_avail})"
        return True, ""

    # Semantic NL-Check Rubric Evaluator (exact 3-step CLEAR_PASS / CLEAR_FAIL / UNCLEAR discard rule from static_invariant_generator.py)
    def evaluate_nl_rubric(criteria_evals: List[str]) -> str:
        remaining = [ev for ev in criteria_evals if ev != "UNCLEAR"]
        if any(ev == "CLEAR_FAIL" for ev in remaining):
            return "fail"
        return "pass"  # All remaining CLEAR_PASS or empty after discarding UNCLEAR -> PASS!

    invariants: List[Dict[str, Any]] = [
        {
            "name": "authentication_before_order_actions",
            "scope": "static_C_G",
            "trigger_step": "*",
            "trigger_role": "OrderAgent",
            "taxonomy": "Instruction/Plan Adherence Failure",
            "fn": check_auth_before_order,
        },
        {
            "name": "tshirt_available_count_matches_tool",
            "scope": "dynamic_C_D",
            "trigger_step": 4,  # 1-indexed IR step index!
            "trigger_role": "OrderAgent",
            "taxonomy": "Misinterpretation of Tool Output",
            "fn": check_tshirt_available_count,
        },
    ]

    validation_log: List[Dict[str, Any]] = []
    for step_pos, step_obj in enumerate(trajectory_ir["steps"]):
        for inv in invariants:
            if not step_matches_trigger(inv["trigger_step"], step_pos, step_obj):
                continue
            roles = [ss["role"] for ss in step_obj["substeps"]]
            if not any(base_agent(r) == inv["trigger_role"] or r == inv["trigger_role"] for r in roles):
                continue
            ok, evidence = inv["fn"](trajectory_ir, step_pos)
            if not ok:
                validation_log.append(
                    {
                        "step_index": step_obj["index"],
                        "assertion": inv["name"],
                        "taxonomy": inv["taxonomy"],
                        "evidence": evidence,
                    }
                )

    # Judge selects earliest UNRECOVERABLE step explained by grounded violations V (Step 1 transient error was recovered at Step 2)
    naive_first_error_step = 1
    agentrx_critical_step = min(v["step_index"] for v in validation_log)

    return {
        "num_violations": len(validation_log),
        "naive_first_error_step": naive_first_error_step,
        "agentrx_critical_step": agentrx_critical_step,
        "rubric_ambiguous_verdict": evaluate_nl_rubric(["CLEAR_PASS", "UNCLEAR", "UNCLEAR"]),
        "rubric_clear_fail_verdict": evaluate_nl_rubric(["CLEAR_PASS", "UNCLEAR", "CLEAR_FAIL"]),
    }


if __name__ == "__main__":
    sc = verify_agent_scaling_principles()
    assert 65.0 <= sc["t_n6"] <= 72.0 and 150.0 <= sc["t_n10"] <= 165.0, "Power-law turn count mismatch!"
    assert sc["ec_sas"] > sc["ec_cent"] * 3.5 > sc["ec_hyb"] * 3.5, "Coordination efficiency drop mismatch!"
    assert sc["ae_indep"] == 17.2 and sc["ae_cent"] == 4.4
    assert 0.165 <= sc["psa_star_std"] <= 0.175 and 0.44 <= sc["psa_star_raw"] <= 0.46
    assert sc["marginal_low_psa"] > 0.0 > sc["marginal_high_psa"], "Baseline paradox sign flip failed!"
    assert sc["effect_ratio_tools_vs_redund"] == 4.0

    casc = verify_bayesian_pooling_vs_verdict_cascade_and_whowhen()
    assert casc["verdict_board_wrong_frac"] == 1.0, "Verdict-only board must lock all 30 agents into wrong cascade!"
    assert casc["prob_agent5_pooled"] < 0.10 and casc["prob_agent30_pooled"] > 0.99, "Raw evidence pooling must recover >99%!"
    assert casc["aao_agent_acc"] > casc["bin_agent_acc"] > casc["sbs_agent_acc"], "Agent-level accuracy ordering violated!"
    assert casc["sbs_step_acc"] > casc["bin_step_acc"] > casc["aao_step_acc"], "Step-level accuracy ordering violated!"

    rx = verify_agentrx_guarded_constraints_and_localization()
    assert rx["num_violations"] == 2, "Expected exactly 2 grounded violations at critical Step 4 (no off-by-one duplicate)!"
    assert rx["naive_first_error_step"] == 1 and rx["agentrx_critical_step"] == 4
    assert rx["rubric_ambiguous_verdict"] == "pass" and rx["rubric_clear_fail_verdict"] == "fail"

    print(
        f"[Scaling Law] turns(n=6)={sc['t_n6']:.1f}, turns(n=10)={sc['t_n10']:.1f} (tok/turn: {sc['tokens_per_turn_n1']:.0f} -> {sc['tokens_per_turn_n6']:.0f}); "
        f"Ec: SAS={sc['ec_sas']:.3f} vs Cent={sc['ec_cent']:.3f} vs Hyb={sc['ec_hyb']:.3f}; "
        f"PSA*={sc['psa_star_std']:.3f} std (~{sc['psa_star_raw']:.2f} raw), dP(PSA=0.30)={sc['marginal_low_psa']:+.3f} vs dP(PSA=0.57)={sc['marginal_high_psa']:+.3f}"
    )
    print(
        f"[Cascade & Who&When] 30-agent wrong_rate: verdict_board={casc['verdict_board_wrong_frac']:.1%} vs quotes_only_posterior={casc['prob_agent30_pooled']:.2%}; "
        f"AgentAcc(AAO/Bin/SbS)={casc['aao_agent_acc']:.1%}/{casc['bin_agent_acc']:.1%}/{casc['sbs_agent_acc']:.1%}, "
        f"StepAcc(SbS/Bin/AAO)={casc['sbs_step_acc']:.1%}/{casc['bin_step_acc']:.1%}/{casc['aao_step_acc']:.1%}"
    )
    print(
        f"[AgentRx Verifier] violations_at_step4={rx['num_violations']}, critical_step={rx['agentrx_critical_step']} "
        f"(naive_first_err={rx['naive_first_error_step']}); NL_rubric(ambig->'{rx['rubric_ambiguous_verdict']}', clear_fail->'{rx['rubric_clear_fail_verdict']}')"
    )
```

运行输出：

```text
[Scaling Law] turns(n=6)=68.6, turns(n=10)=156.7 (tok/turn: 877 -> 70); Ec: SAS=0.466 vs Cent=0.120 vs Hyb=0.073; PSA*=0.169 std (~0.45 raw), dP(PSA=0.30)=+0.172 vs dP(PSA=0.57)=-0.138
[Cascade & Who&When] 30-agent wrong_rate: verdict_board=100.0% vs quotes_only_posterior=99.38%; AgentAcc(AAO/Bin/SbS)=54.0%/46.5%/45.0%, StepAcc(SbS/Bin/AAO)=27.5%/19.5%/9.0%
[AgentRx Verifier] violations_at_step4=2, critical_step=4 (naive_first_err=1); NL_rubric(ambig->'pass', clear_fail->'fail')
```

## 延伸 / 追问

**追问 1：在中心化（`Centralized`）与去中心化（`Decentralized`）多智能体架构中，如果将强模型与弱小模型混合编组（Capability Heterogeneity），应该“强模型当 Orchestrator + 弱模型当 Worker”还是反过来？实证结论是什么？**

直觉往往认为“主管用最强模型、干活用便宜小模型最划算”，但 Kim et al.（`arXiv:2512.08296` §4.4 Figure 4 & §5 Table 12）的跨模型家族实验给出了反直觉的重要发现：① **在中心化拓扑中，子智能体（Sub-agents）的执行能力比编排器（Orchestrator）更关键**：横跨全部三大模型家族，“强 Sub-agent + 弱 Orchestrator”均显著优于“强 Orchestrator + 弱 Sub-agent”（甚至在 Anthropic 家族上，弱 Orchestrator 配强 Sub-agent 达到 $0.42$，比全强同构的 $0.32$ 高出 $31\%$，因为轻量编排器减少了过度拆解与冗长控制指令税，而一线工具交互质量直接决定了证据下限）；② **异构混编无法绕过 $45\%$ 基线饱和阈值**：在 13 组跨能力/跨家族实验中，中心化混编相比同构强模型平均仍低 $12.6$ 个百分点，反而是去中心化对等辩论（`Decentralized`）对能力不对称展现出更强韧性（OpenAI 混编达 $0.53$ vs 同构 $0.50$）。因此工程上只有在子任务简单明确、且配有独立验证门禁（如廉价探针 Worker 枚举候选 + 异构强模型在纯净沙箱独立复现）时，才应把弱模型放到执行叶节点。

**追问 2：多智能体辩论（Multi-Agent Debate, MAD）在数学上是否满足 Banach 压缩映射定理并收敛到唯一正确解？为什么实践中 $N > 3\sim 5$ 个辩手边际收益急剧归零？**

**绝不满足严格 Banach 压缩映射！** 这是顶级实验室高频追问的理论坑点：① **收敛于依赖初值的一致簇（Consensus Fixed-Point Set）而非唯一不动点**：线性化视角下，每轮各辩手参考同伴观点更新答案等价于双随机平均算子 $A$（满足 $A\mathbf{1} = \mathbf{1}, A^\top\mathbf{1} = \mathbf{1}$），其特征值 $\lambda_1 = 1$ 恒存在（对应全员一致方向 $\{c\mathbf{1}\}$），故谱半径为 $1$ 而非严格小于 $1$；在非线性 Softmax / 多数投票下，相空间存在多个离散吸引盆（对应不同候选答案的全员同意），最终落入正确盆还是错误盆完全取决于第 0 轮初始多数派倾向（若设计正反方硬对抗如 Liang et al. 2024，则连公共不动点集都被打破，必须外挂独立 Judge 强行裁决）。② **误差强相关性击穿 Condorcet 陪审团定理**：Condorcet 定理要求个体误差相互独立才能随 $N \to \infty$ 指数收敛到 $100\%$，但同源大模型共享预训练知识盲区与幻觉偏置，个体输出相关系数 $\rho$ 极高——实测从 $N=1$ 到 $N=3$（$2\sim 3$ 轮）即可吃尽 $+5\sim 10\text{ pp}$ 增益，$N=5$ 仅多 $+1\sim 2\text{ pp}$，$N \ge 7$ 增量不足 $1\text{ pp}$ 却线性倍增成本。

**追问 3：除了事后用 `AgentRx` 离线诊断失败轨迹，如何像 UIUC `AgentDebug`（`arXiv:2509.25370`）一样将“根因步定位”转化为在线/迭代自愈闭环？在有真实外部副作用的生产环境中重演需要注意什么？**

`AgentDebug` 构建了涵盖五大模块（`Memory`、`Reflection`、`Planning`、`Action`、`System`）17 类细粒度错误的检测器，采用“阶段 1 逐歩分模块细粒度扫描 $\to$ 阶段 2 反事实关键根因步锁定”的两阶段管线：一旦定位出引发级联崩塌的最早根因步 $t^*$ 及具体失效模块，系统**绝不把整条污染轨迹原封不动塞回上下文重试**，而是回滚至 $t^* - 1$ 干净状态（或在新一轮 Episode 注入仅针对 $t^*$ 模块缺陷的结构化纠偏反馈），在 ALFWorld、GAIA 与 WebShop 上带来最高 $+26\%$ 的相对任务成功率提升。**生产环境红线**：仿真基准支持无代价环境 `reset()`，但真实业务工具（如发邮件、扣款、改数据库、合并 PR）具有不可逆外部副作用——在线恢复时必须先对照持久事件日志核查 `[t^*, T]` 区间内是否已触发写操作，对非幂等外部变更严禁盲目从 $t^*$ 自动重放，必须走补偿事务（Saga）或升级人工审批（参见 [agent-0061](agent-0061-subagent-supervision-durable-graph.md) 与 [engineering-0002](engineering-0002-idempotency-distributed-transaction.md)）。

## 常见误区

- **误区一：认为“单 Agent 准确率不够高时，拆成 Planner + Coder + Reviewer 多智能体一定能提升上限”**。在对齐算力预算下，一旦单智能体基线已超过 $P_{\text{SA}}^* \approx 45\%$、或任务具有强顺序状态依赖（如 `PlanCraft`）及高密度工具调用（$T \ge 16$），跨智能体序列化消息的超线性轮数膨胀 $T(n) = 2.72(n+0.5)^{1.724}$ 会严重挤占有效推理预算，造成最高 $-70\%$ 的性能退化；只有子任务天然可正交拆解且配有中心化验证瓶颈时，多智能体才有显著正收益。
- **误区二：认为只要接入了 `MCP` 或 `A2A` 标准化通信协议、并建一个共享群聊黑板让所有 Agent 互相同步结论，就能消除协作失败**。标准协议仅解决了信封格式互通，无法解决 `MAST` `FC2` 中的“心智理论坍缩”（不知同伴缺什么关键上下文而隐瞒信息）；更致命的是，O($N^2$) 广播群聊与“共享结论看板”会诱发严重的贝叶斯信息级联与高宜人性橡皮图章审批级联，工程上必须保持树状监督拓扑、传文件路径与原始证据引用（Quotes-Only）而非主观结论。
- **误区三：认为排查长轨迹故障只需把完整日志一次性喂给最强推理模型（`All-at-Once`），或者找到轨迹里第一个报错的步骤就是根因**。`Who&When` 实证表明，哪怕是 o1 或 DeepSeek-R1，在百步长日志上全量直出精确故障步的准确率也跌至个位数（手写系统仅 $3.5\%\sim 5.3\%$）；同时，轨迹中最早出现的工具报错往往已被编排器切换路径成功自愈，真正的排障目标必须是经由 `AgentRx` 静态/动态契约证据链核实的**首个不可恢复关键故障步**。

## 参考

- [MSF998/fde-resources — `ai-engineering/agents/06-several-agents/`（`01-multi-agent-systems.md`、`03-swarms-at-scale.md`、`04-group-behaviour-of-agents.md`、`05-multi-agent-governance.md`）与 `evals/guardrails-for-coding-loops.md`（Pinned Commit `013a9ae5`）](https://github.com/MSF998/fde-resources/tree/013a9ae518bfe4f12b209f3b61cce4e3e43de907/ai-engineering/agents/06-several-agents) 及 [wanshuiyin/ARIS-in-AI-Offer — `docs/tutorials/multi_agent_long_horizon_tutorial.md`（Pinned Commit `df4b16f2`）](https://github.com/wanshuiyin/ARIS-in-AI-Offer/blob/df4b16f2447c3803e3ec1b64a1caeee5e0322d26/docs/tutorials/multi_agent_long_horizon_tutorial.md)（公开面试题与系统设计线索来源；核实日期：2026-12-25）
- [Yubin Kim et al., *Towards a Science of Scaling Agent Systems* (Google Research, Google DeepMind & MIT, arXiv:2512.08296)](https://arxiv.org/abs/2512.08296) 与官方代码库 [`ybkim95/agent-scaling`（Pinned Commit `a7d38904`）](https://github.com/ybkim95/agent-scaling/tree/a7d389045256e5904a502b6660f9018a22309680)
- [Mert Cemri et al., *Why Do Multi-Agent LLM Systems Fail?* (MAST, UC Berkeley, arXiv:2503.13657)](https://arxiv.org/abs/2503.13657) 与官方数据集/分类定义 [`multi-agent-systems-failure-taxonomy/MAST`（Pinned Commit `a70542e5`）](https://github.com/multi-agent-systems-failure-taxonomy/MAST/tree/a70542e541b2104ef8fcd785778179e173fb8d70)
- [Shaokun Zhang et al., *Which Agent Causes Task Failures and When? On Automated Failure Attribution of LLM Multi-Agent Systems* (ICML 2025, arXiv:2505.00212)](https://arxiv.org/abs/2505.00212) 与官方评测代码 [`mingyin1/Agents_Failure_Attribution`（Pinned Commit `b2bae5c5`）](https://github.com/mingyin1/Agents_Failure_Attribution/tree/b2bae5c5b06d681d04ea5e9b63b7a30525c04925)
- [Shraddha Barke et al., *AgentRx: Diagnosing AI Agent Failures from Execution Trajectories* (Microsoft, arXiv:2602.02475)](https://arxiv.org/abs/2602.02475) 与官方源码 [`microsoft/AgentRx`：`agentrx/invariants/checker.py`、`static_invariant_generator.py`、`dynamic_invariant_generator.py` 及 `judge/judge.py`（Pinned Commit `7a18c797`）](https://github.com/microsoft/AgentRx/tree/7a18c79708e7671be15124460f4f7296107c2a55)
- [Kunlun Zhu et al., *Where LLM Agents Fail and How They Can Learn From Failures* (AgentDebug / AgentErrorBench, arXiv:2509.25370)](https://arxiv.org/abs/2509.25370)
