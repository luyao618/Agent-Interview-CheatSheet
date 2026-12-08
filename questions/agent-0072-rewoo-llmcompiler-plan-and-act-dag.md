---
id: agent-0072
title: 解耦式与编译型 Agent 规划架构（ReWOO、LLMCompiler 与 Plan-and-Act）是如何通过证据占位符、流式 DAG 指令调度与接地合成计划突破 ReAct 串行冗余与长程失焦瓶颈的？
category: agent
tags: [rewoo, llmcompiler, plan-and-act, dag-scheduling, decoupled-planning]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开 AI Agent 系统设计与架构面试题库（rohitg00/ai-engineering-from-scratch 与 mindcarver/91ai 解耦与并行规划专题）扩展改编；ReWOO（arXiv:2305.18323）、LLMCompiler（ICML 2024, arXiv:2312.04511）、Plan-and-Act（ICML 2025, arXiv:2503.09572）及官方源码核实（见参考）
status: published
updated: 2026-12-09
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-09
    updated: 2026-12-09
---

## 问题

在多跳工具调用与跨页面长周期任务中，经典的交错式 `ReAct`（Thought–Action–Observation）循环面临三大工程瓶颈：（1）每次工具返回后都必须把系统提示词、Few-shot 示例及全部历史轨迹重新送入无状态 LLM API，导致输入 Token 随步数呈二次方膨胀；（2）本可并发执行的独立工具调用被迫串行排队，且受限于阻塞式规划延迟；（3）在 30~50 步网页/GUI 交互中，单一模型同时承担高层战略与海量底层 HTML 解析，极易中途失焦或因静态计划脱离真实环境而卡死。围绕从 **静态无观测解耦规划（ReWOO）$\to$ 编译器级流式 DAG 并发调度与动态重编译（LLMCompiler）$\to$ 长程接地合成计划训练与状态携带重规划（Plan-and-Act）** 的演进机制，请回答以下三个递进问题：

1. **ReWOO（Reasoning WithOut Observation）的二次方提示冗余消除与规划器蒸馏机制**：请推导 $k$ 步交错式 TAO 循环与 `ReWOO`（`Planner–Worker–Solver`）的输入 Token 复杂度解析式，说明 `#E_s` 证据变量占位符如何在不暴露运行时观测的前提下表达跨步数据依赖；为什么将参数化“可预见推理（Foreseeable Reasoning）”与非参数化工具返回彻底解耦后，能够把百亿/千亿大模型的规划能力高保真蒸馏卸载到 7B 级小模型上？其静态蓝图的失效边界在哪里？
2. **LLMCompiler 的流式 DAG 指令流水线、变量替换陷阱与加速比上下界**：`LLMCompiler` 如何借鉴现代编译器指令调度，通过 `Function Calling Planner`、`Task Fetching Unit`（TFU）与并发 `Executor` 协同工作？请结合源码剖析：（a）`StreamingGraphParser` 如何边生成 Token 边向异步队列发射任务以掩盖规划延迟，以及为何在替换 `$1`、`$10` 等依赖占位符时必须按任务 ID **严格逆序**遍历？（b）推导 $N$ 路并行负载下批处理与流式规划相对于 ReAct 的加速比模型 $\gamma$、理论上下界 $[\gamma_{\min}, \gamma_{\max}]$ 及 `join()` 动态重编译（`Finish` vs `Replan`）触发协议。
3. **Plan-and-Act 在长程动态环境中的接地合成数据管线与状态携带重规划**：面对 `WebArena` 等环境观测高度动态且缺乏人工规划标注的长程任务，为什么直接让教师 LLM 凭空看用户指令写训练计划会严重失配？`Plan-and-Act` 如何通过**反向工程接地计划生成（Grounded Plan Generation）**、解决 $1:8$ 样本失衡的**合成计划扩展**与**故障导向定向增强（Targeted Augmentation）**训练专用 Planner，并在运行时利用 `Executor` HTML 垃圾回收与**携带关键发现的动态重规划（State-Carrying Dynamic Replanning）**替代重型外部记忆模块？

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-09

**从 `ReAct` 走向 `ReWOO`、`LLMCompiler` 与 `Plan-and-Act` 的核心工程演进，本质是将“单线程交错即兴循环”重构为“高层依赖图编译 + 异步数据流并发调度 + 环境接地的状态演进重规划”：（1）Token 复杂度与参数专精上，交错式 TAO 在 $k$ 步内将静态上下文与示例重复计费 $k$ 次、历史轨迹累加 $\mathcal{O}(k^2)$ 次，而 `ReWOO` 用 `#E_s` 符号占位符将推理与观测剥离为仅 2 次 LLM 调用（`Planner` 产出带 `#E_s` 引用的蓝图 $\to$ 无 LLM 的 `Worker` 按序/并发回填证据 $\to$ `Solver` 审慎综合），将输入 Token 压降至关于 $k$ 的严格线性函数，并因训练 `Planner` 时零外部观测噪声干扰，顺畅实现 `175B -> 7B` 规划器微调卸载；（2）端到端延迟与条件分支上，`LLMCompiler` 引入类 CPU 指令流水的三段架构——`StreamingGraphParser` 按换行符实时解析流式输出的 `<idx>. tool(args)` 推入队列，`TaskFetchingUnit` 基于 `asyncio.Event` 就绪信号贪心派发所有前置依赖满足的任务并发执行，并按依赖编号逆序（如先换 `$10` 再换 `$1`）回填实参以防前缀误伤，最后由虚拟汇合节点 `join()` 裁决直接输出 `Finish` 或仅携带增量上下文触发 `Replan`，在工具耗时主导时逼近 $N\times$ 加速上界并规避静态计划卡死；（3）超长程动态环境落地上，针对通用模型不会做领域规划且缺乏训练数据的痛点，`Plan-and-Act` 先采集通过结果奖励模型（ORM）过滤的真实成功动作轨迹，让教师模型**逆向对齐反推**与底层动作显式绑定的接地高层计划，再经 $10\text{K}$ 计划扩增与验证集失败模式定向增广解决 `Planner:Executor = 1:8` 的数据饥渴；运行时 `Executor` 每步执行完即做 HTML 垃圾回收防窗口撑爆，而动态 `Replanner` 将页面新发现的实体状态直接写进下一步计划文本中，免除额外记忆组件即可稳健跑通数十步交互。**

在展开三大架构细节前，建议结合题库内已有相关题目建立完整坐标系：关于 `ReAct` 基础循环、长轨迹上下文膨胀治理与 `Loop vs Graph` 控制流光谱，请参阅 [agent-0025](agent-0025-react-pattern-working-principle.md)、[agent-0039](agent-0039-react-trajectory-context-cost.md) 与 [agent-0036](agent-0036-loop-vs-graph-engineering.md)；关于通用任务拆解原则、单轮原生并行 `Tool Calling` 的读写幂等保护以及用模型生成代码编排工具的 `Code Mode` 边界，请参阅 [agent-0013](agent-0013-task-decomposition.md)、[agent-0032](agent-0032-parallel-tool-calling.md) 与 [agent-0057](agent-0057-code-mode-tool-orchestration.md)；关于降低 Agent Token 消耗的全链路方法与离线搜索最优工作流图的 `ADAS / AFlow`，请参阅 [agent-0038](agent-0038-reduce-agent-token-cost.md) 与 [agent-0065](agent-0065-workflow-search-aflow-adas.md)。

---

### 1. ReWOO：剥离观测的二次方冗余消除与可预见推理蒸馏

#### 1.1 交错式 TAO 与 Plan-Work-Solve 的输入 Token 解析对比

在无状态商业模型服务（或跨轮 KV Cache 因工具等待超时失效的场景）下，假设系统提示词为 $C$、Few-shot 示例集为 $\bm{S}$、用户问题为 $Q$，记序列 $p$ 的词元长度为 $\Theta(p)$。在经典的 $k$ 步交错式 **TAO（ReAct）** 范式中，第 $j$ 步生成的 $(T_j, A_j)$ 及环境返回的观测 $O_j$ 会不断追加并被后续每一步重复读取（Xu et al., `arXiv:2305.18323` Eq. 1）：
$$\texttt{\#Token}_{I}^{\texttt{TAO}} = \Theta(C + \bm{S} + Q) + \sum_{j=1}^{k-1} \Theta\!\left(C + \bm{S} + Q + \sum_{t=1}^{j}(T_t + A_t + O_t)\right) = k\big[\Theta(Q) + \Theta(C) + \Theta(\bm{S})\big] + \sum_{j=1}^{k-1} (k - j)\Theta(T_j + A_j + O_j)$$
可以看到：通常体积庞大的系统提示与示例 $\Theta(C + \bm{S})$ 被无意义地重复计费了 $k$ 次，而中间轨迹与冗长工具观测则随步数呈 **$\mathcal{O}(k^2)$ 二次方累积**！

相比之下，**ReWOO**（对应官方仓库 `billxbf/ReWOO/algos/PWS.py`）将系统彻底拆分为 **`Planner -> Worker -> Solver`** 三段流水线：
1. **`Planner`（单次蓝图生成）**：仅看问题 $Q$，利用**可预见推理（Foreseeable Reasoning）**一次性输出连续二元组序列 $\{(P_1, \texttt{\#E1}), \dots, (P_k, \texttt{\#Ek})\}$，其中后续步骤的指令可直接引用前置证据符号（如 `#E2 = Search[capital of #E1]`，构建静态隐式 DAG）；
2. **`Worker`（零主模型开销执行）**：解析器按拓扑序执行工具调用，用正则 `r"#E\d+"` 将实参中的 `#E_s` 替换为前序 `worker_evidences["#Es"]` 的真实返回字符串，全程无需唤醒主推理 LLM；
3. **`Solver`（单次审慎综合）**：将问题 $Q$ 与配对好的 $\sum_{j=1}^k (P_j + E_j)$ 一次性喂给求解器（显式提示 *“use the provided plans and evidence with caution”*，以便在个别工具返回空值或超时时靠模型内生知识优雅降级）。

由此，`ReWOO` 的总输入词元严格收敛为关于 $k$ 的一次线性函数（`arXiv:2305.18323` Eq. 2）：
$$\texttt{\#Token}_{I}^{\texttt{ReWOO}} = \Theta(C_{\text{planner}} + \bm{S} + Q) + \Theta\!\left(C_{\text{solver}} + Q + \sum_{j=1}^{k}(P_j + E_j)\right) \approx 2\Theta(Q) + 2\Theta(C) + \Theta(\bm{S}) + \sum_{j=1}^{k}\Theta(P_j + E_j)$$

#### 1.2 为什么解耦观测让小模型蒸馏更干净，以及静态蓝图的硬边界

传统微调 `ReAct` 全轨迹时，模型被迫同时拟合外部搜索引擎/API 返回的大量非参数化噪声文本，极易过拟合特定知识片段并在换工具集时泛化崩塌。`ReWOO` 的 `Planner` 输入输出完全不含任何外部工具返回——论文仅从 `175B` 教师生成的 4000 条蓝图中用拒绝采样（Rejection Sampling，过滤最终答对样本）筛出约 2000 条纯净 `(Q -> Plan, #E)` 指令对，微调 `LLaMA-7B`（LoRA）即可在 HotpotQA 上逼近教师水平并实现约 $5\times$ Token 削减。

然而，**ReWOO 的致命软肋在于“开环静态假设（Open-Loop Assumption）”**：如果第 1 步搜索结果为空、返回了需要二次消歧的多个同名实体，或者下一步到底该调几个分支工具取决于第 1 步返回列表的长度，`Planner` 事先写死的 `#E2` 就会直接传入报错文本导致全链失效。

---

### 2. LLMCompiler：流式 DAG 指令调度、逆序掩码替换与加速比分析

#### 2.1 三段编译器流水线与 `TaskFetchingUnit` 源码级机制

为同时兼顾最大并行吞吐与运行时自适应分支，Kim et al.（UC Berkeley, ICML 2024, `arXiv:2312.04511`）提出 **LLMCompiler**，将函数调用编排映射为现代处理器乱序/数据流执行引擎（对照官方源码 `SqueezeAILab/LLMCompiler/src/llm_compiler/`）：

```text
[Streamed Function Calling Planner]                 [Task Fetching Unit (TFU)]              [Async Executor]
逐行流式吐出带 $id 依赖的指令流:                    维护 asyncio.Event 就绪表:              协程池并发执行无依赖任务:
1. search("MSFT market cap")  ──(遇到 \n 立即入队!)──► deps=[] 就绪! 立即 create_task ──────► Tool 1 ──┐ (耗时掩盖后续
2. search("AAPL market cap")  ──(遇到 \n 立即入队!)──► deps=[] 就绪! 立即 create_task ──────► Tool 2 ──┤  规划生成延迟!)
3. math_ratio($1, $2)         ──(入队挂起等待)──────► 等待 Event[1]&Event[2] 置位; 逆序替换 ──► Tool 3 ◄─┘
4. join() <END_OF_PLAN>       ──(哨兵 None 封口)────► 汇总全部 T-A-O 触发 Joinner LLM ──► Finish(ans) 或 Replan(增量图)!
```

其核心源码工程细节包含三项关键设计：
1. **严格单调递增 ID 与无环保证（`output_parser.py`）**：每个动作格式为 `<idx>. <tool_name>(<args>)`，其中 `idx` 严格递增；依赖提取函数 `_get_dependencies_from_graph` 仅在 `range(1, idx)` 前缀范围内扫描正则 `r"\$\{?(\d+)\}?"`（末尾 `join()` 默认依赖 `1..idx-1` 全部节点），**在语法层面天然杜绝了前向引用与依赖死锁环（Cycle-Free DAG）**。
2. **流式指令流水线（`StreamingGraphParser` + `aschedule`）**：若等 Planner 把十几步复杂 DAG 全部生成完再启动工具，首包规划耗时 $T_P$ 会严重阻塞关键路径。`StreamingGraphParser.ingest_token` 在流式回调中每遇到换行符 `\n` 就立即匹配实例化一个 `Task` 推入 `asyncio.Queue`；`TaskFetchingUnit.aschedule` 边监听队列边检查 `all(tasks_done[d].is_set() for d in task.dependencies)`，使早期慢速 I/O 工具（如检索、SQL、数学求解）与后续规划词元生成在时间轴上高度重叠（论文实测额外带来最高 $1.3\times$ 延迟收益）。
3. **占位符逆序替换防前缀污染（`task_fetching_unit.py`）**：当某任务同时依赖第 `1` 步和第 `10` 步（如实参字符串为 `"$1 / $10"`）且兼容 `${1}` 与 `$1` 两种写法时，若按升序先替换 `$1` 为 `"3.1T"`，字符串中的 `"$10"` 会瞬间被截断污染成荒谬的 `"3.1T0"`！因此源码在 `_replace_arg_mask_with_real_value` 中强制执行 `for dependency in sorted(dependencies, reverse=True):`，先替换高位编号 `$10` 再替换低位 `$1`，这是手写 DAG 编排器极易踩中的经典 Bug。

#### 2.2 端到端延迟加速比模型 $\gamma$ 与 `join()` 动态重编译

设某可并行工作负载包含 $N$ 个独立工具任务，$T_P^R(P_i)$、$T_P^C(P_i)$ 分别为 ReAct 与 LLMCompiler 生成第 $i$ 个任务规划的耗时，$T_E(E_i)$ 为工具执行耗时（忽略微秒级 TFU 轮询开销）。根据论文 Appendix E.1 推导：
- **ReAct 串行总延迟**：$T^R = \sum_{i=1}^{N}\big(T_P^R(P_i) + T_E(E_i)\big)$；
- **LLMCompiler 批处理总延迟**（受最慢木桶任务 Straggler 制约）：$T^C = \sum_{i=1}^{N} T_P^C(P_i) + \max_{k \in \{1,\dots,N\}} T_E(E_k)$；
- **LLMCompiler 流式规划延迟**（当早期任务均在规划结束前跑完时）：$T^{SC} = \sum_{i=1}^{N} T_P^C(P_i) + T_E(E_N) \le T^C$。

由此得到相对加速比 $\gamma = \frac{T^R}{T^C}$ 的两个清晰渐近边界：
$$\gamma = \frac{\sum_{i=1}^{N}\big(T_P^R(P_i) + T_E(E_i)\big)}{\sum_{i=1}^{N} T_P^C(P_i) + \max_{k} T_E(E_k)} \implies \begin{cases} \gamma_{\max} \approx \dfrac{\sum_{i=1}^N T_E(E_i)}{\max_k T_E(E_k)} = N & \text{（同质慢速外部工具 I/O 主导：} T_E \gg T_P\text{）} \\[8pt] \gamma_{\min} \approx \dfrac{\sum_{i=1}^N T_P^R(P_i)}{\sum_{i=1}^N T_P^C(P_i)} \approx 1 & \text{（本地微秒级函数、LLM 规划耗时主导：} T_P \gg T_E\text{）} \end{cases}$$
当遇到运行时条件分支（如 `Game of 24` 或多跳探索，事先不知道第 1 轮搜索结果需要展开哪几个子查询）时，Planner 仅将当前确定的第一层并发任务编译至 `join()`；`LLMCompiler.join` 汇总本轮已完成节点的 `(Thought, Action, Observation)`，输出 `Action: Finish(answer)` 直接结案，或输出 `Action: Replan(thought)` 将已执行上下文格式化为 `Previous Plan` 送回重规划系统提示词（严令 *“NEVER repeat the actions already executed”*），在受控 `max_replans` 轮次内完成局部动态重编译。

| 架构范式 | LLM 调用轮数（$k$ 步无重规划） | 跨工具并发能力 | 运行时动态应变能力 | 核心瓶颈与适用甜点区 |
| :--- | :--- | :--- | :--- | :--- |
| **ReAct（交错循环）** | $k + 1$ 次（串行阻塞） | 默认串行（现代模型仅单轮同层可并发） | 极强（每步紧贴最新观测即兴转向） | 输入 Token $\mathcal{O}(k^2)$ 膨胀、长程易迷失；适合 $\le 5$ 步高不确定探索 |
| **ReWOO（`P-W-S`）** | 固定 **2 次**（Planner + Solver） | 支持（按 `#E_s` 静态依赖拓扑分层并发） | **无**（纯开环静态蓝图，仅靠 Solver 兜底） | 中途搜空或需动态分支即卡壳；适合工具契约稳定、成本敏感的多源问答 |
| **LLMCompiler** | 每轮重编译 **2 次**（流式 Planner + Joinner） | **极强**（流式边规划边派发跨层异步 DAG） | 强（`join()` 按需触发局部 `Replan`） | 需维护 DAG 解析器与重规划预算；适合含复杂菱形依赖与慢 I/O 的复合工具编排 |
| **Plan-and-Act** | 高层 Planner/Replanner + 逐步 Executor | 聚焦长序列逐步环境交互 | **极强**（状态携带重规划 + 接地微调） | 需合成轨迹微调双模型；适合 $30+$ 步 Web / GUI 动态 DOM 导航 |

---

### 3. Plan-and-Act：长程动态环境下的接地合成计划与状态携带重规划

#### 3.1 为什么“凭空正向写计划”会失配？反向工程接地合成数据三部曲

在 `WebArena` / `WebVoyager` 等长达数十步的真实网页交互中，直接对通用底座做零样本 `Plan-and-Execute` 提示，成功率仅从 `9.85%` 微升至 `14.21%`（Erdogan et al., ICML 2025, `arXiv:2503.09572` Table 1）——因为通用预训练模型既没见过目标私有站点（如 CMS 后台、GitLab）的真实页面结构，也没受过“高层意图拆分 vs 底层 DOM 点击解耦”的专项训练。然而，若天真地让教师 LLM 仅看用户指令（如*“给该仓库贡献最多的开发者点关注”*）直接正向生成合成计划去微调 Planner，产出的计划往往严重脱离网页真实交互路径（例如臆造根本不存在的“按贡献数排序筛选框”）。

**Plan-and-Act** 设计了一套可扩展的**环境接地合成数据生成管线（Grounded Synthetic Data Pipeline）**：
1. **动作轨迹采集与 ORM 过滤（Action Trajectory Generation）**：以少量种子查询提示 LLM 扩写新任务并筛除不可行指令，交由探索 Actor 在真实网页环境中交互采集轨迹，再用结果监督奖励模型（ORM）严格过滤保留真正成功的轨迹；
2. **逆向工程接地计划生成（Reverse-Engineered Grounded Plan Generation）**：把**完整成功的底层动作与 HTML 轨迹**喂给教师模型，令其**反向工程（Reverse-Engineer）**抽象出结构化高层计划，并**强制为每个高层计划步骤显式标注对应的底层轨迹动作索引区间（Action Alignment Span）**——确保每一条合成计划在真实环境中 100% 物理可执行；同时将中途触发查询改写或跨页聚合的片段单独提取为动态重规划训练样本；
3. **合成计划扩展 + 故障导向定向增强（Synthetic Plan Expansion & Targeted Augmentation）**：由于 1 条平均 8 步的成功轨迹能产出 **8 条 `Executor` 训练样本，却只能产出 1 条 `Planner` 样本（严重的 $1:8$ 数据饥渴失衡）**，直接微调会导致 Planner 过拟合而收益停滞。团队先以接地 `(Query, Plan)` 对为隐式结构锚点做无模拟器扩增生成 $10,000$ 条新问答计划对（耗时不足 1 小时），再在验证集上对失败案例做自动故障分类，针对薄弱网站节点定向增广 $5,000$ 条困难计划样本，驱动 `WebArena-Lite` 任务成功率一路跃升至 `53.94%`（`WebVoyager` 文本模态达 `81.36%`）。

#### 3.2 Executor HTML 垃圾回收与“计划即工作记忆”的动态重规划

在运行时，`Plan-and-Act` 通过精巧的职责切分化解了长程上下文腐化（Context Rot）：
- **`Executor` 专注单步翻译与即时垃圾回收（Garbage Collection）**：`Executor` 仅负责对照当前计划步和**当前帧 HTML** 输出具体点击/输入动作；动作一旦执行完毕，**立即丢弃上一页庞大冗余的历史 HTML 树**，使执行器峰值上下文始终受限于单页 DOM 大小而非随步数线性堆积。
- **携带关键状态的动态重规划（State-Carrying Dynamic Replanning）**：每当环境状态更新，动态 `Replanner` 接收原始指令、历史计划动作摘要与最新观测，重新生成剩余计划。更重要的是，**演进中的高层计划本身天然充当了压缩工作记忆（Working Memory）**——例如初始计划只能笼统写*“Step 2: 找出榜首贡献者并关注”*；当第 1 步点开 Contributors 页面观测到榜首是 `@alice_dev` 后，即使第 1 页的 HTML 被垃圾回收丢弃，`Replanner` 也会把该关键实体直接固化进更新后的剩余计划（*“Step 1: 进入 `@alice_dev` 主页并点击 Follow”*），无需挂载笨重的外部向量记忆库即可在跨页面跳转中精准保持长程状态一致性。

---

### 4. 可运行 Python 3 标准库仿真：ReWOO Token 复杂度、LLMCompiler 流式 DAG 与逆序替换

以下脚本仅依赖 Python 3 标准库（`re`、`dataclasses`、`typing`），复现并断言验证了：（1）`ReWOO` 与交错式 `ReAct` 的输入 Token 解析式对比；（2）`LLMCompiler` 批处理 vs 流式 `StreamingGraphParser` 调度的端到端耗时加速比，以及逆序替换防范 `$1` 截断污染 `$10` 的源码边界；（3）`Plan-and-Act` 的 HTML 垃圾回收与状态携带动态重规划：

```python
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def compare_input_token_complexity(
    k_steps: int,
    theta_q: int,
    theta_c: int,
    theta_s: int,
    theta_tao: int,
    theta_pe: int,
) -> Dict[str, float]:
    """Verify ReWOO Eq. (1) & Eq. (2) input token counts (Xu et al., arXiv:2305.18323).

    TAO (ReAct): iterative sum_{j=0}^{k-1} [Theta(C+S+Q) + j * Theta(TAO)]
    ReWOO: Planner Theta(C_plan + S + Q) + Solver Theta(C_solve + Q + k * Theta(PE))
    """
    tao_iterative = sum(
        (theta_c + theta_s + theta_q) + j * theta_tao for j in range(k_steps)
    )
    tao_closed = (
        k_steps * (theta_q + theta_c + theta_s)
        + (k_steps * (k_steps - 1) // 2) * theta_tao
    )
    assert tao_iterative == tao_closed

    rewoo_tokens = (theta_c + theta_s + theta_q) + (
        theta_c + theta_q + k_steps * theta_pe
    )
    rewoo_closed = 2 * theta_q + 2 * theta_c + theta_s + k_steps * theta_pe
    assert rewoo_tokens == rewoo_closed

    return {
        "tao_tokens": float(tao_closed),
        "rewoo_tokens": float(rewoo_closed),
        "saving_ratio": tao_closed / rewoo_closed,
    }


@dataclass
class CompilerTask:
    idx: int
    name: str
    raw_args: str
    emit_time: float
    exec_duration: float
    dependencies: List[int] = field(default_factory=list)
    resolved_args: str = ""
    start_time: float = 0.0
    finish_time: float = 0.0
    observation: Optional[str] = None
    is_join: bool = False


ID_PATTERN = re.compile(r"\$\{?(\d+)\}?")


def parse_dependencies(idx: int, name: str, raw_args: str) -> List[int]:
    """Mirror LLMCompiler output_parser.py dependency extraction with forward-ref guard."""
    if name == "join":
        return list(range(1, idx))
    refs = [int(m) for m in ID_PATTERN.findall(raw_args)]
    assert all(1 <= r < idx for r in refs), f"Invalid or cyclic reference in task {idx}: {refs}"
    return sorted(set(refs))


def replace_arg_masks(raw_args: str, dependencies: List[int], tasks: Dict[int, CompilerTask], buggy_ascending: bool = False) -> str:
    """Mirror LLMCompiler task_fetching_unit.py _replace_arg_mask_with_real_value.

    Sorting dependencies in descending order prevents `$1` from corrupting `$10`!
    """
    out = raw_args
    order = sorted(dependencies, reverse=not buggy_ascending)
    for dep in order:
        obs = str(tasks[dep].observation)
        for mask in (f"${{{dep}}}", f"${dep}"):
            if mask in out:
                out = out.replace(mask, obs)
    return out


def simulate_llm_compiler_schedule(
    plan_specs: List[Tuple[int, str, str, float, float]],
    tool_outputs: Dict[int, str],
    streaming_planner: bool,
) -> Tuple[float, Dict[int, CompilerTask]]:
    """Simulate event-driven TaskFetchingUnit with batch vs streamed Planner (arXiv:2312.04511)."""
    total_plan_time = sum(spec[3] for spec in plan_specs)
    cum_emit = 0.0
    tasks: Dict[int, CompilerTask] = {}

    for idx, name, raw_args, gen_dt, exec_dt in plan_specs:
        cum_emit += gen_dt
        emit_t = cum_emit if streaming_planner else total_plan_time
        deps = parse_dependencies(idx, name, raw_args)
        tasks[idx] = CompilerTask(
            idx=idx,
            name=name,
            raw_args=raw_args,
            emit_time=emit_t,
            exec_duration=exec_dt,
            dependencies=deps,
            is_join=(name == "join"),
        )

    for idx in sorted(tasks):
        t = tasks[idx]
        dep_ready = max((tasks[d].finish_time for d in t.dependencies), default=0.0)
        t.start_time = max(t.emit_time, dep_ready)
        t.resolved_args = replace_arg_masks(t.raw_args, t.dependencies, tasks)
        if not t.is_join:
            t.observation = tool_outputs[idx]
            t.finish_time = t.start_time + t.exec_duration
        else:
            t.observation = "JOIN_READY"
            t.finish_time = t.start_time + t.exec_duration

    makespan = max(t.finish_time for t in tasks.values())
    return makespan, tasks


def simulate_plan_and_act_web_run(dynamic_replan: bool) -> Dict[str, object]:
    """Simulate Plan-and-Act (arXiv:2503.09572) Executor HTML GC & state-carrying Replanner."""
    # Initial Planner knows high-level intent, NOT runtime contributor username or empty-filter fallback
    plan = [
        "Open project Contributors tab",
        "Follow top contributor on their profile",
    ]
    executor_active_html_tokens = 0
    raw_traj_html_tokens = 0
    followed_user = None

    # Step 1: Executor translates high-level step 1 given 4200-token DOM, then garbage-collects old HTML
    dom_step1_tokens = 4200
    raw_traj_html_tokens += dom_step1_tokens
    executor_active_html_tokens = dom_step1_tokens  # current turn only
    observed_top_user = "@alice_dev"
    executor_active_html_tokens = 0  # Executor GC drops step-1 raw HTML before step 2

    if dynamic_replan:
        # Dynamic Replanner absorbs runtime discovery ("@alice_dev") directly into the updated plan!
        plan = [f"Navigate to {observed_top_user} profile and click Follow"]

    # Step 2: Profile page DOM no longer lists the Contributors ranking table
    dom_step2_tokens = 3800
    raw_traj_html_tokens += dom_step2_tokens
    executor_active_html_tokens = dom_step2_tokens
    current_plan_step = plan[-1]
    if "@alice_dev" in current_plan_step:
        followed_user = "@alice_dev"

    return {
        "success": followed_user == "@alice_dev",
        "followed_user": followed_user,
        "peak_executor_html_tokens": max(dom_step1_tokens, dom_step2_tokens),
        "unpruned_react_html_tokens": raw_traj_html_tokens,
    }


# --- Verification 1: ReWOO Quadratic vs Linear Input Token Complexity (k=6 steps) ---
tok_stats = compare_input_token_complexity(
    k_steps=6, theta_q=60, theta_c=350, theta_s=900, theta_tao=220, theta_pe=220
)
# TAO = 6*(60+350+900) + 15*220 = 7860 + 3300 = 11160; ReWOO = 120 + 700 + 900 + 1320 = 3040 (3.67x saving)
assert tok_stats["tao_tokens"] == 11160.0 and tok_stats["rewoo_tokens"] == 3040.0
assert tok_stats["saving_ratio"] > 3.6

# --- Verification 2: LLMCompiler DAG Parallelism, Streamed Pipelining & $10 vs $1 Substitution ---
# 10 tasks + join: tasks 1..9 quick lookups, task 10 depends on $1 and $2, task 11 compares $1 and $10
dag_specs = [
    (1, "search", '"MSFT market cap"', 0.25, 1.20),
    (2, "search", '"AAPL market cap"', 0.25, 1.00),
    (3, "search", '"NVDA market cap"', 0.20, 0.90),
    (4, "search", '"GOOG market cap"', 0.20, 0.80),
    (5, "search", '"AMZN market cap"', 0.20, 0.70),
    (6, "search", '"META market cap"', 0.20, 0.60),
    (7, "search", '"TSLA market cap"', 0.20, 0.50),
    (8, "search", '"AVGO market cap"', 0.20, 0.50),
    (9, "search", '"TSM market cap"', 0.20, 0.50),
    (10, "math_sum", '"$1 + $2"', 0.25, 0.60),
    (11, "ratio", '"$1 / $10"', 0.25, 0.40),
    (12, "join", "", 0.10, 0.80),
]
mock_obs = {
    1: "3.1T", 2: "3.4T", 3: "3.3T", 4: "2.2T", 5: "2.1T",
    6: "1.5T", 7: "0.8T", 8: "0.8T", 9: "0.9T", 10: "6.5T", 11: "0.477",
}
react_serial_latency = sum(gen_t + exec_t for _, _, _, gen_t, exec_t in dag_specs[:-1]) + 0.80
batch_lat, batch_tasks = simulate_llm_compiler_schedule(dag_specs, mock_obs, streaming_planner=False)
stream_lat, stream_tasks = simulate_llm_compiler_schedule(dag_specs, mock_obs, streaming_planner=True)

assert stream_lat < batch_lat < react_serial_latency
# Verify descending placeholder replacement keeps "$10" intact ("3.1T / 6.5T"), whereas ascending corrupts "$10" into "3.1T0"!
assert stream_tasks[11].resolved_args == '"3.1T / 6.5T"'
corrupted_args = replace_arg_masks('"$1 / $10"', [1, 10], stream_tasks, buggy_ascending=True)
assert corrupted_args == '"3.1T / 3.1T0"'

# --- Verification 3: Plan-and-Act Executor HTML Garbage Collection & Dynamic Replanning ---
static_run = simulate_plan_and_act_web_run(dynamic_replan=False)
dynamic_run = simulate_plan_and_act_web_run(dynamic_replan=True)
assert not static_run["success"] and dynamic_run["success"]
assert dynamic_run["peak_executor_html_tokens"] == 4200 < dynamic_run["unpruned_react_html_tokens"] == 8000

print(
    f"ReWOO vs ReAct input tokens (k=6): TAO={int(tok_stats['tao_tokens'])} vs "
    f"ReWOO={int(tok_stats['rewoo_tokens'])} ({tok_stats['saving_ratio']:.2f}x reduction)"
)
print(
    f"11-task DAG latency: ReAct_Serial={react_serial_latency:.2f}s -> "
    f"LLMCompiler_Batch={batch_lat:.2f}s -> Streamed={stream_lat:.2f}s "
    f"({react_serial_latency / stream_lat:.2f}x speedup)"
)
print(
    f"Placeholder safety ($1 vs $10): Descending={stream_tasks[11].resolved_args} "
    f"vs Buggy_Ascending={corrupted_args}"
)
print(
    f"Plan-and-Act Web run: Static_Success={static_run['success']} vs Dynamic_Success={dynamic_run['success']} "
    f"(Peak Executor HTML={dynamic_run['peak_executor_html_tokens']} vs Unpruned={dynamic_run['unpruned_react_html_tokens']} tokens)"
)
print("All ReWOO token complexity, LLMCompiler streamed DAG scheduling, and Plan-and-Act checks passed.")
```

```text
ReWOO vs ReAct input tokens (k=6): TAO=11160 vs ReWOO=3040 (3.67x reduction)
11-task DAG latency: ReAct_Serial=10.90s -> LLMCompiler_Batch=5.50s -> Streamed=3.95s (2.76x speedup)
Placeholder safety ($1 vs $10): Descending="3.1T / 6.5T" vs Buggy_Ascending="3.1T / 3.1T0"
Plan-and-Act Web run: Static_Success=False vs Dynamic_Success=True (Peak Executor HTML=4200 vs Unpruned=8000 tokens)
All ReWOO token complexity, LLMCompiler streamed DAG scheduling, and Plan-and-Act checks passed.
```

---

## 延伸 / 追问

**追问 1：既然现代前沿大模型原生支持单轮 `Parallel Tool Calling`（一次返回多个 `tool_calls` 数组），生产系统还有必要引入 `LLMCompiler` 或 `ReWOO` 吗？边界在哪里？**
1. **原生 `Parallel Tool Calling` 只能表达“单层无依赖扇出（Depth-1 Fan-out）”，无法表达“跨层有向无环图（Multi-hop DAG）”**：若任务结构为“并发查 A 和 B $\to$ 用 A、B 结果调 C 计算比值 $\to$ 同时查独立数据源 D $\to$ 汇总 A/B/C/D”，原生并行工具调用至少需要 **2~3 个完整的客户端—大模型串行往返轮次（RTT）**，且若 D 耗时很长，还会因分层同步屏障（Barrier）产生等待气泡；而 `LLMCompiler` 在**第 1 次**流式规划中即可一次性绘出完整跨层 DAG，由本地微秒级 `TaskFetchingUnit` 异步驱动 A、B、D 同时起跑，A、B 一完立即毫秒级衔接 C，无需再次请求大模型。
2. **选型分界线**：当绝大部分请求只需 $1\sim 2$ 跳简单扇出、且推理网关开启了高命中率 Prefix Caching 时，直接使用原生 `Parallel Tool Calling` 维护成本最低；当业务存在固定拓扑深层多跳依赖、下游工具 I/O 延迟较高（数百毫秒至数秒），或希望用微调 7B/8B 专用小模型低成本接管编排层时，流式 DAG 规划器具有显著的端到端 P95 延迟与成本优势。

**追问 2：在 `LLMCompiler` 或 `ReWOO` 的并发 DAG 执行过程中，如果某个上游节点返回空结果、超时报错或类型不匹配，下游依赖节点和 `Replanner` 应该如何做故障隔离与幂等恢复？**
1. **三态结果传播与短路剪枝（Short-Circuit Cancellation）**：`TaskFetchingUnit` 不应把上游异常堆栈当作普通字符串强行拼进 `$1` 喂给下游写操作或计算工具（否则会触发级联脏写或语法崩溃）。工程上应将节点状态建模为 `SUCCESS | ERROR | SKIPPED`：若上游节点 `1` 经退避重试后仍为 `ERROR`，所有传递依赖 `1` 的下游节点立即自动标记为 `SKIPPED`（不发起外部调用），而无依赖关系的旁路兄弟分支（如节点 `2`、`3`）继续正常并发完成以保住局部进度。
2. **`Joinner` 增量重编译与写操作幂等锚定**：当全图收敛至 `join()` 时，系统把已成功的节点结果与失败节点的 `ERROR` 摘要一并交给 `Replanner`，生成改走备用工具或调整查询词的新子图（严禁重跑已成功节点）；若图中包含具有外部副作用的写工具，必须绑定由 `(session_id, plan_epoch, task_idx)` 派生的确定性幂等键，防止重规划或网络超时重试引发重复扣款或重复建单。

**追问 3：开启推理引擎自动前缀缓存（Automatic Prefix Caching, APC / RadixAttention）后，`ReWOO` 相比 `ReAct` 的 $5\times$ 输入 Token 节省比例会发生什么变化？**
1. **KV Cache 命中大幅削弱了静态前缀重复预填充的算力差距，但无法消除端到端串行排队延迟**：在无缓存计费模型下，`ReAct` 每步重发 $\Theta(C + \bm{S} + Q)$ 都要全额重算 Prefill；而在支持 APC 的引擎上，只要多步循环的会话间隔未超过缓存驱逐 TTL 且前缀未被改写，前 $j-1$ 步的上下文均以约 $10\%\sim 20\%$ 的缓存读取单价命中复用，此时 `ReAct` 每步真实新增 Prefill 仅剩最新一轮 $(T_{j-1} + A_{j-1} + O_{j-1})$，`ReWOO` 在纯算力账单上的倍数优势会从 $5\times$ 收敛至约 $1.3\times\sim 2\times$（主要省在少生成中间冗余 Thought 词元及省去多次解码启动开销）。
2. **不可替代的三大剩余收益**：即便有 100% 理想 Prefix Cache，解耦式 DAG 规划依然保有三项 `ReAct` 无法通过缓存弥补的核心优势——① **墙钟时间（Wall-Clock Latency）压缩**（消除 $k$ 次模型自回归解码与工具串行等待的累加）；② **超长 HTML/日志场景下的注意力聚焦**（如 `Plan-and-Act` 主动丢弃旧帧 DOM 防止物理显存溢出与注意力分散，而一旦裁剪中间历史就会立刻击穿 `ReAct` 的前缀缓存）；③ **异构大小模型解耦路由**（小模型高频规划/执行 + 大模型低频兜底）。

---

## 常见误区

- **误区一：“`ReWOO` 全面优于 `ReAct`，只要把线上 Agent 改成 `Planner–Worker–Solver` 就能白拿 $5\times$ 降本和更高准确率。”**
  事实：**`ReWOO` 的高收益建立在“任务路径在看到观测前即可预见（Foreseeable）”这一强假设之上！** 在未知代码库排障、交互式网页点击或探索性检索中，第 2 步查什么完全取决于第 1 步返回了什么报错或链接——此时纯开环静态 `ReWOO` 的计划命中率会断崖式下跌，必须引入 `LLMCompiler` 的 `join() -> Replan` 闭环或 `Plan-and-Act` 的逐步动态重规划。
- **误区二：“`LLMCompiler` 编译出包含 $N$ 个并发工具调用的计划图，端到端延迟就能稳定加速 $N$ 倍。”**
  事实：**并行加速比严格受阿姆达尔定律（规划与汇总串行开销 $T_P$）及木桶效应（最慢长尾任务 $\max_k T_E(E_k)$）双重制约！** 如论文实测所示，在工具本身极快（几毫秒本地函数）时，LLM 规划与最终回答的串行生成时间占比超过一半，加速比 $\gamma_{\min} \to 1$；即便工具较慢，并发分支中最慢的 Straggler 节点（均值近 $2\times$ 平均耗时）也会卡住 `join()` 屏障，因此必须开启 `StreamingGraphParser` 流水线化并配合单工具超时降级。
- **误区三：“做 `Plan-and-Act` 双模型微调时，直接拿 GPT-4 等强模型根据用户指令批量写几万条步骤计划，就能训出优秀的领域 Planner。”**
  事实：**脱离环境真实执行轨迹“闭门造车”生成的合成计划存在严重的环境失配幻觉（Un-grounded Hallucination）！** 强模型并不知晓目标内部系统或特定网页有哪些真实按钮与跳转约束；`Plan-and-Act` 证明必须先收集经结果验证通过的真实环境交互轨迹，再由教师模型**逆向工程反推高层计划并强制对齐底层动作区间**，同时通过计划扩增弥补 $1:8$ 的 `Planner/Executor` 样本失衡，才能训出真正可落地的长程规划器。

---

## 参考

- 选题线索：[rohitg00/ai-engineering-from-scratch（`phases/14-agent-engineering/02-rewoo-plan-and-execute/docs/en.md`）](https://github.com/rohitg00/ai-engineering-from-scratch/blob/37de61e822a7b7054554a94e099cd3bf65d6427b/phases/14-agent-engineering/02-rewoo-plan-and-execute/docs/en.md)（固定 commit `37de61e8`）与 [mindcarver/91ai（`docs/agent/agent-design-patterns/08-parallel-planning-rewoo-llmcompiler.md`）](https://github.com/mindcarver/91ai/blob/686945ccd346df9292a686f336f6b8b8ade0a8d6/docs/agent/agent-design-patterns/08-parallel-planning-rewoo-llmcompiler.md)（固定 commit `686945cc`），结合原论文与官方开源源码核实扩展。
- ReWOO 原论文与官方实现：Xu et al., [ReWOO: Decoupling Reasoning from Observations for Efficient Augmented Language Models](https://arxiv.org/abs/2305.18323)（`arXiv:2305.18323`）；官方源码 [billxbf/ReWOO (`algos/PWS.py`)](https://github.com/billxbf/ReWOO/blob/9cd0283043ff4be0c9d614fda2789d143ca6ffd1/algos/PWS.py)（固定 commit `9cd02830`）。
- LLMCompiler 原论文与官方实现：Kim et al., [An LLM Compiler for Parallel Function Calling (ICML 2024)](https://arxiv.org/abs/2312.04511)（`arXiv:2312.04511v3`）；官方源码 [SqueezeAILab/LLMCompiler (`task_fetching_unit.py`, `planner.py`, `output_parser.py`)](https://github.com/SqueezeAILab/LLMCompiler/blob/a00c9d35507507da70e8c637eee64efc8c1857ae/src/llm_compiler/task_fetching_unit.py)（固定 commit `a00c9d35`）。
- Plan-and-Act 原论文：Erdogan et al., [Plan-and-Act: Improving Planning of Agents for Long-Horizon Tasks (ICML 2025)](https://arxiv.org/abs/2503.09572)（`arXiv:2503.09572v2`）；Wang et al., [Plan-and-Solve Prompting](https://arxiv.org/abs/2305.04091)（`arXiv:2305.04091`）（核查日期：2026-12-09）。
