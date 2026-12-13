---
id: agent-0073
title: 代码智能体架构演进（SWE-agent ACI 防错接口、Aider RepoMap 个性化 PageRank 与 Agentless 分层定位验证管线）是如何协同突破百万行仓库迷航、编辑级联崩塌与多步漂移瓶颈的？
category: agent
tags: [coding-agent, swe-agent, aci, repomap, agentless, swe-bench]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开 AI Agent 面试与架构模式库（yibo365/agent-camp vertical/coding-agent 与 agentpatterns-ai/website agentless-vs-autonomous）扩展改编；SWE-agent（NeurIPS 2024, arXiv:2405.15793）、Agentless（arXiv:2407.01489）、AutoCodeRover（ISSTA 2024, arXiv:2404.05427）及 SWE-agent / Aider-AI/aider / OpenAutoCoder/Agentless 官方源码核实（见参考）
status: published
updated: 2026-12-14
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-14
    updated: 2026-12-14
---

## 问题

在面向百万行级真实代码仓库的自主软件工程（如 `SWE-bench` Issue 修复与跨文件重构）中，直接把通用 `ReAct` 循环接上裸 Linux Bash（`cat` / `grep` / `sed`）会导致严重失败：全量搜索或整文件读取瞬间挤爆上下文并诱发注意力迷失，单次缩进或引号笔误经流式编辑破坏源文件语法，而数十步无约束试探更会放大状态累积与假设漂移。围绕从 **面向大模型的计算机接口防错设计（SWE-agent ACI）$\to$ 基于语法树引用图与个性化 PageRank 的仓库全局拓扑压缩（Aider RepoMap）$\to$ 去自主循环的分层故障定位与测试过滤多数投票管线（Agentless）** 的架构演进，请深入回答以下三个递进问题：

1. **为什么让大模型直接操作裸 Bash/Linux 工具链在仓库级修复中效果极差？`SWE-agent` 的 Agent-Computer Interface（ACI）如何通过受限视口、增量 Linter 原子回滚与历史观测折叠建立防错（Poka-Yoke）闭环？** 请结合 `SWE-agent` 消融实验数据与源码剖析：为什么文件查看器设为 `100` 行滑动窗口反而显著优于展示完整文件或 `30` 行窄窗？为什么搜索命令在命中超过 `50` 条时宁可整批压制结果也不截断刷屏？在存量老代码本身带有历史告警时，编辑器前置 Linter 守卫如何通过**编辑区间外的行号位移补偿**精准识别“本次新引入的语法错误”并执行原子回滚？
2. **当代码库规模远超单次上下文预算时，`Aider RepoMap` 为什么选用 `Tree-sitter` 符号引用有向多重图（MultiDiGraph）加个性化 PageRank（PPR），而不是单纯对代码切片做稠密向量 RAG？** 请推导 `repomap.py` 从文件节点到符号定义的完整权重公式——包括个性化重启向量构造、边权启发式因子（对话提及标识符、命名规范与长度、私有前缀惩罚、`> 5` 处定义的高频工具泛化惩罚以及引用频次平方根阻尼 $\sqrt{\text{freq}}$）与出边比例分摊，并说明其如何用带 `15%` 容差的二分查找将渲染后的 AST 签名树精确卡入 `max_map_tokens` 预算。
3. **固定三阶段流水线 `Agentless` 为什么能在零复杂工具自治决策、单题成本低于 `$1` 的条件下击败早期多步自主 Agent？自主 Agent 循环与受约束流水线各自的真实能力边界在哪里？** 请拆解 `Agentless` 的“树状目录 + 无关目录过滤嵌入混合 $\to$ 类与函数骨架（Skeleton）压缩 $\to$ 细粒度编辑窗口与 `Search/Replace` 采样”分层定位机制，并结合 `rerank.py` / `postprocess_data.py` 源码说明其如何通过 **LLM 筛除非回归测试、合成复现测试（Reproduction Test）过滤及去文档字符串 AST 规范化多数投票** 选出最终补丁，以及为何跨未知子系统的多跳运行时探索仍离不开交互式 Coding Agent。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-14

**现代工业级 Coding Agent 突破“仓库迷航、语法级联雪崩与长程试探漂移”的核心工程脉络，是将人类专用的自由终端改造为“受限高信噪比交互契约 + 静态调用拓扑图预算分配 + 执行反馈与语法规范化验证”三层协同体系：（1）在环境交互接口层（`SWE-agent ACI`），人类习惯的裸 Shell 命令缺乏防呆护栏，而 ACI 通过上限 `50` 条的拒刷屏摘要搜索、`100` 行带行号滑动窗口、集成行号位移差分过滤（$\ell_{\text{old}} + \Delta L$）的 `flake8` 语法守卫（新引入语法错误立即 `undo_edit` 原子回滚并并排回显前后窗口）以及仅保留最近 `5` 步完整观测的历史折叠，在不改模型权重的前提下将 SWE-bench Lite 解决率较裸 Shell 基线拉升 `10.7` 个百分点；（2）在全局代码库感知层（`Aider RepoMap`），纯语义向量检索看不见跨文件调用链且易被通用日志/工具函数淹没，RepoMap 利用 `Tree-sitter` 抽取全库 `def / ref` 构建文件级 `MultiDiGraph`，以当前会话文件为个性化锚点运行 Personalized PageRank，通过 $\sqrt{\text{num\_refs}}$ 亚线性阻尼与多处定义 `0.1x` 降权压制 `utils/log` 噪音，将节点秩按出边权重精准分摊至目标 `(file, symbol)` 并经 `15%` 容差二分查找动态截断为紧凑代码骨架；（3）在控制流自主度与测试时扩展层（`Agentless`），针对单 Issue 定位修复任务中自主循环易陷入工具误选与上下文污染的痛点，三阶段确定性管线用“目录树提示 + 嵌入互补召回 $\to$ `Skeleton` 声明头压缩（上下文从 `>3000` 降至 `<800` 行且定位率反升）$\to$ 多温度采样 `40` 份 `Search/Replace` 补丁”，再经既存回归测试保底、合成 `Issue reproduced -> Issue resolved` 复现测试筛查及 `ast.parse + ast.unparse` 剥离注释排版的规范化多数投票（将解决率从纯投票 `25.67%` 推至 `32.00%`），清晰划定了“目标边界明确的局部修复优先用受约束工作流、跨子系统动态探查与环境排障才升级为受 ACI 护栏保护的 Agent 循环”的架构选型准则。**

在展开三大核心机制前，建议结合题库内已有相关题目建立完整知识坐标系：关于通用 `Agent vs Workflow` 的选型边界、`Model-as-Agent` 时代 Harness 工程的价值以及 `ReAct` 长轨迹上下文压缩，请参阅 [agent-0008](agent-0008-agent-vs-workflow.md)、[agent-0040](agent-0040-model-as-agent-harness-engineering.md) 与 [agent-0039](agent-0039-react-trajectory-context-cost.md)；关于多写者并发文件修改的乐观并发版本守卫（Read Receipt / CAS）以及“执行后自动验证”闭环，请参阅 [engineering-0033](engineering-0033-agent-editing-version-guards.md) 与 [engineering-0010](engineering-0010-execute-verify-feedback-loop.md)；关于解耦式 DAG 规划（`ReWOO / LLMCompiler`）与知识图谱中的个性化 PageRank（`HippoRAG`），请参阅 [agent-0072](agent-0072-rewoo-llmcompiler-plan-and-act-dag.md) 与 [rag-0053](rag-0053-lightrag-hipporag-ppr-drift-graph-rag.md)。

---

### 1. SWE-agent ACI：面向大模型的防错（Poka-Yoke）接口契约与消融实证

#### 1.1 为什么裸 Linux Shell 对大模型是“反人体工学”陷阱？

人类工程师依托图形化 IDE 的语法高亮、实时波浪线报错、符号跳转与滚屏视觉记忆工作；而无状态的命令行 Bash（`grep -rn`、`cat`、`sed -i`、无行号全量覆写）原本是为流式管道与人类终端设计的。Yang et al.（*SWE-agent*, NeurIPS 2024, `arXiv:2405.15793`）提出 **Agent-Computer Interface（ACI）** 范式，证明对于同一底座（GPT-4 Turbo），仅把裸 Shell 替换为专为 LM 认知特征定制的受限动作与高信噪比反馈，就能在 `SWE-bench Lite`（300 题）上将解决率从裸 Shell 的 `7.3%`（无专用编辑命令变体为 `10.3%`）大幅推升至 **`18.0%`**（Table 3 消融核心结论）：

| ACI 子系统维度 | SWE-agent 默认设计（`18.0%` 基准） | 劣化对照变体与实测解决率 | 绝对跌幅 | 底层认知与上下文失效根因 |
| :--- | :--- | :--- | :---: | :--- |
| **代码编辑器（Editor）** | 行区间替换 / `str_replace` **+ 内置 Linter 拦截回滚** | 去掉 Linter（`15.0%`） / 退回裸 Bash `sed/echo`（`10.3%`） | `-3.0%` / `-7.7%` | 裸流式替换极易写坏缩进与括号，模型在破损语法上反复打补丁陷入死循环 |
| **仓库搜索（Search）** | `find_file / search_dir` **上限 50 条超限拒返** | 逐页迭代翻页（`12.0%`） / 退回裸 `grep/find`（`15.7%`） | `-6.0%` / `-2.3%` | 宽泛关键词吐出数千行匹配瞬间冲刷上下文，翻页交互徒增无效轮次 |
| **文件视口（File Viewer）** | **`100` 行带行号滑动窗口** + 上下文省略行数状态栏 | 过窄 `30` 行窗（`14.3%`） / 一次吐出整份文件（`12.7%`） | `-3.7%` / `-5.3%` | 整文件暴露数千行无关实现诱发中间迷失；`30` 行窄窗切断函数签名与局部控制流 |
| **历史折叠（Context）** | **仅保留最近 `5` 步完整观测**，早期观测折叠为单行摘要 | 保留全部完整历史观测（`15.0%`） | `-3.0%` | 过期的旧文件内容与报错堆栈抢占注意力，甚至误导模型引用已被覆盖的旧行号 |

#### 1.2 增量 Linter 原子回滚守卫：为什么必须做“存量告警行号位移补偿”？

真实工业级遗留仓库往往本来就存在未定义动态注入变量或历史格式问题。如果在编辑守卫里简单执行“改完跑一次 `flake8`，只要退出码非零就拒绝写入”，Agent 连碰都碰不了任何带历史技术债的老文件！核查官方源码 `tools/windowed_edit_linting/bin/edit` 与 `tools/windowed/lib/flake8_utils.py`（仅精选致命语法与作用域规则 `--select=F821,F822,F831,E111,E112,E113,E999,E902`），其**增量差分过滤与原子回滚状态机**严格遵循以下数学不变量：
1. **快照与行数净增量计算**：在将闭区间 `[s, e]`（共 $e - s + 1$ 行）替换为 $M$ 行新代码前，先运行一次 `pre_edit_lint` 记录存量错误集合 $E_{\text{pre}} = \{(\ell_k, c_k, p_k)\}$；定义本次编辑引发的下方行号净平移量为：
   $$\Delta L = M - (e - s + 1)$$
2. **存量错误坐标映射 `_update_previous_errors`**：遍历每条历史错误 $(\ell, c, p) \in E_{\text{pre}}$ 构造预期存量集 $\tilde{E}_{\text{pre}}$——（a）若 $\ell < s$（位于编辑窗口上方），行号不受影响，原样保留 $(\ell, c, p)$；（b）若 $s \le \ell \le e$（恰好落在被重写覆盖的区间内部），**绝不将其加入豁免集**（既然重写了这段代码，模型就有义务一并消除其中的语法错误，且旧行号已失去对应关系）；（c）若 $\ell > e$（位于编辑窗口下方），将其行号精确平移为 $(\ell + \Delta L, c, p)$。
3. **阴影错误剔除与并排原子回滚**：执行编辑后采集 $E_{\text{post}}$，过滤得到真正由本次编辑新引入的错误集合：
   $$E_{\text{new}} = \bigl\{(\ell', c', p') \in E_{\text{post}} \;\big|\; (\ell', c', p') \notin \tilde{E}_{\text{pre}} \;\land\; \ell' \ge s\bigr\}$$
   （其中 $\ell' \ge s$ 专门过滤因下方语法恢复而重新暴露在窗口上方的被遮蔽历史错误）。一旦 $E_{\text{new}} \neq \emptyset$，工具先渲染带行号的 `window_applied`（错误现场），随即调用 **`wf.undo_edit()` 将磁盘与内存缓冲无损回滚至编辑前状态**，把错误明细、`window_applied` 与 `window_original` 并排喂回模型并严令禁止原样重试。这种 Poka-Yoke（防呆）机制从物理上阻断了语法损坏写盘传染。
   与此同时，后继演进的 `edit_anthropic`（`str_replace_editor`，亦为 Claude Code / OpenHands 主力工具）进一步用 **`old_str` 全文精确唯一匹配（匹配数 $\neq 1$ 直接拒执）** 替代易数错的绝对行号区间，迫使模型携带足够前后文锚点完成无歧义替换。

---

### 2. Aider RepoMap：语法树符号引用图、个性化 PageRank 与预算二分截断

#### 2.1 为什么百万行仓库导航不能只靠向量切片 RAG？

当模型面对陌生大型仓库时，传统做法是把代码按固定 Token 切块存入向量库做语义召回；但代码具有强结构化与非局部符号耦合特性：（1）Issue 往往只报表面症状（如 `"401 error on websocket reconnect"`），与底层鉴权中间件实现存在严重词法/语义鸿沟；（2）纯文本切片割裂了跨文件的继承、导入与函数调用拓扑；（3）诸如 `logger.info`、`to_dict`、`Config` 等全库高频基础设施符号会在简单共现统计中喧宾夺主。

**Aider RepoMap**（核实自 `Aider-AI/aider` `aider/repomap.py`）为此设计了一套零嵌入模型依赖的**静态 AST 引用图 + 个性化 PageRank（PPR）** 算法：
1. **Tree-sitter 抽取与个性化先验（Personalization Vector）**：对全库 $N = |V|$ 个源文件运行 `Tree-sitter` 查询（缓存在本地 SQLite），提取全部符号定义 `defines[ident] -> {def_files}` 与引用 `references[ident] -> [ref_files]`。设基础偏置分 $p_0 = \frac{100}{N}$，对每个文件 $v \in V$ 累加先验权重：若 $v$ 已处于当前活跃编辑会话 `chat_fnames` 则加 $p_0$；若在对话文本 `mentioned_fnames` 被点名则取 $\max(\text{pers}, p_0)$ 防重复计分；若文件路径组件或无后缀文件名命中对话提及的标识符 `mentioned_idents` 则再加 $p_0$。归一化后同时传入 `nx.pagerank(G, weight="weight", personalization=p, dangling=p)`，确保悬空节点（Dangling Nodes）随机跳转也严格回到当前任务焦点。
2. **有向多重图（`MultiDiGraph`）防噪边权公式**：对每个同时拥有定义与引用的标识符 $s$，在引用文件 $u$ 到定义文件 $v$ 之间建立有向边 $(u \xrightarrow{s} v)$，其边权 $w(u, v, s)$ 精确融合五重领域启发式（`repomap.py` 第 487–514 行）：
   $$w(u, v, s) = m_{\text{base}}(s) \cdot \mathbb{I}_{\text{chat}}(u) \cdot \sqrt{\operatorname{freq}(u, s)}$$
   其中会话放大系数 $\mathbb{I}_{\text{chat}}(u) = 50$（若引用方 $u \in \text{chat\_fnames}$ 否则为 $1$，强力拉高当前正在修改的文件直接调用的下游接口），而符号判别力乘子 $m_{\text{base}}(s)$ 按连乘规则计算：
   - **对话显式点名激励（$\times 10$）**：若 $s \in \text{mentioned\_idents}$；
   - **高信息量复合命名激励（$\times 10$）**：若满足 `snake_case` / `kebab-case` / `camelCase` 且字符长度 $\ge 8$（如 `verify_jwt_signature` 远比单字母 `x`、`i` 承载核心契约）；
   - **私有封装降权（$\times 0.1$）**：若 $s$ 以下划线 `_` 开头；
   - **泛化多定义工具惩罚（$\times 0.1$）**：若 $|{\text{defines}[s]}| > 5$（例如全库十几个类都定义了同名 `__init__`、`run` 或 `info`，说明该名称多态泛化严重、跨文件指向性弱）；
   - **引用频次平方根阻尼 $\sqrt{\operatorname{freq}(u, s)}$**：同一文件内调用某日志函数 25 次，边权仅放大 $\sqrt{25} = 5$ 倍而非 25 倍，防止高频低价值调用统治随机游走（此外对无外部引用的孤立定义补充 $0.1$ 权重自环防零度退化）。

#### 2.2 从文件节点秩到符号定义分摊与 `15%` 容差二分预算搜索

标准 PageRank 算出的是**文件级稳态概率 $\pi(u)$**，但把整份高分文件塞进提示词仍会超预算——模型真正需要的是该文件内**被上游重点依赖的那几个具体类与函数签名**。`repomap.py`（第 534–552 行）执行了一步精妙的**出边流量守恒分摊**：对每个源节点 $u$，将其节点秩 $\pi(u)$ 按各出边权重占总出边权重 $W_{\text{out}}(u) = \sum_{(u \to v', s')} w(u, v', s')$ 的比例分配给目标定义二元组 $(v, s)$（剔除已在 `chat_fnames` 中展示过全文的文件）：
$$\operatorname{Score}(v, s) = \sum_{u \in V} \pi(u) \cdot \frac{w(u, v, s)}{W_{\text{out}}(u)}$$
随后按 $\operatorname{Score}(v, s)$ 降序排列所有候选 AST 标签，启动针对前缀标签数 $k \in [0, T]$ 的**二分查找（Binary Search）**：每次取前 `middle` 个高分符号交由 `TreeContext` 渲染成仅含类头、函数签名及关键定义行的缩略语法树，实测其真实 Token 数 $C(k)$；只要满足 $|C(k) - B_{\max}| / B_{\max} < 0.15$（`ok_err = 0.15`）即提前收敛退出（当对话尚未挂载任何文件时自动按 `map_mul_no_files = 8` 临时放宽全局视野预算）。相比盲目 `grep` 或向量切片，RepoMap 用通常仅 `1k~4k` Token 的紧凑签名骨架，为 Agent 提供了全库跨模块依赖的“高精度卫星地图”。

---

### 3. Agentless 三阶段受约束管线：分层骨架定位、复现测试过滤与 AST 规范化投票

#### 3.1 为什么“不给模型自主工具决策权”反而能在单 Issue 修复上以低成本胜出？

Xia et al.（UIUC, *Agentless: Demystifying LLM-based Software Engineering Agents*, `arXiv:2407.01489`；核实自 `OpenAutoCoder/Agentless`）针对早期自主软件工程智能体提出了尖锐拷问：当模型每跑一步工具都可能选错方向、被数千行终端报错污染上下文、并把大量预算浪费在自我修复工具调用语法上时，**将复杂动态问题拆解为输入输出高度受控的固定三阶段管线（Localization $\to$ Repair $\to$ Patch Validation）** 表现如何？实测在 `SWE-bench Lite` 上，原版 `Agentless`（GPT-4o）以平均每题仅 **`$0.70`** 的极低成本斩获 **`32.00%`（96/300）** 解决率（后续接入 Claude 3.5 Sonnet 更升至 Lite `40.7%` / Verified `50.8%`），全面超越同期更高成本的早期自主 Agent：
1. **阶段一：三步由粗到细分层故障定位（Hierarchical Localization，论文 §3.1 & Table 2）**：
   - **文件级混合召回（File-Level，`81.67%` 命中 GT）**：第一路把全库渲染成紧凑缩进目录树直接提示 LLM 挑出可疑文件（单路 `78.67%`，仅 `$0.02`）；第二路**先让 LLM 筛除与 Issue 无关的目录（Irrelevant Folder Filtering）**，再对剩余文件分块算向量检索（若不做前置目录过滤，不仅嵌入成本更高，GT 召回率还会从 `70.33%` 跌至 `67.67%`），两路合并互补将文件召回推至 `81.67%`；
   - **相关类与函数骨架定位（Skeleton-Level，少即是多）**：对候选文件**绝不直接喂入完整源码**，而是用 AST 提取所有类与函数声明头构成紧凑骨架（`Skeleton Format`）。Table 2 消融揭示了一个极佳的上下文工程反直觉结论：喂完整文件不仅平均消耗 `778` 行（`$0.15`），定位准确率仅 **`53.67%`**；改喂浓缩骨架（`698` 行，仅 **`$0.02`**）后，因消除了冗长函数体对模型注意力的干扰，准确率反而逆势跃升至 **`58.33%`**！
   - **细粒度编辑区间合并（Edit-Location，`56.33%`）**：对筛出的相关元素展示带行号源码，按温度采样 4 组细粒度行区间并取并集，最终将送入修复阶段的平均上下文压缩至仅 `342` 行。
2. **阶段二：局部窗口扩展与 `Search/Replace` 差异采样（Repair，论文 §3.2 & Table 3）**：围绕定位行区间上下各扩充 $x$ 行上下文（多区间用 `...` 拼接），要求模型输出轻量 **`Search/Replace` 局部块**而非重写整份文件（杜绝长函数抄写幻觉与未闭合代码块），并以 `1` 次贪婪解码（$T=0$）加 `39` 次高温采样（$T=0.8$，跨 4 组定位各采 10 份）共生成 **40 份候选补丁**。
3. **阶段三：非回归测试剔除 + 合成复现测试 + 去文档字符串 AST 规范化投票（Patch Validation，`rerank.py` & `postprocess_data.py`）**：
   - **回归测试清洗与保底**：先跑原仓库已有通过测试，但修复新需求有时必须合法修改旧行为——因此先让 LLM 从既有通过测试名中剔除“可能随本次修复合法变更的非回归测试”，保留纯回归测试集并只留**回归失败数最少（`min_tests`）**的候选补丁（解决率从 `25.67%` 升至 `27.00%`）；
   - **零样本合成复现测试（Reproduction Test）**：现实中刚提的 GitHub Issue 并没有现成的触发测试！`Agentless` 采样生成多份独立复现脚本，**先在打补丁前的原始仓库上实跑，仅保留能稳定打印 `Issue reproduced` 的有效测试并投票选出代表测试**；随后在候选补丁上运行该测试，仅保留打印 **`Issue resolved`** 的补丁（若因合成测试不完美导致无一补丁通过，则自动优雅回退至回归测试幸存池，见 `rerank.py` 第 198–204 行），一举将解决率从 `27.00%` 拉升至 **`32.00%`**（Table 4 贡献最大的单项机制）；
   - **AST 反解析去噪多数投票（`normalize_patch`）**：高温采样出的正确补丁在空格、换行、注释和 Docstring 上千差万别，若直接按原始 Diff 字符串计数投票，正确解的票数会被拆得七零八落！`postprocess_data.py` 对打补丁前后的源码分别执行 `ast.parse` $\to$ `remove_comments_and_docstrings`（遇到仅靠 Docstring 占位的空类/空函数体捕获 `SyntaxError` 自动回退保留原 AST）$\to$ `ast.unparse` 还原为唯一规范化源码，再做标准 Diff 统计频次（平票按首次采样下标 `-first_appear_idx` 决胜）。

#### 3.2 四大软件工程自动化范式对比与真实工程选型边界

| 架构范式 | 代表系统 | 仓库定位与导航机制 | 修改与状态控制 | 验证与自纠方式 | 适用甜点区与结构性边界 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **受约束三阶段管线** | **Agentless** | 目录树提示 + 过滤嵌入 + AST `Skeleton` | 无状态单轮生成 `Search/Replace` | 离线批量合成复现测试 + AST 规范化投票 | 单题极省（`<$1`）、无循环发散；**难以应对需运行环境动态探查或跨十余子系统的复杂变更** |
| **程序分析驱动检索** | **AutoCodeRover** (`ISSTA 2024`) | AST 类/方法级结构搜索 API + 频谱故障定位（SBFL） | 基于聚焦 AST 上下文生成补丁 | 依托既有测试套件覆盖率反馈迭代 | 利用测试执行频谱精准缩圈；强依赖仓库原本具备高覆盖可运行测试集 |
| **ACI 护栏自主循环** | **SWE-agent** / **Claude Code** | Agentic Search（受限 `Grep/Glob` + `100` 行视口） | 交互式多步编辑 + **增量 Linter 原子回滚 / 唯一锚点替换** | 循环内自主写复现脚本、跑测试看报错实时 debug | 能处理未知环境排障、依赖安装与多文件联动自纠；长轨迹成本高且需严控上下文折叠 |
| **拓扑地图增强协作** | **Aider (`RepoMap`)** | `Tree-sitter` 引用图 + **Personalized PageRank** 二分截断 | 会话挂载焦点文件 + `Search/Replace` / Unified Diff | 每次编辑后自动触发 Lint 与测试命令并将报错喂回 | 兼顾全库跨模块调用感知与人机结对低延迟；超大规模动态反射/宏生成边需结合运行时搜索 |

```text
工业级 Coding Agent 全链路协同架构（结合静态拓扑感知、ACI 防错编辑与运行时验证）：

  [全局拓扑感知层：Aider RepoMap]
    Tree-sitter 抽取全库 def/ref ──► 构建带命名/多定义惩罚与 √freq 阻尼的 MultiDiGraph
                                ──► 以会话活跃文件为锚点跑 Personalized PageRank + 15% 容差二分截断注入紧凑签名树

  [交互防错执行层：SWE-agent ACI]
    受限搜索 (≤50 条防刷屏) + 100 行滑窗阅读 ──► 编辑前快照 pre_edit_lint
                                            ──► 写入候选并按 ΔL 位移映射历史告警: 若存在 E_new 立即 undo_edit 原子回滚!
                                            ──► 历史折叠: 仅保留最近 5 步完整观测，早期步骤压成单行摘要防注意力稀释

  [测试时扩展与验证层：Agentless 思想融合]
    先在原库生成并校验输出 "Issue reproduced" 的复现测试 ──► 采样候选修复补丁 ──► 回归测试保底 + 复现测试筛选 + AST 规范化共识决胜
```

---

### 4. 可运行 Python 3 标准库仿真：ACI 增量 Linter 原子回滚、RepoMap 个性化 PageRank 与 Agentless AST 投票

以下脚本仅使用 Python 3 标准库（`ast`、`difflib`、`math`、`collections`、`typing`），端到端复现并断言核验了：（1）`SWE-agent` 编辑器守卫如何按行数净增量 $\Delta L$ 平移存量错误行号，既精准拦截并回滚新引入的缩进错误，又合法放行带历史未定义符号老文件的干净扩容修改；（2）`Aider RepoMap` 融合命名激励、`> 5` 处多定义泛化惩罚与 $\sqrt{\text{freq}}$ 阻尼的个性化 PageRank 如何将业务鉴权符号压过调用 25 次的日志工具 `info`（超 `400x` 抑制比），并通过 `15%` 容差二分查找精确卡入 Token 预算；（3）`Agentless` 如何利用复现测试筛除跑过回归集但未修 Bug 的伪补丁，并通过去 Docstring 的 `ast.parse + ast.unparse` 规范化将 3 份排版各异的等价修复凝聚为共识胜出者：

```python
import ast
import difflib
import math
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple


def swe_agent_lint_gated_edit(
    lines: List[str],
    pre_errors: List[Tuple[int, int, str]],
    edit_range_1idx: Tuple[int, int],
    replacement_lines: List[str],
    post_errors_raw: List[Tuple[int, int, str]],
) -> Tuple[bool, List[str], List[Tuple[int, int, str]]]:
    """SWE-agent ACI windowed_edit_linting: shift pre-existing errors & atomic rollback."""
    s_1, e_1 = edit_range_1idx
    s_0, e_0 = s_1 - 1, e_1 - 1
    candidate = lines[:s_0] + replacement_lines + lines[e_0 + 1 :]
    delta = len(replacement_lines) - (e_0 - s_0 + 1)

    shifted_pre: List[Tuple[int, int, str]] = []
    for ln, col, prob in pre_errors:
        if ln < s_1:
            shifted_pre.append((ln, col, prob))
        elif s_1 <= ln <= e_1:
            continue  # Errors inside the replaced span are never auto-ignored
        else:
            shifted_pre.append((ln + delta, col, prob))

    new_errors = [
        err for err in post_errors_raw if (err not in shifted_pre and err[0] >= s_1)
    ]
    if new_errors:
        return False, list(lines), new_errors
    return True, candidate, []


def aider_repomap_rank_and_budget(
    files: List[str],
    defs_by_ident: Dict[str, Set[str]],
    refs_by_ident: Dict[str, List[str]],
    chat_files: Set[str],
    mentioned_idents: Set[str],
    token_cost_per_tag: Dict[Tuple[str, str], int],
    max_map_tokens: int,
    alpha: float = 0.85,
) -> Tuple[List[Tuple[str, str, float]], List[Tuple[str, str]], int]:
    """Aider RepoMap: weighted reference MultiDiGraph + Personalized PageRank + 15% binary search."""
    p_base = 100.0 / len(files)
    pers: Dict[str, float] = {}
    for fn in files:
        score = p_base if fn in chat_files else 0.0
        stem = fn.rsplit("/", 1)[-1].split(".")[0]
        if stem in mentioned_idents:
            score += p_base
        if score > 0.0:
            pers[fn] = score
    p_sum = sum(pers.values())
    p_vec = {fn: pers.get(fn, 0.0) / p_sum for fn in files} if p_sum > 0 else {fn: 1.0 / len(files) for fn in files}

    # Build MultiDiGraph edges: (src -> dst, ident, weight)
    out_edges: Dict[str, List[Tuple[str, str, float]]] = defaultdict(list)
    for ident, definers in defs_by_ident.items():
        if ident not in refs_by_ident:
            for d in definers:
                out_edges[d].append((d, ident, 0.1))
            continue
        mul = 1.0
        is_styled = ("_" in ident and any(c.isalpha() for c in ident)) or (
            any(c.isupper() for c in ident) and any(c.islower() for c in ident)
        )
        if ident in mentioned_idents:
            mul *= 10.0
        if is_styled and len(ident) >= 8:
            mul *= 10.0
        if ident.startswith("_"):
            mul *= 0.1
        if len(definers) > 5:
            mul *= 0.1
        for ref_fn, freq in Counter(refs_by_ident[ident]).items():
            use_mul = mul * (50.0 if ref_fn in chat_files else 1.0)
            w = use_mul * math.sqrt(freq)
            for def_fn in definers:
                out_edges[ref_fn].append((def_fn, ident, w))

    # Power iteration for Personalized PageRank (dangling = personalization)
    ranks = dict(p_vec)
    for _ in range(80):
        nxt = {fn: (1.0 - alpha) * p_vec[fn] for fn in files}
        dangling_mass = sum(ranks[fn] for fn in files if not out_edges[fn])
        for fn in files:
            nxt[fn] += alpha * dangling_mass * p_vec[fn]
        for src, edges in out_edges.items():
            tot_w = sum(w for _, _, w in edges)
            if tot_w > 0.0:
                for dst, _, w in edges:
                    nxt[dst] += alpha * ranks[src] * (w / tot_w)
        if sum(abs(nxt[fn] - ranks[fn]) for fn in files) < 1e-11:
            ranks = nxt
            break
        ranks = nxt

    # Distribute file rank across outgoing edges to (dst_file, ident)
    ranked_defs: Dict[Tuple[str, str], float] = defaultdict(float)
    for src, edges in out_edges.items():
        tot_w = sum(w for _, _, w in edges)
        if tot_w > 0.0:
            for dst, ident, w in edges:
                ranked_defs[(dst, ident)] += ranks[src] * (w / tot_w)

    ordered = [
        (dst, ident, sc)
        for (dst, ident), sc in sorted(ranked_defs.items(), key=lambda x: (-x[1], x[0]))
        if dst not in chat_files
    ]

    # Binary search prefix length with 15% tolerance matching Aider repomap.py
    lo, hi = 0, len(ordered)
    mid = min(max_map_tokens // 25, len(ordered))
    best_prefix: List[Tuple[str, str]] = []
    best_tokens = 0
    while lo <= hi:
        cand_tags = [(d, i) for d, i, _ in ordered[:mid]]
        toks = sum(token_cost_per_tag[t] for t in cand_tags)
        pct_err = abs(toks - max_map_tokens) / max_map_tokens
        if (toks <= max_map_tokens and toks > best_tokens) or pct_err < 0.15:
            best_prefix, best_tokens = cand_tags, toks
            if pct_err < 0.15:
                break
        if toks < max_map_tokens:
            lo = mid + 1
        else:
            hi = mid - 1
        mid = (lo + hi) // 2

    return ordered, best_prefix, best_tokens


def _strip_docstrings_ast(code: str) -> str:
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
                and len(node.body) > 1
            ):
                node.body = node.body[1:]
    return ast.unparse(tree)


def agentless_ast_normalize_and_select(
    orig_code: str,
    candidates: List[Tuple[str, int, bool]],
) -> Tuple[int, str, Counter]:
    """Agentless rerank.py: regression min-filter -> repro filter (w/ fallback) -> AST majority vote."""
    norm_keys: List[str] = []
    for new_code, _, _ in candidates:
        old_clean = _strip_docstrings_ast(orig_code)
        new_clean = _strip_docstrings_ast(new_code)
        diff_lines = list(
            difflib.unified_diff(
                old_clean.splitlines(), new_clean.splitlines(), lineterm="", n=2
            )
        )
        norm_keys.append("\n".join(diff_lines).strip())

    min_reg = min(reg_fails for _, reg_fails, _ in candidates)
    surviving = [
        idx
        for idx, (_, reg_fails, repro_ok) in enumerate(candidates)
        if norm_keys[idx] and reg_fails == min_reg and repro_ok
    ]
    if not surviving:
        surviving = [
            idx
            for idx, (_, reg_fails, _) in enumerate(candidates)
            if norm_keys[idx] and reg_fails == min_reg
        ]

    votes: Counter = Counter()
    first_idx: Dict[str, int] = {}
    for idx in surviving:
        k = norm_keys[idx]
        votes[k] += 1
        if k not in first_idx:
            first_idx[k] = idx

    winner_idx = max(surviving, key=lambda idx: (votes[norm_keys[idx]], -first_idx[norm_keys[idx]]))
    return winner_idx, norm_keys[winner_idx], votes


# --- 1. SWE-agent Linter-Gated Edit & Pre-existing Error Line Shift ---
orig_file = ["def calc(x):", "    y = x + 1", "    return y", "z = legacy_undef + 1"]
pre_errs = [(4, 5, "F821 undefined name 'legacy_undef'")]

# Bad edit introduces indentation error on line 2 AND shifts legacy_undef down to line 5
ok_bad, after_bad, errs_bad = swe_agent_lint_gated_edit(
    orig_file,
    pre_errs,
    edit_range_1idx=(2, 2),
    replacement_lines=["    y = x * 2", "      bad_indent = 1"],
    post_errors_raw=[
        (3, 7, "E113 unexpected indentation"),
        (5, 5, "F821 undefined name 'legacy_undef'"),
    ],
)
assert not ok_bad and after_bad == orig_file
assert errs_bad == [(3, 7, "E113 unexpected indentation")]

# Clean 2-line expansion shifts legacy_undef to line 5 -> recognized as pre-existing -> accepted!
ok_good, after_good, errs_good = swe_agent_lint_gated_edit(
    orig_file,
    pre_errs,
    edit_range_1idx=(2, 2),
    replacement_lines=["    step = x * 2", "    y = step + 1"],
    post_errors_raw=[(5, 5, "F821 undefined name 'legacy_undef'")],
)
assert ok_good and len(after_good) == 5 and errs_good == []

# --- 2. Aider RepoMap Weighted PageRank vs Ubiquitous Utility Hub ---
repo_files = ["app/router.py", "auth/token_verifier.py", "core/session.py", "utils/log.py", "utils/t1.py", "utils/t2.py", "utils/t3.py", "utils/t4.py", "utils/t5.py", "utils/t6.py"]
defs = {
    "verify_jwt_signature": {"auth/token_verifier.py"},
    "load_user_session": {"core/session.py"},
    "info": {"utils/log.py", "utils/t1.py", "utils/t2.py", "utils/t3.py", "utils/t4.py", "utils/t5.py", "utils/t6.py"},
    "_internal_helper": {"core/session.py"},
}
refs = {
    "verify_jwt_signature": ["app/router.py"] * 2 + ["core/session.py"],
    "load_user_session": ["app/router.py"],
    # Ubiquitous short utility 'info' called 25 times across repo, defined in 7 files (>5 penalty!)
    "info": ["app/router.py"] * 9 + ["core/session.py"] * 16,
    "_internal_helper": ["app/router.py"] * 4,
}
tag_tokens = {
    ("auth/token_verifier.py", "verify_jwt_signature"): 45,
    ("core/session.py", "load_user_session"): 42,
    ("core/session.py", "_internal_helper"): 35,
    ("utils/log.py", "info"): 25,
    ("utils/t1.py", "info"): 25,
    ("utils/t2.py", "info"): 25,
    ("utils/t3.py", "info"): 25,
    ("utils/t4.py", "info"): 25,
    ("utils/t5.py", "info"): 25,
    ("utils/t6.py", "info"): 25,
}
ordered_defs, selected_tags, used_toks = aider_repomap_rank_and_budget(
    repo_files,
    defs,
    refs,
    chat_files={"app/router.py"},
    mentioned_idents={"verify_jwt_signature"},
    token_cost_per_tag=tag_tokens,
    max_map_tokens=95,
)
assert ordered_defs[0][:2] == ("auth/token_verifier.py", "verify_jwt_signature")
assert ordered_defs[1][:2] == ("core/session.py", "load_user_session")
# High-frequency 'info' is heavily suppressed below domain symbols despite 25 raw calls
info_score = dict(((d, i), s) for d, i, s in ordered_defs)[("utils/log.py", "info")]
assert ordered_defs[0][2] / info_score > 100.0
assert selected_tags == [
    ("auth/token_verifier.py", "verify_jwt_signature"),
    ("core/session.py", "load_user_session"),
] and used_toks == 87

# --- 3. Agentless AST Patch Normalization & Test-Filtered Majority Voting ---
orig_src = "def parse_port(val):\n    return int(val)\n"
# 3 semantically identical fixes formatted differently vs 2 identical buggy patches that fail repro
patch_samples = [
    # Sample 0: wrong fix (passes regression, fails reproduction)
    ("def parse_port(val):\n    return int(val or 80)\n", 0, False),
    ("def parse_port(val):\n    return int(val or 80)\n", 0, False),
    # Sample 2: correct fix style A (extra comment + spacing)
    ("def parse_port(val):\n    # strip whitespace and validate\n    v = val.strip()\n    return int(v) if v else 8080\n", 0, True),
    # Sample 3: correct fix style B (docstring + compact formatting -> identical AST!)
    ('def parse_port(val):\n    """Parse port safely."""\n    v=val.strip()\n    return int(v) if v else 8080\n', 0, True),
    # Sample 4: correct fix style C (trailing blank lines)
    ("def parse_port(val):\n    v = (val).strip()\n    return int(v) if v else 8080\n\n", 0, True),
    # Sample 5: breaks 2 existing regression tests
    ("def parse_port(val):\n    return 8080\n", 2, True),
]
win_idx, win_norm, vote_counts = agentless_ast_normalize_and_select(orig_src, patch_samples)
# Raw string Counter would see 2 votes for wrong fix (Samples 0,1) vs 1 vote each for Samples 2,3,4;
# Reproduction filtering + AST normalization collapses Samples 2,3,4 into a 3-vote consensus winner (idx 2)!
raw_votes = Counter(code for code, _, _ in patch_samples)
assert raw_votes.most_common(1)[0][1] == 2  # Wrong fix leads raw text count!
assert win_idx == 2 and vote_counts[win_norm] == 3

print(
    f"SWE-agent ACI Edit Guard: bad_edit_accepted={ok_bad} (new_err={errs_bad[0][2]}), "
    f"clean_expansion_accepted={ok_good} (legacy F821 shifted 4->5 & ignored)"
)
print(
    f"Aider RepoMap PageRank: top1={ordered_defs[0][0]}::{ordered_defs[0][1]} ({ordered_defs[0][2]:.4f}) vs "
    f"utils/log.py::info ({info_score:.5f}, {ordered_defs[0][2] / info_score:.0f}x suppression) | "
    f"budget_selected={len(selected_tags)} tags ({used_toks}/95 tokens)"
)
print(
    f"Agentless Patch Selection: raw_top_count={raw_votes.most_common(1)[0][1]} (buggy patch) -> "
    f"repro+AST_normalized_winner=sample#{win_idx} (consensus_votes={vote_counts[win_norm]}/3)"
)
print("All Coding Agent ACI, RepoMap PageRank, and Agentless validation checks passed.")
```

```text
SWE-agent ACI Edit Guard: bad_edit_accepted=False (new_err=E113 unexpected indentation), clean_expansion_accepted=True (legacy F821 shifted 4->5 & ignored)
Aider RepoMap PageRank: top1=auth/token_verifier.py::verify_jwt_signature (0.5106) vs utils/log.py::info (0.00115, 446x suppression) | budget_selected=2 tags (87/95 tokens)
Agentless Patch Selection: raw_top_count=2 (buggy patch) -> repro+AST_normalized_winner=sample#2 (consensus_votes=3/3)
All Coding Agent ACI, RepoMap PageRank, and Agentless validation checks passed.
```

---

## 延伸 / 追问

**追问 1：在现代生产级 Coding Agent（如 Claude Code、Cursor、Cline）中，为什么仓库探索普遍收敛为“Agentic Search（`Glob / Grep / Read`）+ 轻量拓扑图”，而不是给每个本地项目强绑一套重型向量数据库 RAG？**
1. **零索引陈旧度与精确符号边界**：软件开发过程中分支切换（`git checkout / rebase`）和未提交本地修改每秒都在发生，向量索引极易因异步滞后返回已删除或行号错位的旧代码，诱发编辑冲突；而基于 `ripgrep` 的正则/字面量搜索在百万行仓库中仅需数十毫秒即可返回 100% 实时精确字节，配合 `Tree-sitter` 按需缓存即可零成本感知最新 AST。
2. **多跳因果追踪优于单跳语义相似**：排查 Bug 往往需要沿着“报错字符串 $\to$ 抛出异常函数 $\to$ 调用栈上游传参处 $\to$ 类型定义文件”做精确多跳推理。向量余弦相似度擅长找“长得像的代码”，却常常漏掉名字毫无字面相似但存在调用契约的关键上游模块；将 `RepoMap` 的全局调用骨架与模型自主发起的多轮受限 `Grep` 结合，兼顾了冷启动模糊意图召回与确定性调用链追踪。

**追问 2：`SWE-bench`（含 `Lite` 与 `Verified`）的高分能否直接等同于真实企业研发生产力？评测与榜单提分背后有哪些必须警惕的局限性？**
1. **基准分布偏差与题面泄露**：`Agentless` 论文（§6.1 Figure 8）对 `SWE-bench Lite` 300 题做了人工逐题审计，发现其中 `4.3%` 的 Issue 描述里其实直接贴出了标准修复代码，另有 **`10.0%` 的题目信息严重缺失**（例如测试强依赖题面根本未提及的特定新增函数名或精确报错文案，哪怕底层逻辑完全修对也会判错，据此清洗出 `SWE-bench Lite-S`，后续 OpenAI 亦联合人工标注推出 `SWE-bench Verified`）。
2. **单仓库封闭修复 vs 真实 SDLC 鸿沟**：`SWE-bench` 考察的是“给定静态 Python 仓库快照 + 明确单 Issue + 隐藏黄金单测”的封闭修复能力；而真实企业工程包含跨微服务契约对齐、模糊需求澄清、数据库迁移向后兼容、性能回归压测以及长期可维护性（避免堆砌防御性 `try/except` 糊弄过单测）。因此工业界评估 Coding Agent 必须同时监控补丁合并留存率、人类二次返工行数与线上回归故障率。

**追问 3：如果要把 `Agentless` 的“低成本高并发采样投票”与 `SWE-agent` 的“交互式环境反馈”结合起来，工业界高阶推理时扩展（Test-Time Compute Scaling）该怎么设计？**
1. **先交互建锚点，再并行采样多样性补丁**：面对复杂未知仓库，先用轻量受约束的 ACI 循环运行少量探查步，在真实容器内跑通环境并定位出一份能在未修复态稳定复现故障的测试脚本（将模糊自然语言需求转化为确定性可执行 Verifier）。
2. **执行引导的树搜索 / Best-of-$N$ 归一化重排**：围绕已验证的故障上下文，并行分支采样多条独立修复轨迹（跨不同温度或不同提示视角），先用增量 Linter、既存回归集与复现脚本做硬门禁过滤，对同时过关的多份补丁先做 AST 规范化聚合统计共识度，最后仅将排名前 2~3 的语义异构代表补丁交由独立 Code Review 模型比较边界完备性与改动最小性，用远低于盲目串行百步循环的延迟实现高可靠交付。

---

## 常见误区

- **误区一：“给大模型挂载一个什么都能干的 root Bash 终端最通用、上限最高；专门封装带窗口和 Linter 限制的文件查看/编辑工具只会束缚模型手脚。”**
  事实：**无护栏的自由终端对自回归模型而言是高熵错误放大器！** `SWE-agent` 消融实验证实，去掉内置 Linter 或退回裸 Shell 编辑会让解决率暴跌 `3.0~7.7` 个百分点，一次吐出整份大文件比 `100` 行滑动窗口反而低 `5.3` 个百分点。而且编辑器的 Linter 守卫绝不能粗暴拦截全部告警，必须按行数净增量 $\Delta L$ 平移豁免历史存量错误并支持原子回滚，否则在真实存量代码库中寸步难行。
- **误区二：“构建代码库 RepoMap 时，直接统计哪些函数被调用次数最多，或者跑一遍标准无偏 PageRank 取排名最高的前几个文件全文拼进 Prompt 就够了。”**
  事实：**朴素调用频次和无偏全局 PageRank 会被 `logger.info`、`len`、`Config` 等全库通用底层工具彻底霸榜！** `Aider RepoMap` 必须同时依赖个性化重启锚点（聚焦当前会话关联模块）、$\sqrt{\text{freq}}$ 平方根阻尼、`> 5` 处多定义泛化惩罚（`0.1x`），并将文件节点秩按出边权重细分摊到具体符号定义，最后通过二分查找压缩成仅含签名的 AST 骨架，才能在千元级 Token 预算内精准呈现业务核心依赖。
- **误区三：“对候选代码补丁做 Self-Consistency 多数投票时，直接按模型生成的原始 Diff 文本统计出现次数即可；选修复方案只要原仓库单测全绿就说明修对了。”**
  事实：**高温采样下语义完全等价的代码在注释、Docstring、括号和空行上几乎每次都不同，原始字符串投票会把正确解拆成一盘散沙；且原仓库存量单测全是回归测试（Regression Tests），根本不包含针对当前新报 Bug 的触发断言，甚至连空补丁都能 100% 跑绿原单测！** 必须合成在原库上验证能触发故障的复现测试（Reproduction Test）做正向筛选，并经 `ast.parse + ast.unparse` 剥离表层排版差异后再执行共识投票。

---

## 参考

- 选题线索：[yibo365/agent-camp（`vertical/coding-agent.md` 编程 Agent 面试深挖）](https://github.com/yibo365/agent-camp/blob/0f435cc048b4c5bb7624283f1a41a36595ed17c2/vertical/coding-agent.md)（固定 commit `0f435cc0`）与 [agentpatterns-ai/website（`patterns/agent-design/agentless-vs-autonomous.md`）](https://github.com/agentpatterns-ai/website/blob/642ed4ac1bc6be8e0debdee24c0fc330fecff453/patterns/agent-design/agentless-vs-autonomous.md)（固定 commit `642ed4ac`），结合原论文与官方开源源码核实扩展。
- SWE-agent 论文与官方源码：Yang et al., [SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering (NeurIPS 2024)](https://arxiv.org/abs/2405.15793)（`arXiv:2405.15793v3`，§3 Agent-Computer Interface Design, §5 Table 3 Interface Ablations）；官方仓库 [SWE-agent/SWE-agent (`tools/windowed_edit_linting/bin/edit`, `tools/windowed/lib/flake8_utils.py`, `tools/edit_anthropic/config.yaml`)](https://github.com/SWE-agent/SWE-agent/blob/3ea751c087f32b16e039a2233dd6eefecef325d5/tools/windowed/lib/flake8_utils.py)（固定 commit `3ea751c0`）。
- Aider RepoMap 官方架构源码：Gauthier, [Aider-AI/aider (`aider/repomap.py` MultiDiGraph edge weighting, Personalized PageRank & binary-search token budgeting)](https://github.com/Aider-AI/aider/blob/5dc9490bb35f9729ef2c95d00a19ccd30c26339c/aider/repomap.py)（固定 commit `5dc9490b`）。
- Agentless 与 AutoCodeRover 论文及源码：Xia et al., [Agentless: Demystifying LLM-based Software Engineering Agents](https://arxiv.org/abs/2407.01489)（`arXiv:2407.01489v2`，§3 Three-Phase Localization/Repair/Validation, §5.2 Tables 2–4 Ablations, §6.1 Problem Classification）；官方实现 [OpenAutoCoder/Agentless (`agentless/repair/rerank.py`, `agentless/util/postprocess_data.py`)](https://github.com/OpenAutoCoder/Agentless/blob/5ce5888b9f149beaace393957a55ea8ee46c9f71/agentless/repair/rerank.py)（固定 commit `5ce5888b`）；Zhang et al., [AutoCodeRover: Autonomous Program Improvement (ISSTA 2024)](https://arxiv.org/abs/2404.05427)（`arXiv:2404.05427v3`，核查日期：2026-12-14）。
