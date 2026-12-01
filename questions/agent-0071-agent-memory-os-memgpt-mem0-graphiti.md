---
id: agent-0071
title: 类操作系统与时序图谱 Agent 记忆架构（MemGPT / Letta、Mem0 与 Zep / Graphiti）是如何通过虚拟上下文分页、双阶段增量巩固与双时态边失效突破被动 RAG 瓶颈的？
category: agent
tags: [memgpt, letta, mem0, graphiti, temporal-knowledge-graph, agent-memory]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开 AI Agent 面试题库（adongwanai/AgentGuide 与 bcefghj/ai-agent-interview-guide 记忆架构高频题）扩展改编；MemGPT（arXiv:2310.08560）、Mem0（arXiv:2504.19413）、Zep / Graphiti（arXiv:2501.13956）、Generative Agents（arXiv:2304.03442）及官方源码核实（见参考）
status: published
updated: 2026-12-02
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-02
    updated: 2026-12-02
---

## 问题

在跨数周乃至数月的长周期智能体应用中，单纯依赖扩容上下文窗口或“每次把对话切片塞进向量库再 Top-$K$ 召回”的传统静态 RAG，会面临注意力中间塌陷、陈旧事实与新状态自相矛盾以及无法回答时序演变问题等系统性缺陷。工业界主流生产级记忆架构演化出三条代表性技术路线：**类操作系统虚拟上下文管理（MemGPT / Letta）**、**双阶段增量记忆抽取与巩固层（Mem0 / $\text{Mem0}^g$）** 以及 **双时态动态知识图谱（Zep / Graphiti）**。围绕从 **主动内存分页调度 $\to$ 在线冲突巩固与双时态建模 $\to$ 多因子与多子图检索融合** 的工程机制，请回答以下三个递进问题：

1. **MemGPT / Letta 的虚拟上下文（Virtual Context）与事件驱动控制流**：MemGPT 如何将有限 Prompt Window 划分为只读系统指令、可读写工作上下文（Working / Core Memory）与带递归摘要的 FIFO 队列，并与外部 Recall / Archival Storage 协同工作？其 `Queue Manager` 在 `70%` 内存压力告警（Memory Pressure Warning）与 `100%` 队列冲刷（Queue Flush）时如何配合函数自编辑工具防止关键约束丢失？`request_heartbeat=true` 与 `yield` 如何实现多步链式页面换入（Page-in）？
2. **Mem0 双阶段巩固管线与 Zep / Graphiti 双时态（Bi-Temporal）知识图谱**：Mem0 在摄入新对话对 $(m_{t-1}, m_t)$ 时，如何结合异步全局摘要与近期滑动窗口抽取候选事实，并通过工具调用决策 `ADD / UPDATE / DELETE / NOOP`？当业务需要保留完整状态变迁史（如“2022 年用户住在哪里” vs “现在住在哪里”）时，为什么物理 `DELETE` 会丢失时间因果，而 Graphiti 如何利用三级子图（Episode / Semantic Entity / Community）与四时间戳双时态模型（有效时间轴 $T: t_{\text{valid}}, t_{\text{invalid}}$ 与事务时间轴 $T': t'_{\text{created}}, t'_{\text{expired}}$）实现非破坏性边失效（Edge Invalidation）？
3. **混合记忆检索评分与架构选型权衡**：请对比 **Generative Agents** 的三因子检索公式（相关性、指数衰减近期性、重要性及候选集 Min-Max 归一化）与 **Graphiti** 的 `Search`（Cosine + BM25 + 图上 $n$-hop BFS）$\to$ `Reranker`（RRF / MMR / Episode-Mentions / Node-Distance / Cross-Encoder）$\to$ `Constructor` 三段流水线，并给出高并发多租户场景下 MemGPT、Mem0 与 Graphiti 的延迟、Token 成本与一致性选型边界。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-02

**现代生产级 Agent 记忆架构的本质，是将记忆从“被动追加的静态文本切片”升级为“具备主动换页调度、增量语义整合与时间区间有效性的状态管理系统”：（1）上下文运行时调度上，`MemGPT / Letta` 借鉴操作系统虚拟内存分层，将有限上下文窗口视为物理内存（RAM），拆分为静态系统指令、常驻读写块 `Core / Working Memory` 与首部挂载递归摘要的 `FIFO Queue`，在触及 `70%` 告警水位时向队列注入系统中断提醒模型主动调用 `core_memory_append/replace` 或 `archival_memory_insert` 抢救关键事实，触及 `100%` 冲刷水位时驱逐最老的约 `50%` 消息压缩进递归摘要并保留在外部 `Recall Storage`，同时靠 `request_heartbeat=true` 驱动多跳检索链式换页；（2）在线抽取与冲突演化上，`Mem0` 采用“异步摘要 $S$ + 近 $m$ 轮窗口”双上下文抽取显著事实，再检索 Top-$s$ 相似旧记忆交由 LLM 函数调用执行 `ADD / UPDATE / DELETE / NOOP` 原地消解冗余，而 `Zep / Graphiti` 则针对历史追溯痛点构建 `Episode—Entity—Community` 三层动态图谱，在语义边上维护世界有效时间 $[t_{\text{valid}}, t_{\text{invalid}})$ 与系统事务时间 $[t'_{\text{created}}, t'_{\text{expired}})$ 双时态四元组——新事实与旧事实在有效期内冲突时仅将旧边置 $t_{\text{invalid}} = t_{\text{valid}}^{\text{new}}$ 并标记 $t'_{\text{expired}}$，实现非破坏性历史保留与任意时间切片查询；（3）检索融合与工程落地上，单流记忆依赖相关性、指数时间衰减与重要性的归一化加权避免“近期闲聊淹没早期硬约束”，图谱记忆则结合向量余弦、BM25 与以近期事件为种子的图上 BFS 配合图距离/提及频次重排，工程上需按“是否要求 Agent 自治多跳推理、超低 P95 在线延迟或严格时点审计”组合选型。**

在展开三种架构细节前，建议先结合题库内已有相关题目建立基础坐标系：关于长短期记忆的基础分层、通用写回衰减与用户显式冲突交互策略，请参阅 [agent-0011](agent-0011-long-short-term-memory.md)、[agent-0028](agent-0028-long-term-memory-writeback-decay-conflict.md) 与 [agent-0048](agent-0048-user-memory-conflict-resolution.md)；关于不破坏底层 KV Cache 前缀命中率的上下文压缩布局，请参阅 [agent-0043](agent-0043-kv-cache-friendly-context-compression.md)；关于静态文档级 GraphRAG / RAPTOR 树聚类与多路检索分数融合（RRF / DBSF）的数学性质，请参阅 [rag-0040](rag-0040-raptor-vs-graphrag-query-types.md) 与 [rag-0049](rag-0049-splade-learned-sparse-hybrid-fusion-rrf-dbsf.md)。

---

### 1. MemGPT / Letta：虚拟上下文分页（Virtual Context Paging）与心跳控制流

#### 1.1 主上下文（RAM）三段式布局与双层外存（Disk）

传统对话系统在上下文溢出时要么暴力截断头部，要么全量重做有损摘要。Packer et al.（UC Berkeley, `arXiv:2310.08560`）提出的 **MemGPT**（现演进为 **Letta**）从认知架构 CoALA（`arXiv:2309.02427`）的工作记忆/长期记忆二分法与传统 OS 虚拟内存管理中汲取灵感，严格隔离**主上下文（Main Context，即每次送入 LLM 推理的 Prompt Tokens）**与**外部上下文（External Context，需显式函数调用换入的持久化数据库）**：
1. **主上下文连续三分区**：
   - **System Instructions（只读内核区）**：固化控制流协议、各级存储语义边界及内存管理函数 Schema（静态前缀亦利于命中推理引擎 Prefix Cache）；
   - **Working / Core Memory（常驻可读写寄存器块）**：定长非结构化文本块（如 `persona` 与 `human` 块，或 Letta 中带字符配额校验的路径块 `/memories/...`），每次推理均完整出现在 Prompt 中，**仅允许 Agent 自身通过 `core_memory_append`、`core_memory_replace`（精确子串匹配防误改）或 `rethink_memory` 工具原地编辑**；
   - **FIFO Queue（滚动消息窗口）**：按时间顺序存放用户/助手对话、系统告警及工具调用输入输出，其中**队列槽位 `index 0` 固定存储一条对历史已驱逐消息生成的递归摘要（Recursive Summary）**。
2. **双层外部存储**：
   - **Recall Storage（情景日志库）**：全量落盘每一条原始消息与工具事件，支持按关键词、语义混合检索与精确 ISO-8601 时间窗口过滤（`conversation_search`），检索命中后追加至 FIFO 队尾完成“缺页换入（Page-in）”；
   - **Archival Storage（语义归档库）**：面向长文档切片、跨会话提炼事实与会议纪要的无上限向量数据库，支持带标签过滤的分页语义检索（`archival_memory_search`）与主动归档写入（`archival_memory_insert`）。

#### 1.2 两阶段内存压力中断（70% Warning / 100% Flush）与 `request_heartbeat` 链式执行

为了不让早期关键事实在窗口滚动时静默丢失，MemGPT 的 `Queue Manager` 与 `Function Executor` 设计了事件驱动的**两级水位线协议**与**自治控制流原语**：
- **`warning_token_count`（典型阈值 `70%` 窗口容量）——软中断抢救**：当拼接后的 Prompt Token 数首次越过告警线时，`Queue Manager` 不立即删消息，而是向 FIFO 队列静默注入一条对用户不可见的系统告警（`System Alert: Memory Pressure Warning`），唤醒 LLM 审视当前队列：将高价值用户偏好写入 `Working Context`，或将长篇结论沉淀至 `Archival Storage`。
- **`flush_token_count`（典型阈值 `100%` 窗口容量）——硬冲刷与递归摘要**：当总长触顶时，`Queue Manager` 从 FIFO 队列头部批量驱逐最老的一批消息（例如释放 `50%` 上下文空间），用“旧递归摘要 + 本次驱逐消息”生成新递归摘要写回 `FIFO[0]`；被驱逐的原始记录依然永久保存在 `Recall Storage` 中随时可查。
- **`request_heartbeat` 与 `yield` 控制流切换**：单次检索往往面临“第一页没查到”或“查完还需再改写 Working Memory 再回复用户”的多跳需求。MemGPT 为所有内存与业务工具注入布尔参数 `request_heartbeat`：若模型输出 `request_heartbeat=true`，执行器将工具结果追加回 FIFO 队列后**立即重新调度下一次 LLM 推理**（构成多步自治循环）；若设为默认 `false`（即 `yield`），系统则挂起处理器，直至下一个外部事件（用户新消息、定时触发器或系统告警）到达。

---

### 2. Mem0 与 Zep / Graphiti：双阶段巩固与双时态动态知识图谱

MemGPT 让主 Agent 亲自充当“内存管理员”，多步心跳带来了额外的在线推理轮次与尾延迟。面向对 P95 延迟极度敏感的生产业务，**Mem0**（`arXiv:2504.19413`）与 **Zep / Graphiti**（`arXiv:2501.13956`）将记忆下沉为解耦的**专用记忆中间件层**，但在“如何处理随时间演化甚至前后冲突的事实”上采取了截然不同的状态模型：

#### 2.1 Mem0 / $\text{Mem0}^g$：双上下文增量抽取与四动作原地巩固

Mem0 每摄入一对新交互消息 $(m_{t-1}, m_t)$，依次执行**抽取（Extraction）**与**更新（Update）**两阶段流水线：
1. **双源语境感知抽取**：若只看最新两句话，指代词（“我也对那个过敏”）会导致抽取失语；若每次重扫完整历史则成本爆炸。Mem0 组合两路轻量上下文——后台异步周期刷新的**全局会话摘要 $S$** 与**最近 $m$ 条原始消息窗口** $\{m_{t-m}, \dots, m_{t-2}\}$（论文实测默认 $m=10$），构造提示词 $P = (S, \{m_{t-m}, \dots, m_{t-2}\}, m_{t-1}, m_t)$，由轻量 LLM 提取候选显著事实集合 $\Omega = \{\omega_1, \dots, \omega_n\}$。
2. **Top-$s$ 相似召回 + Tool-Call 冲突仲裁**：对每个候选事实 $\omega_i \in \Omega$，先在向量库中检索语义最相近的 Top-$s$ 条存量记忆（默认 $s=10$），将 $(\omega_i, \text{Top-}s)$ 一并交由 LLM 通过 Function Calling 在四种原子操作中择一执行：**`ADD`**（全新独立事实）、**`UPDATE`**（用补充细节增强原条目）、**`DELETE`**（新信息直接推翻旧信息时物理移除旧条目）或 **`NOOP`**（语义等价无需改动）。其图增强变体 **$\text{Mem0}^g$** 进一步将记忆表示为有向标签图 $G=(V,E,L)$，冲突解析器在检测到矛盾关系三元组 $(v_s, r, v_d)$ 时将其标记为 `invalid` 而非物理抹除，检索时融合“实体锚点子图扩展”与“全局三元组稠密向量匹配”。

#### 2.2 Zep / Graphiti：三级层次子图与双时态（Bi-Temporal）非破坏性边失效

在金融合规、医疗随访与企业级 CRM 场景中，直接覆盖或物理 `DELETE` 旧事实会彻底摧毁时间因果链（例如用户 2021 年住北京、2024 年搬到苏州，若删掉“住北京”，则无法回答“2022 年他在哪座城市工作”）。Zep 的核心引擎 **Graphiti** 构建了动态时序知识图谱 $\mathcal{G} = (\mathcal{N}, \mathcal{E}, \phi)$：
- **三级层次子图（Hierarchical Subgraphs）**：① **Episode Subgraph $\mathcal{G}_e$** 无损存储带参考时间戳 $t_{\text{ref}}$ 的原始对话/JSON 事件，并通过双向索引边 $\mathcal{E}_e$ 关联所提取实体以支持溯源引用；② **Semantic Entity Subgraph $\mathcal{G}_s$** 存储经向量+全文混合消歧对齐的实体节点（1024 维嵌入 + 摘要）与表达事实的语义边 $\mathcal{E}_s$（限定在同实体对内做边去重以压缩搜索空间，并用预定义参数化 Cypher 写入杜绝 LLM 生成查询语法幻觉）；③ **Community Subgraph $\mathcal{G}_c$** 采用支持单步邻居多数投票**动态增量扩展**的 **Label Propagation（标签传播）** 替代静态 GraphRAG 昂贵的 Leiden 重聚类，低成本维护高层领域社区摘要。
- **双时态模型（Bi-Temporal Model）与边失效（Edge Invalidation）**：Graphiti 在每条语义事实边 $e \in \mathcal{E}_s$ 上同时追踪两条正交时间轴的**四个时间戳**——
  $$\underbrace{[t_{\text{valid}},\; t_{\text{invalid}})}_{\text{时间轴 } T\text{：客观世界事实有效期 (Valid Time)}} \qquad \times \qquad \underbrace{[t'_{\text{created}},\; t'_{\text{expired}})}_{\text{时间轴 } T'\text{：系统入库与作废事务期 (Transaction Time)}}$$
  利用消息发送时刻 $t_{\text{ref}}$，系统既能解析绝对日期也能锚定相对时间表达（如“两周前入职”）。当新摄入边 $e_{\text{new}}$ 与同实体对下的存量边 $e_{\text{old}}$ 被判定为语义互斥且有效区间重叠（如单值居住地变更且 $t_{\text{valid}}(e_{\text{old}}) < t_{\text{valid}}(e_{\text{new}})$）时，系统**绝不删除 $e_{\text{old}}$**，而是执行原子失效更新：将旧边的世界截止时间截断为新边的生效时间 $t_{\text{invalid}}(e_{\text{old}}) \leftarrow t_{\text{valid}}(e_{\text{new}})$，同时在事务轴打上作废戳 $t'_{\text{expired}}(e_{\text{old}}) \leftarrow t'_{\text{now}}$。由此系统同时具备“查最新有效状态”、“按任意历史时间点 $t \in T$ 回放世界快照”与“按事务时点 $t' \in T'$ 审计当时系统认知”三大能力。
| 架构维度 | MemGPT / Letta（OS 虚拟上下文） | Mem0 / $\text{Mem0}^g$（双阶段巩固层） | Zep / Graphiti（双时态动态知识图谱） |
| :--- | :--- | :--- | :--- |
| **核心抽象范式** | 主存（Core + FIFO）$\leftrightarrow$ 外存（Recall + Archival）分页 | 异步摘要 + 近邻窗口增量抽取 $\to$ 四动作原地合并 | 三级子图（Episode / Entity / Community）+ 双时态四时间戳 |
| **记忆更新执行者** | 主任务 Agent 自身通过工具调用与 `request_heartbeat` 自治管理 | 独立记忆层轻量 LLM（`ADD / UPDATE / DELETE / NOOP`） | 异步图构建管线（实体对齐、同实体对边去重、预定义 Cypher） |
| **状态冲突与历史追溯** | Core 块直接字符串替换，旧对话退入 Recall 需多跳主动翻查 | 基础版 `DELETE` 覆写只留最新态；$\text{Mem0}^g$ 支持边失效标记 | 原生双时态 $[t_{\text{valid}}, t_{\text{invalid}}) \times [t'_{\text{created}}, t'_{\text{expired}})$ 无损追溯 |
| **在线检索延迟特征** | 取决于心跳轮数（多跳 Page-in 产生多次串联 LLM 推理开销） | 极低在线检索延迟（单次稠密向量或实体子图查询，无重型生成） | 在线检索零 LLM 生成调用（Lucene BM25 + 向量 + 图 BFS + 重排） |

---

### 3. 混合记忆检索公式与生产选型权衡

#### 3.1 从三因子归一化加权到多子图混合搜索-重排流水线

与只看语义余弦相似度的普通文档 RAG 不同，Agent 记忆检索必须同时平衡“语义对不对”、“是不是刚发生”以及“是不是不可违背的底线约束”：
1. **Generative Agents 三因子评分（Park et al., `arXiv:2304.03442`）**：对候选记忆池中的每条记忆 $m$，联合计算相关性（查询与记忆嵌入余弦相似度）、近期性（按距上次访问小时数 $\Delta t$ 呈指数衰减 $\text{recency}(m) = \gamma^{\Delta t}$，论文取衰减底数 $\gamma = 0.995$）与重要性（写入时由评分器赋予 $1\sim 10$ 整数标度）：
   $$S(m \mid q) = \alpha_{\text{rel}} \cdot \widehat{\text{rel}}(m, q) + \alpha_{\text{rec}} \cdot \widehat{\text{rec}}(m) + \alpha_{\text{imp}} \cdot \widehat{\text{imp}}(m)$$
   **工程关键细节**：由于余弦相似度、指数衰减值与整数重要性量纲跨度差异极大，在乘以权重（标准实现取等权 $\alpha = 1$）相加前，必须在候选集上分别执行 **Min-Max 归一化** $\widehat{x}_i = \frac{x_i - \min(x)}{\max(x) - \min(x)}$ 映射至 $[0, 1]$。这保证了早期录入的满级安全禁忌（如重度食物过敏，$\widehat{\text{imp}} = 1.0$）即便时隔数百小时（$\widehat{\text{rec}} \to 0$），总分依然能压过措辞略微相近但毫无信息量的近期寒暄。
2. **Graphiti 三段式复合检索函数 $f(\alpha) = \chi(\rho(\varphi(\alpha)))$**：
   - **多路召回 $\varphi = (\varphi_{\text{cos}}, \varphi_{\text{bm25}}, \varphi_{\text{bfs}})$**：在语义边事实文本、实体名称与社区关键词上并行运行向量余弦检索与 Okapi BM25 词法检索，并创新性地引入以**近期 Episodes 提及节点为种子的 $n$-hop 图上广度优先搜索（$\varphi_{\text{bfs}}$）**，把虽无字面重合但处于同一局部会话关系网的上下游事实一并捞出；
   - **结构感知重排 $\rho$**：除经典无参数 `RRF` 与控冗余 `MMR` 外，提供两类零模型开销的图原生重排器——**`Episode-Mentions Reranker`**（按实体/事实在历史会话中的被提及频次提权，强化高频核心设定）与 **`Node-Distance Reranker`**（按距中心锚点实体如当前用户的最短图跳数重排，聚焦局部语境），高敏场景可再叠加 `Cross-Encoder` 精排；
   - **时态感知上下文组装 $\chi$**：将命中边格式化为 `FACT (Date range: t_valid - t_invalid)` 喂给生成模型，使推理侧天然具备时间有效性判别力。

```
Agent 记忆架构三大范式数据流与时态演化全链路对比：

  [MemGPT / Letta 虚拟上下文分页]
    Prompt (RAM): [System 只读] + [Working/Core 读写块] + [FIFO[0] 递归摘要 | 近期消息队列]
         │ 触达 70% Warning -> 注入系统告警 -> LLM 调 core_memory_replace / archival_insert (request_heartbeat=true)
         └─ 触达 100% Flush  -> 驱逐 50% 旧消息入递归摘要；原始流永驻 Recall DB，按需 conversation_search 换入

  [Mem0 双阶段巩固]                        [Zep / Graphiti 双时态动态图谱]
    (摘要 S + 近 m 轮 + 新对话)               Episode (t_ref) ──► 实体消歧 + 同实体对边去重 + 动态标签传播社区
         │ LLM 抽取显著事实 ω_i                    │ 检测到语义冲突且有效区间重叠: 绝不物理删除旧边!
         ▼ 向量召回 Top-s 旧记忆                   ▼ 截断旧边 t_invalid = t_valid(new), 标记事务作废 t'_expired = now
    Tool Call: ADD / UPDATE / DELETE / NOOP   Search(Cosine + BM25 + BFS) ──► Rerank(RRF/NodeDist) ──► 带有效期文本注入
```

#### 3.2 高并发多租户生产选型与隔离底线

- **何时选 MemGPT / Letta vs Mem0 vs Zep / Graphiti？** ① **长程自主研究、大文档精读、伴侣型长驻数字人**：选 **MemGPT / Letta**——Agent 需要自主决定何时翻阅原始历史日志、何时重写自身设定块；② **高并发个性化助手、电商导购、轻量用户画像同步**：选 **Mem0**——写入异步巩固，线上读取仅需单次向量/子图检索（论文在 LOCOMO 上相较全量上下文降低约 `91%` P95 延迟并节省超 `90%` Token 成本）；③ **企业客户成功、医疗健康追踪、复杂多跳时序推理**：选 **Zep / Graphiti**——双时态边失效与三子图混合检索专为动态演化的结构化+非结构化事实而设计。
- **多租户硬隔离与防记忆投毒**：无论采用哪种架构，`tenant_id / user_id / group_id` 必须作为底层存储引擎的**强制前置分区键（Partition Filter）**（如 Mem0 源码将身份键列为禁止调用方元数据伪造的保留字段，Graphiti 强制校验 `group_id`），严禁先全局 ANN 召回再在应用层过滤（会导致小租户 Top-$K$ 被大租户挤空甚至越权泄露）；同时对拟晋升入长期记忆的外部网页/工具输出须标记低信任来源，防止间接 Prompt Injection 固化为永久指令。

---

### 4. 可运行 Python 3 标准库仿真：MemGPT 水位分页、双时态边失效与三因子检索

以下标准库脚本完整仿真并断言验证了三大核心机制：（1）`MemGPT` 在 `70%` 告警水位触发自编辑保护关键过敏约束、在 `100%` 冲刷水位执行 `FIFO` 驱逐与递归摘要压缩；（2）`Graphiti` 双时态图谱对居住地变迁执行非破坏性边失效，同时通过当前查询、历史时点回放（`as_of=2022`）与事务快照审计（`tx_time=15`）；（3）`Generative Agents` 三因子 Min-Max 归一化评分避免早期高优安全规则被近期高频闲聊淹没。

```python
from dataclasses import dataclass, field
import math
from typing import Dict, List, Optional, Tuple


@dataclass
class MemGPTQueueManager:
    """OS-inspired virtual context manager (MemGPT / Letta)."""

    max_tokens: int = 100
    warn_ratio: float = 0.70
    flush_ratio: float = 1.00
    evict_fraction: float = 0.50
    system_tokens: int = 15
    working_context: Dict[str, str] = field(default_factory=lambda: {"human": ""})
    fifo_queue: List[Tuple[str, str, int]] = field(default_factory=list)
    recursive_summary_tokens: int = 5
    recall_storage: List[Tuple[str, str]] = field(default_factory=list)
    archival_storage: List[str] = field(default_factory=list)
    warned: bool = False

    def total_tokens(self) -> int:
        work_toks = sum(max(1, len(v) // 4) for v in self.working_context.values() if v)
        fifo_toks = sum(t for _, _, t in self.fifo_queue)
        return self.system_tokens + work_toks + self.recursive_summary_tokens + fifo_toks

    def ingest_event(self, role: str, text: str, tokens: int) -> List[str]:
        trace: List[str] = []
        self.fifo_queue.append((role, text, tokens))
        self.recall_storage.append((role, text))

        # 1) Memory pressure interrupt at 70% threshold -> agent self-edits before eviction
        if not self.warned and self.total_tokens() >= int(self.max_tokens * self.warn_ratio):
            self.warned = True
            trace.append(f"WARN@{self.total_tokens()}")
            # Agent responds with request_heartbeat=True to persist salient facts before yielding
            for _, msg_text, _ in self.fifo_queue:
                if "allergic:" in msg_text and msg_text not in self.working_context["human"]:
                    self.working_context["human"] = msg_text
                    trace.append("HEARTBEAT:core_memory_append->yield")

        # 2) Queue flush at 100% capacity -> evict oldest messages until ~50% budget freed
        if self.total_tokens() >= int(self.max_tokens * self.flush_ratio):
            target_evict = int(self.max_tokens * self.evict_fraction)
            evicted = 0
            while self.fifo_queue and evicted < target_evict:
                _, _, tok = self.fifo_queue.pop(0)
                evicted += tok
            self.recursive_summary_tokens = min(12, self.recursive_summary_tokens + 3)
            self.warned = False
            trace.append(f"FLUSH(-{evicted}tok)->now={self.total_tokens()}")
        return trace


@dataclass
class BiTemporalEdge:
    """Graphiti / Zep bi-temporal EntityEdge tracking world validity (T) and system ingestion (T')."""

    edge_id: str
    src: str
    rel: str
    dst: str
    t_valid: int
    t_invalid: Optional[int]
    t_created: int
    t_expired: Optional[int] = None


class TemporalMemoryGraph:
    def __init__(self) -> None:
        self.edges: List[BiTemporalEdge] = []

    def upsert_fact(
        self, edge_id: str, src: str, rel: str, dst: str, t_valid: int, t_tx: int, exclusive: bool = True
    ) -> str:
        """Mem0-style NOOP/UPDATE/INVALIDATE + Graphiti bi-temporal edge invalidation."""
        for e in self.edges:
            if (e.src, e.rel) == (src, rel) and e.t_expired is None:
                if e.dst == dst:
                    return "NOOP"
                if exclusive and (e.t_invalid is None or e.t_invalid > t_valid):
                    # Non-destructive temporal invalidation instead of physical DELETE!
                    e.t_invalid = t_valid
                    e.t_expired = t_tx
        self.edges.append(BiTemporalEdge(edge_id, src, rel, dst, t_valid=t_valid, t_invalid=None, t_created=t_tx))
        return "ADD_AND_INVALIDATE_OLD" if len(self.edges) > 1 else "ADD"

    def query_as_of(self, src: str, rel: str, world_time: int, tx_time: Optional[int] = None) -> List[str]:
        """Bi-temporal point-in-time query over valid timeline T (with optional transaction snapshot T')."""
        hits: List[str] = []
        for e in self.edges:
            if tx_time is None:
                # Latest system knowledge: examine all ingested edges using their current valid_at/invalid_at bounds
                valid_in_world = e.t_valid <= world_time and (e.t_invalid is None or world_time < e.t_invalid)
            else:
                # System audit at tx_time: only edges ingested by tx_time, before any invalidation recorded after tx_time
                if e.t_created > tx_time:
                    continue
                was_invalidated_by_tx = e.t_expired is not None and e.t_expired <= tx_time
                eff_invalid = e.t_invalid if was_invalidated_by_tx else None
                valid_in_world = e.t_valid <= world_time and (eff_invalid is None or world_time < eff_invalid)
            if e.src == src and e.rel == rel and valid_in_world:
                hits.append(e.dst)
        return hits


def generative_tri_factor_scores(
    rel_raw: List[float],
    hours_since_access: List[float],
    importance_1_to_10: List[float],
    decay_base: float = 0.995,
) -> List[float]:
    """Park et al. (2023) Generative Agents retrieval with Min-Max normalization across candidate pool."""
    rec_raw = [decay_base ** h for h in hours_since_access]
    imp_raw = [x / 10.0 for x in importance_1_to_10]

    def minmax(vals: List[float]) -> List[float]:
        lo, hi = min(vals), max(vals)
        return [1.0 for _ in vals] if hi - lo < 1e-12 else [(v - lo) / (hi - lo) for v in vals]

    rel_n, rec_n, imp_n = minmax(rel_raw), minmax(rec_raw), minmax(imp_raw)
    return [r + c + i for r, c, i in zip(rel_n, rec_n, imp_n)]


# 1) Verify MemGPT 70% warning interrupt saves critical preference before 100% FIFO flush evicts raw turns
os_mem = MemGPTQueueManager()
events = [
    ("user", "allergic: peanuts", 25),
    ("assistant", "noted", 15),
    ("user", "chat about python", 20),  # crosses 70% (15 + 5 + 60 = 80 >= 70) -> WARN + core_memory write
    ("user", "long log dump", 30),      # crosses 100% -> FLUSH oldest turns from FIFO
]
logs = [step for role, txt, tok in events for step in os_mem.ingest_event(role, txt, tok)]
assert any(s.startswith("WARN@") for s in logs) and any(s.startswith("FLUSH") for s in logs)
assert os_mem.working_context["human"] == "allergic: peanuts"
assert all("peanuts" not in txt for _, txt, _ in os_mem.fifo_queue)  # Evicted from FIFO, yet preserved in RAM & Recall!
assert len(os_mem.recall_storage) == 4

# 2) Verify Graphiti bi-temporal edge invalidation vs destructive overwrite
g = TemporalMemoryGraph()
assert g.upsert_fact("e1", "Yao", "lives_in", "Beijing", t_valid=2021, t_tx=10) == "ADD"
assert g.upsert_fact("e1_dup", "Yao", "lives_in", "Beijing", t_valid=2021, t_tx=11) == "NOOP"
assert g.upsert_fact("e2", "Yao", "lives_in", "Suzhou", t_valid=2024, t_tx=20) == "ADD_AND_INVALIDATE_OLD"

# Current query sees Suzhou; historical query for 2022 accurately recovers Beijing; tx audit at tx=15 sees state before update!
assert g.query_as_of("Yao", "lives_in", world_time=2026) == ["Suzhou"]
assert g.query_as_of("Yao", "lives_in", world_time=2022) == ["Beijing"]
assert g.query_as_of("Yao", "lives_in", world_time=2025, tx_time=15) == ["Beijing"]

# 3) Verify Generative Agents tri-factor retrieval rescues old high-importance constraint over fresh chit-chat
# Candidates: [0] old safety rule (rel=0.62, 200h ago, imp=10), [1] recent casual chat (rel=0.68, 1h ago, imp=2), [2] noise (rel=0.30, 400h, imp=1)
scores = generative_tri_factor_scores([0.62, 0.68, 0.30], [200.0, 1.0, 400.0], [10.0, 2.0, 1.0])
assert scores[0] > scores[1] > scores[2]

print(f"MemGPT lifecycle trace: {logs} | working_human='{os_mem.working_context['human']}' | recall_cnt={len(os_mem.recall_storage)}")
print(
    f"Graphiti bi-temporal query: now(2026)={g.query_as_of('Yao', 'lives_in', 2026)}, "
    f"as_of(2022)={g.query_as_of('Yao', 'lives_in', 2022)}, "
    f"tx_audit(t=2025,tx=15)={g.query_as_of('Yao', 'lives_in', 2025, tx_time=15)}"
)
print(f"Tri-factor normalized scores (safety_rule vs casual_chat vs noise): {[round(s, 4) for s in scores]}")
print("All MemGPT paging, Mem0/Graphiti bi-temporal invalidation, and tri-factor retrieval checks passed.")
```

```text
MemGPT lifecycle trace: ['WARN@80', 'HEARTBEAT:core_memory_append->yield', 'FLUSH(-60tok)->now=57'] | working_human='allergic: peanuts' | recall_cnt=4
Graphiti bi-temporal query: now(2026)=['Suzhou'], as_of(2022)=['Beijing'], tx_audit(t=2025,tx=15)=['Beijing']
Tri-factor normalized scores (safety_rule vs casual_chat vs noise): [2.1121, 2.1111, 0.0]
All MemGPT paging, Mem0/Graphiti bi-temporal invalidation, and tri-factor retrieval checks passed.
```

---

## 延伸 / 追问

**追问 1：长会话持续运行数月后，如果每天产生的交互碎片都进入长期记忆，如何防止“单次偶然闲聊污染长期画像”？业界常见的“睡眠巩固（Memory Dreaming / Reflection Consolidation）”管线该怎么设计？**
1. **分阶段离线巩固而非实时盲写**：参考 Generative Agents 的周期性反思树（Reflection Tree）与开源社区的 **Dreaming 三阶段巩固管线（Light $\to$ REM $\to$ Deep Sleep）**，日常对话仅写入短期情景日志（Episodic Recall）而不直写核心长期记忆：浅层阶段用 MinHash / Jaccard 机械去重；中间阶段跨会话聚类挖掘反复出现的主题模式；深层晋升阶段综合相关性、跨会话出现频次、独立查询语境多样性与时效性打分，要求同时满足**高置信阈值、最少召回命中次数与多独立语境验证**三道门槛后才晋升写入长期语义记忆。
2. **防自循环污染（Anti-Echo-Chamber）**：已在长期记忆库中的条目被检索注入上下文后，模型复述该事实的输出**严禁再次作为新证据回流进晋升计分器**，否则早期一条偶然误判会通过“检索—复述—再加固”形成不可逆的自激放大死循环。

**追问 2：在 Zep / Graphiti 这类动态知识图谱记忆中，为什么社区检测选用动态标签传播（Label Propagation）而非 Microsoft GraphRAG 默认的 Leiden 算法，且边去重为什么要严格限制在“同一对源目实体之间”？**
1. **流式增量写入 vs 批处理全局重算**：静态文档库很少变动，跑一次全局模块度优化的 Leiden 聚类尚可接受；但对话记忆每秒都在流式涌入新实体与新边。Label Propagation 天然支持 $O(\text{deg}(v))$ 的单步局部增量扩展——新实体入图时直接统计一跳邻居节点的社区标签并按多数票归属、局部刷新社区摘要，仅在长期累积偏移后才触发后台低频全量重算，大幅削减在线构建延迟与 Token 账单。
2. **同实体对约束（Entity-Pair Scoped Edge Deduplication）防张冠李戴与降复杂度**：在长对话中，“喜欢喝美式咖啡”可能先后出现在用户本人、用户的同事和客户的描述里。若在全图范围按语义向量做无约束边去重，极易将不同主体的同名谓词错误合并；将混合检索严格限定在 `(source_uuid, target_uuid)` 同一实体对的存量边子集内，既从根源杜绝跨实体关系串线，又将去重复杂度从全图 $O(|\mathcal{E}_s|)$ 降至常数级局部邻域。

**追问 3：当底层 Embedding 模型升级换代或将记忆从纯向量库（如早期 Mem0）平滑迁移至双时态图谱时，为什么绝对不能丢弃原始情景层（Raw Episodes）？**
1. **向量空间不可通约与派生特征有损性**：不同代际 Embedding 模型（如 `bge-m3` 升级至新一代多模态/长文本编码器）的几何空间互不兼容，无法混检；而无论是 Mem0 提炼的精简原子事实，还是旧版小模型抽取的实体三元组，本质上都是对原始对话的一次**有损语义投影（Lossy Projection）**——若当初未保留原始消息及精确发送时间 $t_{\text{ref}}$，一旦发现旧抽取器漏掉了隐含约束或解析错了相对日期（如“下周四上线”），历史数据将永久无法修复。
2. **以不可变 Episode Log 为唯一真源（Source of Truth）的双写灰度重建**：生产架构必须将原始 Episode（含完整文本、说话人身份与 $t_{\text{ref}}$）作为只追加不可变日志持久化在廉价存储中，将向量索引、键值画像与知识图谱全部视为可重放的**物化视图（Materialized Views）**；升级模型时按时间序异步回放 Episode 流构建影子新索引，经双读对比 Recall 与时态一致性达标后再原子切流。

---

## 常见误区

- **误区一：“现在大模型上下文窗口已经到了 `200K` 甚至 `1M` Token，直接把历史聊天记录全量塞进 Prompt 就行，MemGPT、Mem0 这类分层记忆架构已经过时了。”**
  事实：**全量长上下文既解决不了跨月成本与 P95 延迟，也解决不了注意力信噪比退化！** 真实多会话交互夹杂海量无关排障日志与寒暄，全量拼接不仅令每轮首字延迟（TTFT）与计费随轮次线性飙升（Mem0 在 LOCOMO 基准上实测比全量上下文降低约 `91%` P95 延迟并节省 `90%+` Token），还会因长距离注意力分散（Lost-in-the-Middle）与前后过期状态并存导致模型遵循了早已被推翻的旧指令。
- **误区二：“MemGPT 就是给大模型挂了一个普通的向量检索工具，和传统每次提问先查向量库的 RAG 没什么本质区别。”**
  事实：**两者的控制权归属与状态可写性完全不同！** 传统 RAG 是外层固定流水线在生成前做一次**被动、只读**的单跳 Top-$K$ 注入；而 MemGPT 将上下文视作受控 RAM，由 LLM 自身在内存压力中断（`70%` 告警）或任务需要时**主动**调用工具改写常驻 `Core Memory`、写入 `Archival Storage`，并通过 `request_heartbeat=true` 多跳串联翻页查库直至信息齐备后再 `yield` 回复用户。
- **误区三：“处理用户偏好或状态变更（如搬家、换工作、忌口调整）时，只要像数据库 CRUD 一样把旧记忆物理 `DELETE` 或原地覆盖成最新值就最干净。”**
  事实：**物理覆盖只保留了当前快照，却彻底抹杀了时间维度的因果推理与合规审计能力！** 一旦用户问及“我去年在上一家公司负责什么模块”或需要排查某次历史决策依据，原地覆盖的系统会彻底失忆甚至张冠李戴。对于具有时间演进属性的状态，应采用 Zep / Graphiti 的双时态边失效机制（截断旧边有效期 $t_{\text{invalid}}$ 并记录事务作废时间 $t'_{\text{expired}}$），让“当前有效态检索”与“历史时点快照回放”互不干扰。

---

## 参考

- 选题线索：[adongwanai/AgentGuide (`docs/04-interview/18-agent-interview-playbooks/agent-memory-playbook.md`)](https://github.com/adongwanai/AgentGuide/blob/2a7ccb2c0bae199d6a53524031e5a234fbf8c612/docs/04-interview/18-agent-interview-playbooks/agent-memory-playbook.md)（固定 commit `2a7ccb2`）与 [bcefghj/ai-agent-interview-guide (`docs/01-面试八股文/05-记忆系统.md`)](https://github.com/bcefghj/ai-agent-interview-guide/blob/9a987322f2d82ddabe4c1aabc7b4795749fa90a2/docs/01-%E9%9D%A2%E8%AF%95%E5%85%AB%E8%82%A1%E6%96%87/05-%E8%AE%B0%E5%BF%86%E7%B3%BB%E7%BB%9F.md)（固定 commit `9a98732`），结合原论文与官方开源源码核实。
- Packer et al. (UC Berkeley), [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560)（`arXiv:2310.08560v2`）与 [letta-ai/letta (`letta/functions/function_sets/base.py`, `letta/constants.py`)](https://github.com/letta-ai/letta/blob/1131535716e8a31c9a437f8695e25ac98f203a24/letta/functions/function_sets/base.py)（release `0.16.8`, commit `1131535`）：虚拟上下文三段布局、`70%/100%` 队列告警冲刷与 `request_heartbeat` 控制流。
- Chhikara et al., [Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory](https://arxiv.org/abs/2504.19413)（`arXiv:2504.19413v1`）与 [mem0ai/mem0 (`mem0/memory/main.py`, `mem0/configs/prompts.py`)](https://github.com/mem0ai/mem0/blob/cae3d8cda89437863e047a311688d7f44cceef60/mem0/configs/prompts.py)（commit `cae3d8c`）：异步摘要+滑动窗口增量抽取、`ADD/UPDATE/DELETE/NOOP` 工具调用与 $\text{Mem0}^g$ 图记忆。
- Rasmussen et al., [Zep: A Temporal Knowledge Graph Architecture for Agent Memory](https://arxiv.org/abs/2501.13956)（`arXiv:2501.13956v1`）与 [getzep/graphiti (`graphiti_core/edges.py`, `graphiti_core/utils/maintenance/edge_operations.py`)](https://github.com/getzep/graphiti/blob/736cc2a1bf96a375242c94d2642b5ecb1b1fe1e2/graphiti_core/edges.py)（commit `736cc2a`）：三级子图、双时态四时间戳（`valid_at / invalid_at / created_at / expired_at`）边失效与混合图检索重排。
- Park et al. (Stanford), [Generative Agents: Interactive Simulacra of Human Behavior](https://arxiv.org/abs/2304.03442)（UIST 2023, `arXiv:2304.03442`）与 Sumers et al. (Princeton), [Cognitive Architectures for Language Agents (CoALA)](https://arxiv.org/abs/2309.02427)（TMLR 2024, `arXiv:2309.02427`）：三因子归一化检索评分、反思合成与认知记忆模块化分类（核查日期：2026-12-02）。
