---
id: rag-0052
title: 纠错与强化学习驱动的 Agentic RAG（CRAG、Search-R1 与 ZeroSearch）是如何通过三态置信路由、检索词元掩码与噪声课程模拟突破静态流水线瓶颈的？
category: rag
tags: [crag, search-r1, zerosearch, agentic-rag, retrieved-token-masking, rl-for-rag]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开 AI Agent 面试题库（adongwanai/AgentGuide Agentic RAG 备战手册与论文全景）扩展改编；CRAG（arXiv:2401.15884）、Search-R1（COLM 2025, arXiv:2503.09516）、ZeroSearch（arXiv:2505.04588）、s3（arXiv:2505.14146）及官方开源源码核实（见参考）
status: published
updated: 2026-12-04
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-04
    updated: 2026-12-04
---

## 问题

传统单跳检索增强生成（Naive / Advanced RAG）采用“改写 $\to$ 召回 $\to$ 重排 $\to$ 生成”的静态有向无环流水线：一旦初筛文档全部偏题或仅包含局部碎片，生成模型极易被无关上下文误导产生幻觉；而直接给通用推理模型外挂搜索工具做 Prompt 驱动的多轮检索，又面临“该搜不搜、搜错词不改、长篇返回文档污染策略梯度以及在线搜索 API 训练成本失控”等难题。工业界与学术界由此演化出两条核心技术路线：**推理期插件式检索纠错（CRAG）** 与 **端到端强化学习搜索训练（Search-R1、ZeroSearch 与 s3）**。围绕从 **外部置信路由纠错 $\to$ 多轮交互策略梯度掩码 $\to$ 零 API 模拟环境与解耦奖励** 的演进脉络，请深入回答以下三个递进问题：

1. **CRAG（Corrective RAG）的三态置信路由与“分解-过滤-重组”知识精炼**：CRAG 如何用轻量级检索评估器（Retrieval Evaluator）的双阈值 $(\theta_{\text{upper}}, \theta_{\text{lower}})$ 对 Top-$K$ 召回文档执行集合级析取（Disjunctive）判定，并分流至 `Correct`、`Ambiguous`、`Incorrect` 三条知识修正动作分支？为什么即便判定为 `Correct` 仍不能直接将原始 Passage 整段喂给生成器，其 `Decompose-then-Recompose` 算法如何在细粒度文本条（Strip）层面滤除段落内噪声？
2. **Search-R1 的多轮交错 Rollout 与检索词元损失掩码（Retrieved Token Masking）**：在 `<think>...</think><search>...</search><information>...</information><answer>...</answer>` 多轮交错轨迹上直接运行 PPO 或 GRPO 时，为什么对整条序列不加区分地计算策略梯度与 KL 散度会导致训练崩溃或策略退化？Search-R1 如何通过状态掩码 $I(y_t) \in \{0, 1\}$（源码 `info_mask / loss_mask`）隔离外部环境观察词元，以及为什么纯结果精确匹配奖励（Outcome EM）会出现“早熟收敛或刷格式空转”？
3. **ZeroSearch 噪声课程模拟与 s3 解耦搜索智能体的工程权衡**：在大规模 RL Rollout 中直接调用实时搜索引擎面临不可控的文档波动与高昂 API 账单，ZeroSearch 如何通过轻量微调/提示模拟器与指数递增噪声概率课程 $p_{\text{noise}}(t)$ 在零搜索 API 调用下激发多跳纠错能力？当生产底座是不可微调的闭源黑盒大模型时，`s3` 框架又如何利用“超越朴素 RAG 增益（Gain Beyond RAG, GBR）”训练一个轻量级解耦搜索器？

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-04

**从静态 RAG 迈向生产级 Agentic RAG 的核心，是在推理侧建立“检索失效兜底与段落内去噪回路”，并在训练侧将“何时搜、怎么改写、何时停”内化为屏蔽了外部环境噪声干扰的强化学习策略：（1）推理期纠错上，`CRAG` 用轻量级序列分类器（如微调 `T5-large`）对每篇召回文档输出相关性 logit $s_i$，结合上下双阈值 $(\theta_{\text{upper}}, \theta_{\text{lower}})$ 执行集合级析取路由——若存在文档 $s_i \ge \theta_{\text{upper}}$ 则进入 `Correct` 分支，若全低于 $\theta_{\text{lower}}$ 则判定 `Incorrect` 彻底丢弃内部召回并改写关键词触发外部 Web Search，介于其间则判定 `Ambiguous` 双源合并，且对内部文档执行 `Decompose-then-Recompose` 切分为数句一组的细粒度文本条（Strips）二次打分裁剪，剔除长段落中夹带的无关干扰句；（2）多轮 RL 训练稳定性上，`Search-R1` 将搜索引擎建模为环境算子 $\mathcal{R}$，在多轮生成与 `<information>` 注入交错拼接的轨迹中引入检索词元掩码 $I(y_t) \in \{0, 1\}$——强制令环境返回的检索片段词元 $I(y_t)=0$，仅对模型自回归采样的 `<think>/<search>/<answer>` 词元累积 PPO/GRPO 裁剪代理损失与参考模型 KL 惩罚，从根源阻断“强迫语言模型背诵非自身分布生成的搜索引擎返回文本”所引发的梯度方差爆炸；（3）训练成本与架构解耦上，`ZeroSearch` 用受控 LLM 替代真实搜索引擎，按指数曲线 $p_t = p_{\text{start}} + \frac{b^{t/T}-1}{b-1}(p_{\text{end}}-p_{\text{start}})$ 在训练进程中平滑拉升相关噪声文档比例，零 API 成本逼出模型的抗噪重搜能力；而面对冻结闭源生成底座时，`s3` 独立训练小尺寸搜索器并以相对单轮朴素 RAG 的下游准确率净增益（`Gain Beyond RAG`）作为奖励，仅用数千样本即可实现跨底座即插即用。**

在展开算法推导与源码细节前，建议结合题库内相关题目建立完整知识坐标系：关于初筛后加 Cross-Encoder Rerank 的基础定位、搜索触发路由与 Agentic RAG 数据治理及 Deep Research 产品边界，请参阅 [rag-0012](rag-0012-why-rerank-after-recall.md)、[rag-0021](rag-0021-agentic-rag-data-quality.md)、[rag-0022](rag-0022-search-trigger-and-quality.md)、[rag-0037](rag-0037-deep-research-vs-rag.md) 与 [rag-0049](rag-0049-splade-learned-sparse-hybrid-fusion-rrf-dbsf.md)；关于多轮 Agent 强化学习中的信用分配与训推基础设施（`veRL` 混合流及重要性采样校正），请参阅 [llm-0004](llm-0004-agent-rl-credit-assignment.md) 与 [engineering-0046](engineering-0046-rl-post-training-infra-hybridflow-mismatch-async.md)。

---

### 1. CRAG：双阈值三态置信路由与“分解-过滤-重组”精炼

#### 1.1 为什么单靠 Reranker Top-$K$ 截断救不了“全军覆没”的检索？

常规 Advanced RAG 中的 Reranker 只解决**候选集内部相对排序（Relative Ordering）**：当静态知识库根本缺失目标实体的最新事实时，Reranker 依然会把得分“矮子里拔将军”的前 $K$ 篇擦边球文档强行塞进 Prompt，反而诱使生成模型利用错误实体张冠李戴。Yan et al.（`arXiv:2401.15884`）提出的 **CRAG（Corrective Retrieval Augmented Generation）** 在检索器与生成器之间插入了一个仅约 `0.77B` 参数（微调 `T5-large`，单输出回归头配合 `[-1, +1]` 标签回归）的**绝对置信度评估器（Retrieval Evaluator）**。

给定查询 $x$ 与初筛召回的 $K$ 篇文档 $D = \{d_1, \dots, d_K\}$，评估器对每个 $(x, d_i)$ 对独立计算相关性 logit $s_i = f_{\text{eval}}(x, d_i) \in \mathbb{R}$。与逐篇独立二分类不同，CRAG 源码（`HuskyInSalt/CRAG/scripts/CRAG_Inference.py` 中的 `process_flag`）引入严格分离的**上下双阈值** $\theta_{\text{upper}} > \theta_{\text{lower}}$（例如 PopQA 设定 $\theta_{\text{upper}} = 0.592, \theta_{\text{lower}} = -0.995$），执行**集合级析取状态机路由**：
$$\text{Action}(x, D) = \begin{cases} \text{Correct} \;(\text{flag}=2), & \text{若 } \exists\, d_i \in D \text{ 使得 } s_i \ge \theta_{\text{upper}} \\ \text{Incorrect} \;(\text{flag}=0), & \text{若 } \forall\, d_i \in D \text{ 均有 } s_i < \theta_{\text{lower}} \\ \text{Ambiguous} \;(\text{flag}=1), & \text{其他情况（最高分落入半信半疑区间 } [\theta_{\text{lower}}, \theta_{\text{upper}})\text{）} \end{cases}$$

三条分支对应截然不同的知识获取与容错策略：
1. **`Correct`（内部精炼直供）**：既然至少有一篇高置信命中文档，无需耗费高延迟外部搜索，直接将内部召回集送入 `Decompose-then-Recompose` 模块提取纯净核心证据 $k_{\text{in}}$；
2. **`Incorrect`（断尾求生 + 关键词改写外搜）**：判定静态库彻底失灵，**果断丢弃全部内部召回文档**（避免脏上下文污染注意力），将原始长问句浓缩改写为至多 3 个核心实体/意图关键词查询外部大规模搜索引擎（Web Search），并对抓回的权威网页结果同样执行相关性筛选得到外部知识 $k_{\text{ex}}$；
3. **`Ambiguous`（内外部双源互补对冲）**：内部文档可能只覆盖问题的一半条件或表述模棱两可，系统同时保留精炼后的内部知识与外部搜索知识，拼接为 `Knowledge1: k_in [sep] Knowledge2: k_ex` 交由生成器综合研判。

#### 1.2 `Decompose-then-Recompose`：消灭正确文档里的“伴生噪声”

即便一篇 300 词的文档整体与问题高度相关，真正支撑答案的往往只有其中 1~2 句话，其余背景铺垫极易稀释生成注意力。CRAG 在源码 `internal_knowledge_preparation.py` 中实现了三步无损精炼：
- **Decompose（粒度自适应切条）**：若文档极短（一两句话）则整篇作为单条；否则按问号 `?` 与句号 `. ` 切分为子句，将长度不足 $\le 5$ 词的破碎短语自动并入前一句，再每 $m=3$ 个相邻语义句（或固定 50 词窗口 `fixed_num`）拼接为一个细粒度文本条（Strip）$c_{i,j}$；
- **Filter（复用评估器打分裁剪）**：无需额外训练新模型，直接复用同一个 Retrieval Evaluator 计算每个细粒度条的分数 $r_{i,j} = f_{\text{eval}}(x, c_{i,j})$（过滤掉长度 $<4$ 词的碎片及低于过滤阈值 $\tau_{\text{filter}}$ 如 $-0.5$ 的负向噪声条）；
- **Recompose（保序/Top-$N$ 重组）**：选取最高分的 Top-$N$（句摘模式默认 `top_n=6`）关键条拼接为高信息密度的精炼上下文。

---

### 2. Search-R1：多轮搜索推理轨迹优化与检索词元损失掩码

#### 2.1 从外挂规则管线到内生 `<search>` 状态转移学习

CRAG 解决了**单轮检索后**的被动纠错，但路由拓扑仍是人工硬编码的，无法自主拆解“先查某导演代表作、再查该片上映年份同期GDP”的多跳依赖。Jin et al.（COLM 2025, `arXiv:2503.09516`）提出的 **Search-R1** 将搜索引擎视为强化学习中的确定性/随机性外部环境 $\mathcal{R}$，训练策略模型 $\pi_\theta$ 在同一上下文中交替执行自由推理与实时检索：
1. 每轮模型自回归生成思考 `<think>...</think>`，若判断自身参数知识不足，则输出 `<search>子查询</search>`；
2. Rollout 控制器（源码 `LLMGenerationManager._postprocess_responses`）一旦检测到闭合标签 `</search>` 立即截断当前轮采样，提取查询并发请求检索服务，将返回的 Top-$k$ 文档封装进 `<information>Doc 1: ...</information>` 追加回滚动上下文 `rollings`，继续下一轮生成；
3. 若模型输出 `<answer>最终答案</answer>` 或触达最大交互轮数 `max_turns`（典型值 $4 \sim 5$ 轮），则终止该条轨迹并基于答案精确匹配（Exact Match / F1）发放结果奖励 $r_\phi(x, y)$。

#### 2.2 核心命门：为什么必须对 `<information>` 施加 `Retrieved Token Masking`？

整条交错 Rollout 序列 $y = (y_1, \dots, y_L)$ 同时混杂了**策略模型自己采样的词元**（`<think>`、`<search>`、`<answer>`）和**外部搜索引擎塞进来的环境观察词元**（`<information>...</information>`）。如果在计算 PPO 或 GRPO 目标函数时直接将整段 $y$ 当作普通单轮回答对待，会引发两大灾难性病理：
1. **外生词元梯度污染（Exogenous Policy Gradient Corruption）**：环境返回的网页或百科片段并非采样自 $\pi_\theta$，经常包含生僻格式、断句或对当前模型而言极低概率的词序列。若对其反向传播策略梯度，当整条轨迹最终答对获得正优势 $A_t > 0$ 时，优化器会强迫 $\pi_\theta$ 提高“凭空背诵出搜索引擎原始片段”的对数似然；当轨迹最终答错（$A_t < 0$）时，又会无端压低文档中正常事实词汇的发射概率，导致语言建模能力迅速崩坏！
2. **重要性采样比率与 KL 散度失真**：检索块通常长达数百乃至数千词元（远长于几十词的查询与思考），若不屏蔽，序列中 `60%~80%` 的位置都是环境词元，不仅严重稀释真正决策词元（如查询词选择）的平均梯度幅值，还会因策略更新前后在陌生百科文本上的对数似然剧烈抖动而触发大面积无效 PPO Clipping 及虚假的 $\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}})$ 惩罚飙升。

为此，Search-R1（源码 `generation.py` 中 `_info_masked_concatenate_with_padding` 构造 `info_mask`，并在 `dp_actor.py` 中通过 `state_masking=True` 替换为 `loss_mask`）定义了严格的二值动作掩码 $I(y_t) \in \{0, 1\}$（当且仅当 $y_t$ 由 $\pi_\theta$ 生成时 $I(y_t)=1$，落入 `<information>` 区间时 $I(y_t)=0$）。以每问题采样 $G$ 条多轮轨迹的 **掩码版 GRPO 目标**为例：
$$\mathcal{J}_{\text{Search-R1}}(\theta) = \mathbb{E}_{x,\, \{y^{(i)}\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot \mid x;\, \mathcal{R})} \left[ \frac{1}{G} \sum_{i=1}^{G} \frac{1}{\sum_{t=1}^{|y^{(i)}|} I(y_t^{(i)})} \sum_{t:\, I(y_t^{(i)})=1} \Big( \min\!\big(\rho_{i,t}(\theta)\hat{A}_i,\; \operatorname{clip}(\rho_{i,t}(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_i\big) - \beta\, \mathbb{D}_{\text{KL}}\big[\pi_\theta \| \pi_{\text{ref}}\big]_{i,t} \Big) \right]$$
注意：环境词元虽然在**反向传播损失掩码（`loss_mask`）**中被置 $0$，但在**前向注意力掩码（`attention_mask`）**中必须保持为 $1$——即模型生成后续推理和答案时完全看得到 `<information>` 的 KV Cache，但优化器只对模型“自己说出的话”追责！

---

### 3. ZeroSearch 噪声课程模拟与 s3 解耦搜索智能体

#### 3.1 ZeroSearch：用受控噪声课程取代昂贵且不稳定的在线搜索 API

在真实工业训练中，像 Search-R1 那样在数万步 RL Rollout 里直接并发请求实时搜索引擎（如 Google / SerpAPI）存在两大硬伤：① **经济成本高企**——单次训练往往产生数十万至数百万次检索调用；② **环境质量不可控**——实时网页摘要长短不一且随时间漂移，训练初期若频繁返回全噪声文档，弱策略模型根本拿不到正奖励信号而陷入稀疏奖励死锁。

Sun et al.（Alibaba NLP, `arXiv:2505.04588`）提出的 **ZeroSearch** 彻底移除了训练期真实检索调用，将一台受控大模型 $\pi_\psi$（经轻量 SFT 区分 `useful` / `noisy` 两种提示模式，或直接 Few-shot 提示 `14B` 模型）转化为**双模态搜索模拟器**：当训练侧策略发出 `<search>q</search>` 时，模拟器知道该题题干与标准答案 $a^*$，既能生成包含关键线索的**有用文档（Useful Docs）**，也能生成围绕同一实体却故意略去核心答案的**强相关干扰文档（Noisy Docs）**。为了循序渐进锤炼策略模型的抗噪判别与二次改写重搜能力，ZeroSearch（源码 `Alibaba-NLP/ZeroSearch/llm_agent/generation.py` 中 `dynamic_threshold`）设计了**指数递增噪声课程调度（Exponential Curriculum Rollout）**：在第 $t \in [0, T]$ 训练步，模拟器返回噪声文档的概率阈值 $p_{\text{noise}}(t)$ 为：
$$p_{\text{noise}}(t) = p_{\text{start}} + \frac{b^{\,t / T} - 1}{b - 1}\,\big(p_{\text{end}} - p_{\text{start}}\big)$$
其中指数底数默认取 $b = 4$，起始噪声率 $p_{\text{start}} = 0.0$，终止噪声率 $p_{\text{end}} = 0.5$。由于函数关于进度 $t/T$ 严格下凸（例如训练过半 $t = 0.5T$ 时 $p_{\text{noise}} \approx 0.167$，而后半程加速攀升至 $0.5$），模型在前期能稳定习得合法的 `<think>/<search>/<answer>` 交互语法与基础信息抽取，待推理骨架稳固后再逐步暴露于半数检索结果均是“擦边球噪声”的严苛环境，迫使模型学会识别无效返回并换角度发起第 2、3 轮补充查询。

#### 3.2 `s3` 与分层奖励：兼容冻结闭源底座的高样本效率方案

端到端训练 Search-R1 / ZeroSearch 需要直接更新主生成模型的权重，一旦线上生成底座是不可微调的闭源 API（如 GPT / Claude 系列）或百亿级共享基座，重训整个大模型既不现实还可能损伤通用对话能力。Jiang et al.（`arXiv:2505.14146`）提出的 **`s3`（Search-Select-Serve）** 将负责“多轮改写查询 + 勾选精炼证据片段”的轻量搜索器（如 `7B` 模型）与冻结的下游生成器完全解耦，并设计了直击痛点的 **Gain Beyond RAG（GBR，超越朴素 RAG 净增益）奖励**：
$$R_{\text{GBR}}(x, \mathcal{D}_{s3}) = \operatorname{Score}\!\big(\text{Gen}(x, \mathcal{D}_{s3}),\, y^*\big) - \operatorname{Score}\!\big(\text{Gen}(x, \mathcal{D}_{\text{naive}}),\, y^*\big)$$
其中 $\mathcal{D}_{\text{naive}}$ 是直接拿原始问题单次检索的基准上下文（可离线预计算缓存）。`GBR` 奖励天然扣除了题目固有难易度基线：对于单轮检索就能轻松答对的简单题（$1 - 1 = 0$），搜索器反复多搜不会骗到额外奖励；只有当朴素 RAG 失败而搜索器通过多跳改写逆转战局时才给予 $+1$ 强激励，若瞎改写反而把原本能答对的证据弄丢则严惩 $-1$，从而仅凭 `2.4k` 样本即超越耗费 70 倍数据的联合训练基线。

| 范式维度 | CRAG（推理期纠错管线） | Search-R1（在线 RL 端到端搜索） | ZeroSearch（零 API 模拟课程 RL） | s3（搜索-生成解耦 RL） |
| :--- | :--- | :--- | :--- | :--- |
| **训练对象与底座耦合** | 仅微调 `0.77B` 评估器；生成器零改动 | 全参/LoRA RL 训练主推理生成模型 | RL 训练主模型 + 固定 `7B/14B` 搜索模拟器 | 仅 RL 训练轻量搜索器；**下游生成器完全冻结** |
| **检索质量容错机制** | 双阈值三态路由 + Strip 级分解重组 + 外搜兜底 | 模型内生判断并重写 `<search>` 多轮迭代 | 指数噪声课程 $p_{\text{noise}}(t)$ 渐进逼出抗噪重搜 | 多轮查询改写 + 显式文档挑选（Document Selection） |
| **训练关键数学机制** | 析取集合判定 $\exists s_i \ge \theta_{\text{up}}$ / $\forall s_i < \theta_{\text{low}}$ | 检索词元损失掩码 $I(y_t)=0$ 隔离环境词元 | 凸指数概率门控 $\frac{b^{t/T}-1}{b-1}$ 控制有用/噪声采样 | 基线差分奖励 $R_{\text{GBR}} = \text{Acc}_{s3} - \text{Acc}_{\text{naive}}$ |
| **搜索基础设施成本** | 仅训练小分类器；线上低置信时触发 Web API | 训练期需本地大规模百科索引或高额实时 API | **训练期零外部搜索 API 调用**，分布完全可控 | 样本极省（约 `2.4k` 条），朴素基线可离线缓存 |

```text
Agentic RAG 推理纠错与强化学习训练全链路对照：

  [推理期插件: CRAG]
    Query x + Top-K Docs ──► Evaluator s_i ──┬─ ∃ s_i ≥ θ_up  (Correct)   ──► Decompose-Filter-Recompose(Internal) ─────────┐
                                             ├─ ∀ s_i < θ_low (Incorrect) ──► Drop Internal + Rewrite Query + Web Search ───┼─► Generator
                                             └─ Otherwise     (Ambiguous) ──► Internal Strips ⊕ External Web Search ────────┘

  [训练期轨迹: Search-R1 & ZeroSearch]
    Prompt x ──► <think>...</think><search>q_1</search> ──► Env / Simulator (p_noise(t)) ──► <information>d_1</information> ──► <answer>a</answer>
                 └──────────── I(y_t) = 1 (计入 PG & KL) ───────────┘                        └──── I(y_t) = 0 (仅前向可见，梯度清零!) ────┘
```

---

### 4. 标准库仿真验证：CRAG 三态精炼、检索词元掩码与噪声课程调度

下面的自包含 Python 3 标准库脚本完整实现了 CRAG 的双阈值析取路由与细粒度 Strip 去噪、Search-R1 开启/关闭 `state_masking` 时的 PPO/GRPO 损失与 KL 散度对比，以及 ZeroSearch 凸指数噪声课程与 `s3` 的 `Gain Beyond RAG` 奖励：

```python
import math
from typing import Dict, List, Tuple


# --- 1. CRAG: Dual-Threshold Action Routing & Decompose-then-Recompose Refinement ---
def crag_evaluate_and_route(
    doc_logits: List[float], theta_upper: float = 0.592, theta_lower: float = -0.995
) -> str:
    """Disjunctive batch routing matching HuskyInSalt/CRAG process_flag()."""
    flags = []
    for s in doc_logits:
        if s >= theta_upper:
            flags.append(2)  # Correct
        elif s >= theta_lower:
            flags.append(1)  # Ambiguous
        else:
            flags.append(0)  # Incorrect
    if 2 in flags:
        return "CORRECT"    # Refine internal corpus strips only
    if 1 in flags:
        return "AMBIGUOUS"  # Combine refined internal + rewritten web search
    return "INCORRECT"      # Discard internal docs, fallback to web search only


def decompose_excerption(passage: str, concat_k: int = 2) -> List[str]:
    """Decompose passage into fine-grained strips (merges short fragments <= 5 words)."""
    raw_parts: List[str] = []
    for q_seg in passage.split("?"):
        raw_parts.extend(q_seg.split(". "))
    strips: List[str] = []
    for seg in raw_parts:
        seg = seg.strip()
        if not seg or seg in strips:
            continue
        if not strips or len(seg.split()) > 5:
            strips.append(seg)
        else:
            strips[-1] = strips[-1] + ". " + seg
    grouped = [" ".join(strips[i : i + concat_k]) for i in range(0, len(strips), concat_k)]
    return grouped


def crag_knowledge_refine(
    passages: List[str], strip_scores: Dict[str, float], tau_filter: float = 0.0, top_n: int = 2
) -> List[str]:
    scored: List[Tuple[float, str]] = []
    for p in passages:
        for st in decompose_excerption(p, concat_k=1):
            sc = strip_scores.get(st, -1.0) if len(st.split()) >= 4 else -1.0
            if sc > tau_filter:
                scored.append((sc, st))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [st for _, st in scored[:top_n]]


# --- 2. Search-R1: Retrieved-Token Loss Masking (I(y_t)) in Multi-Turn GRPO/PPO ---
def compute_masked_pg_and_kl(
    token_types: List[str],        # "gen" for think/search/answer; "obs" for <information>...</information>
    old_logp: List[float],
    new_logp: List[float],
    ref_logp: List[float],
    advantage: float,
    clip_eps: float = 0.2,
    use_state_mask: bool = True,
) -> Tuple[float, float, float]:
    """Compare masked (Search-R1 state_masking=True) vs unmasked policy/KL loss."""
    mask = [1.0 if (t == "gen" or not use_state_mask) else 0.0 for t in token_types]
    denom = sum(mask)
    assert denom > 0
    pg_sum, kl_sum = 0.0, 0.0
    for m, lp_old, lp_new, lp_ref in zip(mask, old_logp, new_logp, ref_logp):
        if m == 0.0:
            continue
        ratio = math.exp(lp_new - lp_old)
        clipped = min(max(ratio, 1.0 - clip_eps), 1.0 + clip_eps)
        pg_sum += max(-advantage * ratio, -advantage * clipped)
        # Low-variance Schulman k3 KL estimator: exp(ref - new) - (ref - new) - 1
        diff = lp_ref - lp_new
        kl_sum += math.exp(diff) - diff - 1.0
    coverage = sum(1.0 for t in token_types if t == "gen") / len(token_types)
    return pg_sum / denom, kl_sum / denom, coverage


# --- 3. ZeroSearch Exponential Noise Curriculum & s3 Gain-Beyond-RAG (GBR) ---
def zerosearch_noise_prob(
    step: int, total_steps: int, p_start: float = 0.0, p_end: float = 0.5, base: float = 4.0
) -> float:
    """Matches Alibaba-NLP/ZeroSearch dynamic_threshold()."""
    if step >= total_steps:
        return p_end
    progress = step / total_steps
    exp_val = (math.pow(base, progress) - 1.0) / (base - 1.0)
    return p_start + exp_val * (p_end - p_start)


def s3_gain_beyond_rag_reward(acc_agentic: float, acc_naive_rag: float) -> float:
    """s3 decoupled searcher reward: marginal downstream generator gain over single-turn Naive RAG."""
    return acc_agentic - acc_naive_rag


# ==================== Verification & Assertions ====================
# 1) CRAG three-way routing & strip-level refinement
act_cor = crag_evaluate_and_route([-1.2, 0.74, -0.4])
act_amb = crag_evaluate_and_route([-1.5, -0.35, -1.1])
act_inc = crag_evaluate_and_route([-1.8, -1.25, -2.4])
assert (act_cor, act_amb, act_inc) == ("CORRECT", "AMBIGUOUS", "INCORRECT")

raw_doc = (
    "George Washington Bridge opened on October 25 1931 connecting New York and New Jersey. "
    "Wait times increased yesterday due to lane maintenance on the upper deck. "
    "Othmar Ammann designed its 3500 foot main suspension span"
)
scores_map = {
    "George Washington Bridge opened on October 25 1931 connecting New York and New Jersey": 1.42,
    "Wait times increased yesterday due to lane maintenance on the upper deck": -0.85,
    "Othmar Ammann designed its 3500 foot main suspension span": 0.91,
}
kept_strips = crag_knowledge_refine([raw_doc], scores_map, tau_filter=0.0, top_n=2)
assert len(kept_strips) == 2 and all("lane maintenance" not in s for s in kept_strips)

# 2) Search-R1 retrieved token masking: 4 policy tokens + 8 noisy observation tokens
# For a negative-advantage rollout (A = -1.0) where policy shifts away from bad query (new_logp < old_logp),
# unmasked loss dilutes gradient with exogenous retrieval tokens whose logp fluctuated wildly!
tok_types = ["gen"] * 4 + ["obs"] * 8
old_lp = [-0.8] * 4 + [-4.2] * 8
new_lp = [-1.0] * 4 + [-2.9] * 8   # Policy appropriately lowered bad query prob, but obs tokens look "more likely"
ref_lp = [-0.85] * 4 + [-4.3] * 8
pg_masked, kl_masked, gen_cov = compute_masked_pg_and_kl(
    tok_types, old_lp, new_lp, ref_lp, advantage=-1.0, use_state_mask=True
)
pg_unmasked, kl_unmasked, _ = compute_masked_pg_and_kl(
    tok_types, old_lp, new_lp, ref_lp, advantage=-1.0, use_state_mask=False
)
# With A=-1.0: masked ratio = exp(-0.2) = 0.8187 (cleanly below 1, unclipped);
# unmasked obs tokens have ratio = exp(+1.3) = 3.669 -> clipped at 1.2, corrupting both PG and KL!
assert pg_masked < 0.85 and pg_unmasked > 1.05
assert kl_masked < 0.02 and kl_unmasked > 0.35

# 3) ZeroSearch curriculum schedule & s3 Gain-Beyond-RAG
schedule = [round(zerosearch_noise_prob(s, 200, 0.0, 0.5, base=4.0), 4) for s in (0, 50, 100, 150, 200)]
assert schedule[0] == 0.0 and schedule[-1] == 0.5
# Convex exponential growth: first-half delta < second-half delta (gentle warmup, tough late stage)
assert (schedule[2] - schedule[0]) < (schedule[4] - schedule[2])

gbr_helpful = s3_gain_beyond_rag_reward(acc_agentic=1.0, acc_naive_rag=0.0)
gbr_trivial = s3_gain_beyond_rag_reward(acc_agentic=1.0, acc_naive_rag=1.0)
gbr_harmful = s3_gain_beyond_rag_reward(acc_agentic=0.0, acc_naive_rag=1.0)
assert (gbr_helpful, gbr_trivial, gbr_harmful) == (1.0, 0.0, -1.0)

print(f"CRAG routing: {act_cor} / {act_amb} / {act_inc} | kept={len(kept_strips)}/3 strips")
print(
    f"Search-R1 state_mask (gen_cov={gen_cov:.2%}): "
    f"PG masked={pg_masked:.4f} vs unmasked={pg_unmasked:.4f} | "
    f"KL masked={kl_masked:.4f} vs unmasked={kl_unmasked:.4f}"
)
print(f"ZeroSearch noise curriculum p_noise(t) (base=4): {schedule}")
print(f"s3 Gain-Beyond-RAG rewards (helpful / trivial / harmful): {gbr_helpful:+.1f} / {gbr_trivial:+.1f} / {gbr_harmful:+.1f}")
print("All CRAG, Search-R1 state masking, ZeroSearch curriculum, and s3 GBR checks passed.")
```

```text
CRAG routing: CORRECT / AMBIGUOUS / INCORRECT | kept=2/3 strips
Search-R1 state_mask (gen_cov=33.33%): PG masked=0.8187 vs unmasked=2.7191 | KL masked=0.0118 vs unmasked=0.4350
ZeroSearch noise curriculum p_noise(t) (base=4): [0.0, 0.069, 0.1667, 0.3047, 0.5]
s3 Gain-Beyond-RAG rewards (helpful / trivial / harmful): +1.0 / +0.0 / -1.0
All CRAG, Search-R1 state masking, ZeroSearch curriculum, and s3 GBR checks passed.
```

---

## 延伸 / 追问

**追问 1：在 Search-R1 的早期实验与后续社区复现（源码 `qa_em_format.py`）中，仅使用最终答案 Exact Match（0/1 稀疏结果奖励）训练 Base 或小尺寸 Instruct 模型时，为什么经常观察到“零检索盲猜”或“无限重复同一查询刷格式分”？工程上如何设计分层防作弊奖励？**
1. **稀疏结果奖励下的局部极小值退化**：对于参数内部已部分记住答案的热门常识题，直接输出 `<answer>` 比先生成 `<search>` 再阅读长文档路径更短、方差更低，纯结果奖励会导致策略早期坍缩为拒绝调用搜索；反之若直接给每次调用 `<search>` 发放无条件正奖励，模型又会迅速学会死循环复读同一查询刷分（Reward Hacking）。
2. **状态机格式门控 + 检索命中辅助奖励（`qa_em_format.py`）**：Search-R1 在进阶版奖励中首先引入严格的有限状态机语法校验 `is_valid_sequence`（要求标签严格按 `<think> -> <search> -> <information> -> <think> -> <answer>` 闭合流转），并在答案未命中时细粒度分层激励——若格式完全合法给基础分 `0.2`，若 `<information>` 块内确实检索到了包含标准答案的片段再追加检索分 `0.1`（合计 `0.3`），而最终答案完全正确且格式合法才拿满分 `1.0`（格式违规答对扣减至 `0.8`）。更进一步的工作（如 `StepSearch` / `HiPRAG`）引入步骤级信息增益与重复查询惩罚（Jaccard 相似度过高直接扣分），彻底根除无效空转。

**追问 2：在生产级知识库（如金融研报、企业内部私有文档）落地 CRAG 时，直接把 `Incorrect / Ambiguous` 分支路由到公网搜索引擎（Google / Bing）会引发什么严重事故？该如何改造双层检索拓扑？**
1. **敏感实体外泄与公网低质谣言倒灌**：用户的原始 Query 往往包含未公开的项目代号、客户姓名或财报口径，若未经脱敏直接调用外部商业搜索 API，会造成严重的数据出境与合规泄漏；同时公网 SEO 农场内容可信度远低于企业内控库。
2. **内网分级回退（Tiered Fallback）与脱敏查询重写**：企业级 CRAG 通常将第二级“外部源”替换为**组织内跨库全量检索（如从部门垂直向量库扩域至全公司 Elasticsearch 词法+全文归档库或 SQL 实时元数据接口）**；仅当业务明确允许公网补充时，才由前置脱敏重写器剥离内部专有标识，提取通用行业概念词发起公网检索，且在 `Ambiguous` 合并时显式标注来源可信度等级（内部权威库优先于公网摘要）。

**追问 3：多轮搜索 Rollout 中不同样本的结束轮次差异巨大（有的第 1 轮直接 `<answer>`，有的跑满 5 轮 `<search>`），在分布式 GPU 集群（如 `veRL + vLLM`）上如何避免尾延迟拖垮吞吐与上下文窗口溢出？**
1. **活跃轨迹掩码压缩（`active_mask`）与多卡对齐填充**：如 Search-R1 与 ZeroSearch 的 `run_llm_loop` 源码所示，控制器维护布尔张量 `active_mask` 追踪未输出 `</answer>` 的存活样本，每轮仅切片提取活跃子集 `rollings_active = batch[active_mask]` 送入 `vLLM` 引擎推理；当活跃样本数无法整除张量/数据并行 GPU 数 `num_gpus` 时，通过 `_generate_with_gpu_padding` 临时复制首条样本补齐批次，生成后再无损裁掉尾部填充，避免已结束短轨迹空占算力。
2. **单轮观察截断（`max_obs_length`）与滚动左截断**：单次搜索引擎返回若不加限制极易撑爆显存，工程上对每次编码后的 `next_obs_ids` 硬限长（如 `max_obs_length=500` 或 `2048`），并在 `_update_rolling_state` 拼接超过 `max_prompt_length` 时保留最新交互窗口，配合 `attention_mask` 动态重算连续 `position_ids` 防止 RoPE 位置断层。

---

## 常见误区

- **误区一：“只要在检索后接一个强力 Cross-Encoder Reranker 取 Top-3，就等价于实现了 CRAG，没必要单独设双阈值和外部兜底。”**
  事实：**Reranker 只能对已有候选做相对排序，无法无中生有！** 当初筛召回的 20 篇文档全部与问题无关（例如问昨天刚发布的法规而静态库截止到去年）时，Reranker 挑出的 Top-3 依然是 100% 的错误噪声，喂给 LLM 只会诱发高置信度幻觉。CRAG 的核心价值在于**绝对置信度拒识（`< θ_lower` 时果断清空内部召回）**、**跨源扩域搜索**以及**段落内句子级 Strip 裁剪**，三者缺一不可。
- **误区二：“多轮搜索 RL 训练时，`<information>` 里的检索文档本来就是上下文的一部分，直接和模型生成的 `<think>/<answer>` 一起算 Cross-Entropy / PPO 策略损失还能顺便帮模型记住知识。”**
  事实：**把外部环境返回的非自采样词元纳入策略梯度更新，是导致多轮工具 RL 训练发散的头号杀手！** 检索片段并非由当前策略分布采样产生，对其计算重要性采样比率 $\pi_\theta / \pi_{\theta_{\text{old}}}$ 与优势乘积，会在负优势样本上惩罚模型正常的语言词汇概率、在正优势样本上强迫模型死记硬背网页排版噪声，并引发巨大的虚假 KL 散度尖峰。正确做法是在前向注意力中保留 `attention_mask=1`，但在策略损失与 KL 项中严格施加 `loss_mask=0`（即 `state_masking=True`）。
- **误区三：“ZeroSearch 训练时完全没连真实搜索引擎，全是靠另一个大模型编造的模拟文档，训出来的策略一旦部署到真实 Google 或向量库环境肯定水土不服。”**
  事实：**Search-R1 / ZeroSearch 训练模型习得的不是‘死记文档里的静态知识’，而是‘拆解多跳子查询、甄别擦边球噪声并重写查询词’的元搜索策略！** 由于 ZeroSearch 的指数课程在中后期将高达 `50%` 的返回强制替换为“包含相同实体却故意隐去答案”的高迷惑性噪声文档，策略模型被迫练就极强的证据核验与二次检索能力，论文实测其无缝切换到真实 Google 搜索引擎与本地 Wikipedia 检索器时，准确率不仅追平甚至反超直接连真搜索引擎训练的模型。

---

## 参考

- 选题线索：[adongwanai/AgentGuide（`docs/04-interview/18-agent-interview-playbooks/agentic-rag-deep-research-playbook.md` 与 `resources/rag/papers/agentic_rag/agentic_rag.md`）](https://github.com/adongwanai/AgentGuide/blob/50d80d9a31cabc2d9238757a445cf6ff9a41a9fc/docs/04-interview/18-agent-interview-playbooks/agentic-rag-deep-research-playbook.md)（固定 commit `50d80d9a`），结合原论文与官方开源仓库交叉核实。
- Yan et al., [Corrective Retrieval Augmented Generation (CRAG)](https://arxiv.org/abs/2401.15884)（`arXiv:2401.15884`）与官方实现 [HuskyInSalt/CRAG (`scripts/CRAG_Inference.py`, `scripts/internal_knowledge_preparation.py`)](https://github.com/HuskyInSalt/CRAG/blob/de7c2961ae624a1483a138c5798e1f6d0c4fb0e0/scripts/CRAG_Inference.py)（固定 commit `de7c2961`）：双阈值三态析取路由与 `Decompose-then-Recompose` 细粒度文本条精炼算法。
- Jin et al., [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning](https://arxiv.org/abs/2503.09516)（COLM 2025, `arXiv:2503.09516`）与官方实现 [PeterGriffinJin/Search-R1 (`search_r1/llm_agent/generation.py`, `verl/workers/actor/dp_actor.py`)](https://github.com/PeterGriffinJin/Search-R1/blob/598e61bd1d36895726d28a8d06b3a15bed19f5d3/search_r1/llm_agent/generation.py)（固定 commit `598e61bd`）：多轮交错搜索 Rollout 与检索词元损失掩码（`info_mask` / `state_masking`）。
- Sun et al., [ZeroSearch: Incentivize the Search Capability of LLMs without Searching](https://arxiv.org/abs/2505.04588)（`arXiv:2505.04588`）与官方实现 [Alibaba-NLP/ZeroSearch (`llm_agent/generation.py`)](https://github.com/Alibaba-NLP/ZeroSearch/blob/67de52289c584348dd6517339dde285d5cc1822f/llm_agent/generation.py)（固定 commit `67de5228`）：轻量微调检索模拟与凸指数噪声课程调度 `dynamic_threshold`。
- Jiang et al., [s3: You Don't Need That Much Data to Train a Search Agent via RL](https://arxiv.org/abs/2505.14146)（`arXiv:2505.14146`）与官方实现 [pat-jj/s3](https://github.com/pat-jj/s3/tree/ba08d5888fc6579e9910253bfa14f4090f101180)（固定 commit `ba08d588`）：搜索器与冻结生成器解耦架构及 `Gain Beyond RAG (GBR)` 基线差分奖励（核查日期：2026-12-04）。
