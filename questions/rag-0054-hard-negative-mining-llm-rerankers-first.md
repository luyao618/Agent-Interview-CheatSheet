---
id: rag-0054
title: 正样本感知难负例挖掘（NV-Retriever 与 Qwen3-Embedding）与大模型重排序架构（Pointwise Yes/No 校准、RankGPT 滑窗与 FIRST 单词元解码）是如何协同突破假负例污染与精排延迟瓶颈的？
category: rag
tags: [hard-negative-mining, infonce, qwen3-embedding, llm-reranker, listwise-reranking, rankgpt]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开 RAG 与搜索排序面试题库（Question406/LLM-interview-handbook amazon-rerank-llm 与 fund-rag）扩展改编；NV-Retriever（ICLR 2025, arXiv:2407.15831）、Qwen3 Embedding（arXiv:2506.05176）、RankGPT / RankZephyr（EMNLP 2023 arXiv:2304.09542 / arXiv:2312.02724）、FIRST（EMNLP 2024, arXiv:2406.15657）及 Qwen3-Embedding / castorini/rank_llm 官方源码核实（见参考）
status: published
updated: 2026-12-13
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-13
    updated: 2026-12-13
---

## 问题

在工业级两阶段检索（Retrieve-then-Rerank）系统中，第一阶段稠密向量模型微调长期受困于**难负例挖掘（Hard-Negative Mining）引入未标注真相关文档（False Negatives）导致的对比学习梯度反转**，而第二阶段重排序则从早期的 BERT Cross-Encoder 演化为**基于 Causal LLM 的指令感知重排序器（Pointwise Binary Logits vs Listwise 列表重排）**，面临校准失真、BPE 多词元切分与自回归解码延迟飙升等新挑战。围绕从 **正样本感知难负例去噪与对比学习掩码 $\to$ Decoder-only 嵌入与二元重排序范式 $\to$ 列表级自底向上滑窗与 FIRST 首词元单步解码** 的完整技术链条，请深入回答以下三个递进问题：

1. **为什么在 InfoNCE 对比学习中盲目取 Top-$K$ 最相似候选作难负例会导致检索精度退化？正样本感知挖掘（NV-Retriever）与批内假负例掩码（Qwen3-Embedding）如何从源头与损失层双重消除梯度污染？** 请推导带温度 $\tau$ 的 InfoNCE 对各相似度项的精确梯度权重，解释为什么在低温（$\tau \in [0.01, 0.05]$）下单个漏标正例会劫持整批梯度；对比固定位移（`Shifted-by-N`）、全局绝对阈值（`TopK-Abs`）与 NV-Retriever 提出的 **`TopK-MarginPos` / `TopK-PercPos`（95% 正例锚点）** 的优劣，并结合 Qwen3-Embedding 完备分母公式拆解多视图批内负例与动态掩码 $m_{ij}$ 的协同机制。
2. **用因果注意力基座（Causal Decoder-only LLM）统一构建指令感知 Embedding 与 Pointwise Reranker 时，为什么必须非对称注入 Instruction、严格对齐左填充 `[EOS]` 池化，并用 `yes / no` 双词元 Logits 归一化替代直接打分？** 剖析 Qwen3-Embedding 的非对称格式（仅 Query 侧拼接 `Instruct`、Document 侧保持纯净）如何避免重编全库索引；说明批量推理中 `padding_side='left'` 与 `last_token_pool` 的因果掩码不变性，以及 Qwen3-Reranker 在模板尾部注入空思考块 `<think>\n\n</think>\n\n` 后对 `{yes, no}` 二元子空间执行 `log_softmax` 相比自由生成 `1~10` 分在概率校准与 Prefix Caching 吞吐上的优势。
3. **当候选间存在细粒度相对比较与全局排序需求时，Listwise LLM Reranker（RankGPT / RankZephyr）为什么要采用“自底向上（Bottom-Up）”滑动窗口？FIRST 是如何通过首词元单步解码与加权 RankNet 损失将解码延迟砍半的？** 证明为什么从列表末尾向前滑窗（窗口 $m$、步长 $s$，共 $\lceil (N - m)/s \rceil + 1$ 窗）能保证埋在 Rank $N$ 的唯一真相关文档冒泡登顶而自顶向下滑窗做不到；指出标准序列交叉熵 $\mathcal{L}_{\text{LM}}$ 对头部与尾部排位一视同仁的缺陷，并结合 `castorini/rank_llm` 源码说明 FIRST 的单字符字母标识符 `[A]..[Z]` 防 BPE 拆分约束、倒数平均秩加权 $\mathcal{L}_{\text{Rank}}$ 以及 `max_tokens=1` 首词元词表 Logits 直排机制。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-13

**现代工业级检索与精排底座突破精度天花板与延迟瓶颈的核心脉络，是“在召回微调侧以正样本分数为动态锚点净化假负例梯度、在单点交互侧以因果基座 `[EOS]` 池化加受限二元词元 `log_softmax` 兼顾指令遵循与跨查询校准、在列表交互侧以自底向上冒泡滑窗加首词元单步 Logits 投影消解自回归生成冗余”：（1）在对比学习与难负例治理层，低温 InfoNCE 对负例相似度赋予指数级排斥权重 $\propto \frac{1}{\tau}\exp(s_{ij}/\tau)$，使漏标真相关文档（False Negative）成为撕裂语义流形的头号噪声源；`NV-Retriever` 摒弃与查询置信度脱节的全局硬阈值，以正样本自身相关性得分为锚点过滤掉满足 $s(q, d^-) \ge 0.95\,s(q, d^+)$（`TopK-PercPos`）的疑似漏标正例，`Qwen3-Embedding` 则进一步在扩展四类负例（挖掘难负例 + 同批 $q_j$、$d_j$ 交叉项）的 InfoNCE 分母上挂载动态掩码 $m_{ij} = \mathbb{I}[s_{ij} \le s(q_i, d_i^+) + 0.1 \land d_j \neq d_i^+]$ 辅以三阶段合成数据与 SLERP 检查点球面插值；（2）在因果大模型嵌入与单点重排层，`Qwen3-Embedding` 仅在查询侧前置任务指令、文档侧零指令离线建库，靠末尾 `[EOS]` 汇总因果全序列信息并严格配合左填充对齐取数；`Qwen3-Reranker` 通过预置闭合 `<think>\n\n</think>\n\n` 后缀关闭冗余推理链，单步前向抽取 `yes / no` 两词元 Logits 计算 $\frac{e^{\ell_{\text{yes}}}}{e^{\ell_{\text{yes}}} + e^{\ell_{\text{no}}}}$，天然对无关词表平移不变且完美命中 Query 前缀 KV Cache；（3）在列表级跨文档比较层，`RankGPT / RankZephyr` 采用自底向上滑窗让底部高潜文档搭着 $m - s$ 个晋级槽位逐窗冒泡至 Top-$K$，而 `FIRST` 用单 Token 字母标签 `[A]..[Z]` 规避多位数 BPE 切分，训练期叠加倒数平均秩加权 $\frac{1}{i+j}$ 的成对 RankNet 损失将全局排序信息压入第 1 个输出位置，推理期仅执行 `max_tokens=1` 首词元 Prefill 即完成整窗排序。**

在展开数学推导与源码细节前，建议与题库内已有相关题目对照阅读：关于两阶段检索（Bi-Encoder 召回 + Cross-Encoder 精排）的基础分工、精排后动态截断策略以及通用 Embedding 选型框架，请参阅 [rag-0012](rag-0012-why-rerank-after-recall.md)、[rag-0004](rag-0004-rerank-topk-truncation.md) 与 [rag-0026](rag-0026-embedding-model-selection.md)；关于俄罗斯套娃可变维嵌入（MRL）、SPLADE 稀疏扩展与多向量晚期交互（ColPali），请参阅 [rag-0048](rag-0048-matryoshka-binary-quantization-funnel.md)、[rag-0049](rag-0049-splade-learned-sparse-hybrid-fusion-rrf-dbsf.md) 与 [rag-0051](rag-0051-colpali-visual-document-retrieval-muvera-pooling.md)；关于训练后球面线性插值权重合并（SLERP）以及推理引擎自动前缀缓存（APC / RadixAttention），请参阅 [llm-0042](llm-0042-model-merging-task-arithmetic-ties-dare-slerp.md) 与 [llm-0047](llm-0047-chunked-prefill-prefix-caching-radix-attention.md)。

---

### 1. 低温 InfoNCE 假负例梯度动力学、NV-Retriever 正样本感知挖掘与 Qwen3 动态掩码

#### 1.1 为什么“挖得越硬，死得越快”？InfoNCE 对难负例与假负例的指数放大律

在稠密检索器微调中，设查询 $q_i$ 与标注正例 $d_i^+$ 的余弦相似度为 $s_i^+ = s(q_i, d_i^+)$，与第 $k$ 个负例的相似度为 $s_{ik}^- = s(q_i, d_{ik}^-)$，温度超参数通常取极小值 $\tau \in [0.01, 0.05]$ 以拉开单位超球面上的余弦边界。标准 InfoNCE 损失对单个样本写作 $\mathcal{L}_i = -\log \frac{\exp(s_i^+ / \tau)}{\exp(s_i^+ / \tau) + \sum_{k=1}^M \exp(s_{ik}^- / \tau)}$。分别对正例得分 $s_i^+$ 与任意负例得分 $s_{ik}^-$ 求偏导：
$$\frac{\partial \mathcal{L}_i}{\partial s_i^+} = -\frac{1 - p_i^+}{\tau}, \qquad \frac{\partial \mathcal{L}_i}{\partial s_{ik}^-} = \frac{p_{ik}^-}{\tau} = \frac{1}{\tau}\,\frac{\exp(s_{ik}^- / \tau)}{\exp(s_i^+ / \tau) + \sum_{r=1}^M \exp(s_{ir}^- / \tau)}$$
这一梯度结构揭示了对比学习的一体两面：
- **随机批内负例饱和（Easy-Negative Saturation）**：当负例全部随机抽自百万级语料库时，绝大多数 $s_{ik}^- \approx 0.1 \ll s_i^+ \approx 0.8$。在 $\tau = 0.02$ 下，$\exp((0.1 - 0.8)/0.02) = e^{-35} \approx 6.3 \times 10^{-16}$，$p_i^+ \to 1$，整体梯度迅速趋零，模型无法习得区分“同主题细微差异”（如“2024 年财报”与“2023 年财报”）的判别边界；
- **假负例梯度劫持（False-Negative Hijacking）**：真实检索数据集（如 MS MARCO、Natural Questions 或企业文档库）普遍存在严重的**不完备正例标注**——同一问题在全库中往往有几十段等价答案，但人工只标了其中 1 段。若直接采用朴素 `Naive Top-K` 从强教师模型召回的前几名中取“最难负例”，排在榜首的所谓“负例”极大概率是未标注的真相关段落（甚至 $s_{ik}^- = 0.86 > s_i^+ = 0.80$）！此时 $\exp((s_{ik}^- - s_i^+)/\tau) = e^{0.06 / 0.02} = e^3 \approx 20.1$，该假负例不仅独占了分母绝大部分概率质量，还承受着高达 $\frac{p_{ik}^-}{\tau} \approx 45$ 的巨幅排斥梯度，强迫编码器把语义几乎一致的相关段落硬生生推开，直接引发表示坍缩。

#### 1.2 NV-Retriever 正样本感知过滤（`TopK-MarginPos` vs `TopK-PercPos`）与 Qwen3 多视图掩码

Moreira et al.（NVIDIA, *NV-Retriever*, ICLR 2025, `arXiv:2407.15831`）系统对比了四类去假负例策略，指出传统 `Shifted-by-N`（盲目丢弃前 $N=10$ 名）完全无视分数分布，而固定全局上限 `TopK-Abs`（如丢弃所有 $s > 0.70$ 的候选）则忽略了**不同查询的正例基准分跨度极大**：面对高置信简单查询（$s_i^+ = 0.85$），$0.70$ 阈值把 $[0.71, 0.80]$ 区间最珍贵的真难负例一刀切扔光；面对低分长尾专业查询（$s_i^+ = 0.52$），$0.70$ 阈值又完全形同虚设，把 $0.56$ 分的漏标正例全盘放进训练集！为此，NV-Retriever 提出以当前样本正例分 $s(q, d^+)$ 为动态锚点的**正样本感知挖掘（Positive-Aware Hard-Negative Mining）**：
1. **`TopK-MarginPos`（绝对边距锚定，Algorithm 2）**：仅保留满足 $s(q, d^-) < s(q, d^+) - \delta_{\text{abs}}$（消融最优 $\delta_{\text{abs}} = 0.05$）的最高分负例；
2. **`TopK-PercPos`（相对比例锚定，Algorithm 3，全系最优）**：仅保留满足 $s(q, d^-) < \gamma \cdot s(q, d^+)$（消融最优 $\gamma = 0.95$，即正例得分的 $95\%$）的候选，再配合 `Top-1 + Sampled Top-K`（锁死 1 个最强合法难负例 + 从 Top-10 按 Softmax 采样其余负例兼顾多样性），在 NQ/HotpotQA/FiQA 三基准上将平均 nDCG@10 从 `Naive Top-K` 的 `0.5407`、`TopK-Abs(0.7)` 的 `0.5759` 大幅拉升至 **`0.5857`**。

在训练损失侧，Zhang et al.（*Qwen3 Embedding*, `arXiv:2506.05176` §3.1 Eq. 1；核实自 `QwenLM/Qwen3-Embedding` `docs/training/SWIFT.md`）进一步将单向对比分母扩展为五项全交互归一化因子 $Z_i$，并内建**在线假负例掩码 $m_{ij}$**：
$$\mathcal{L}_{\text{embedding}} = -\frac{1}{N}\sum_{i=1}^N \log \frac{e^{s(q_i, d_i^+)/\tau}}{Z_i}, \quad Z_i = e^{s(q_i, d_i^+)/\tau} + \sum_{k=1}^K m_{ik} e^{s(q_i, d_{i,k}^-)/\tau} + \sum_{j \neq i} m_{ij} e^{s(q_i, q_j)/\tau} + \sum_{j \neq i} m_{ij} e^{s(d_i^+, d_j)/\tau} + \sum_{j \neq i} m_{ij} e^{s(q_i, d_j)/\tau}$$
$$m_{ij} = \begin{cases} 0, & \text{if } s_{ij} > s(q_i, d_i^+) + 0.1 \;\lor\; d_j == d_i^+ \\ 1, & \text{otherwise} \end{cases}$$
除了同时压制查询-查询（$q_i, q_j$）与文档-文档（$d_i^+, d_j$）各向异性聚集外，掩码 $m_{ij}$（对应训练开关 `INFONCE_MASK_FAKE_NEGATIVE`）专门兜底拦截大 Batch 跨卡 `AllGather` 拼入的重复正例（$d_j == d_i^+$）以及合成数据中偶发的超高分伪负例。配合“Qwen3-32B 角色驱动合成 1.5 亿对弱监督预训练 $\to$ 余弦 $>0.7$ 筛选 1200 万高质量对 + 真实监督集精调 $\to$ 保存多检查点做 **SLERP 球面线性插值权重合并**”三阶段流水线，稳健兼顾了长尾泛化与分布鲁棒性。

---

### 2. Decoder-Only 指令感知嵌入与 Pointwise 二元校准重排序架构

#### 2.1 非对称指令注入与因果掩码下的 `padding_side='left'` + `[EOS]` 池化契约

传统双塔编码器（如 BERT / RoBERTa / BGE-v1.5）基于双向掩码语言模型，输入上限通常卡在 `512` 词元且缺乏复杂任务指令泛化能力；当工业界转向基于 32K 长上下文 Causal Decoder-only LLM（如 E5-Mistral、NV-Embed、Qwen3-Embedding）构建统一表征底座时，必须严守两项架构契约（核实自 `QwenLM/Qwen3-Embedding` `README.md`）：
1. **非对称指令拼接（Query 加 `Instruct`，Document 保持原文）**：一条文档在企业知识库中往往要同时服务于事实问答、合规审查、聚类去重等多种下游意图。若在 Document 侧也拼入任务指令，每新增一种业务场景就必须把亿级文档库全量重算一遍向量并重建 ANN 索引！因此 Qwen3-Embedding 规定查询侧输入格式为 `'Instruct: {task_description}\nQuery:{query}<|endoftext|>'`，而文档侧仅输入 `{document}<|endoftext|>`——离线只需建一套通用文档向量库，线上通过切换查询侧英文指令即可在子空间中动态旋转检索视角（实测指令带来 `1%~5%` 增益）。
2. **因果单向可见性与左填充 `last_token_pool` 防污染**：在因果三角掩码（Causal Attention Mask）下，第 $t$ 个词元只能看到 $1 \dots t$ 的前缀信息，若照搬 BERT 取第 0 位词元或做简单均值池化（前序词元完全看不见后文语义），表征能力会严重退化；唯有置于序列最末端的 **`[EOS]`（`<|endoftext|>`）词元能够汇聚整条序列 $1 \dots L$ 的完整上下文**。在批量变长推理时：
   - 若开启 **`padding_side='left'`**，所有样本的 `[EOS]` 天然严格对齐在张量最后一列 `last_hidden_states[:, -1]`，且左侧填充的 `PAD` 被 `attention_mask=0` 屏蔽，既不会改变有效词元的相对 RoPE 距离（现代实现按掩码累加 `position_ids`），又能以零索引计算直接切片；
   - 若不慎使用默认的右填充（`padding_side='right'`）却直接取 `[:, -1]`，短样本读出的将是看到一堆 `PAD` 噪声的废向量！源码 `last_token_pool` 专门检测 `attention_mask[:, -1].sum() == batch_size`：满足左填充则走极速切片 `last_hidden_states[:, -1]`，否则必须按 `sequence_lengths = attention_mask.sum(dim=1) - 1` 精确索引每行真实末尾。

#### 2.2 为什么 Pointwise LLM Reranker 要用 `{yes, no}` 二元子空间 `log_softmax`？

将 Causal LLM 改造为单点精排器（Pointwise Reranker）时，常见新手做法是写 Prompt 让模型自由生成 `"Score: 8/10"` 再正则提取数字。这种做法在线上完全不可用：不仅整数刻度极粗、极易出现平局（Ties），且自由文本生成存在概率校准漂移。Qwen3-Reranker（论文 §2 & §3.1 Eq. 2）采用了严密的**受限二元分类单步判别范式**：
- **闭合空思考块抑制思考开销**：面对原生支持长思维链（Thinking Mode）的 Qwen3 基座，精排数十条候选若逐条吐出数百词思考过程会直接击穿延迟预算。官方模板在助手前缀末尾硬编码拼入闭合标签 `<|im_start|>assistant\n<think>\n\n</think>\n\n`，强制模型跳过推理废话、直接站到最终二元判决词元位置；
- **二元子空间概率重归一化与平移不变性**：训练阶段仅优化目标标签 $l \in \{\text{"yes"}, \text{"no"}\}$ 的交叉熵 $\mathcal{L}_{\text{reranking}} = -\log p(l \mid \mathcal{P}(I, q, d))$；推理阶段仅跑 1 步前向取末尾位置词表 Logits $\boldsymbol{\ell} = \text{model}(x).\text{logits}[:, -1, :]$，抽出 `token_true_id ("yes")` 与 `token_false_id ("no")` 两个标量做局部 Softmax：
  $$\operatorname{score}(q, d) = \frac{e^{\ell_{\text{yes}}}}{e^{\ell_{\text{yes}}} + e^{\ell_{\text{no}}}} = \sigma(\ell_{\text{yes}} - \ell_{\text{no}})$$
  相比直接取全词表概率 $P_{\text{vocab}}(\text{"yes"})$（易受标点、大小写变体或前缀格式分流概率影响），双词元局部归一化仅依赖差值 $\ell_{\text{yes}} - \ell_{\text{no}}$，对全词表任意常数偏移 $c$ 严格平移不变，输出平滑连续的 $(0, 1)$ 校准分；同时在 vLLM 中设置 `max_tokens=1, allowed_token_ids=[true_id, false_id], enable_prefix_caching=True`，同一查询下的 $N=50$ 条候选共享整段 `system + Instruct + Query` 前缀 KV Cache，单批次并发 Prefill 即可在数十毫秒内算完！

---

### 3. Listwise 跨文档自底向上滑窗（RankGPT）与 FIRST 首词元单步解码

#### 3.1 为什么 Listwise 滑窗必须“自底向上（Bottom-Up）”？三种精排范式工程权衡

尽管 Pointwise Reranker 速度极快，但它每次只能孤立地审视单条 `(q, d_i)`——当查询要求跨候选比较相对优劣（如“挑出时间最新且排除危险品豁免的条款”）或初筛分数高度接近时，**列表级重排序（Listwise LLM Reranking，如 RankGPT / RankZephyr）** 将多条段落同时塞进同一上下文窗口输出全局排列（如 `[3] > [1] > [2]`），在 BEIR 零样本泛化上显著超越传统 Cross-Encoder。然而，将 $N = 100$ 条长段落一次性塞进单个窗口不仅容易触发长上下文“中间迷失（Lost-in-the-Middle）”与位置偏置，还会拉长排列生成序列。

Sun et al.（*RankGPT*, EMNLP 2023, `arXiv:2304.09542`）与 `castorini/rank_llm`（源码 `src/rank_llm/scheduling/sliding.py`）为此设计了窗口大小为 $m$（默认 $20$）、步长为 $s$（默认 $10$，$0 < s \le m$）的**自底向上滑动窗口（Bottom-Up Sliding Window）**：
- **冒泡晋级不变量（Bubble-Up Guarantee）**：第 1 窗先处理列表最底部的 `[N - m, N)`（即 `[80, 100)`），重排后该窗表现最好的前 $m - s = 10$ 条候选停留在 `[80, 90)`；第 2 窗向上平移 $s = 10$ 位覆盖 `[70, 90)`，将刚才晋级的 $10$ 条胜出者与上一层的 `[70, 80)` 同台竞技……共经历 $W = \lceil \frac{N - m}{s} \rceil + 1 = \frac{100 - 20}{10} + 1 = 9$ 个窗口抵达榜首 `[0, 20)`。**只要步长满足 $s < m$（重叠区 $m - s \ge K$），即便全场唯一真相关的黄金段落初筛掉到了第 100 名，它也能像冒泡排序一样每窗跻身前 $m - s$ 名，一路连闯 $9$ 关直达全局 Rank 1！** 反之，若错误写成“自顶向下（Top-Down，从 `[0, 20)` 滑向 `[80, 100)`）”，排在第 97 名的黄金段落直到最后 1 窗才首次露面，至多只能升到第 81 名，永远进不了 Top-10！

| 精排架构范式 | 代表模型 / 算法 | 单查询前向次数（$N$ 候选） | 每步解码输出词元数 | 跨文档相对比较与抗位置失真 | 典型线上定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **传统编码器精排** | BGE-Reranker / Cohere Rerank | $N$ 条单批次并行前向 | $0$（分类线性头直出标量） | 无跨文档交互，纯单点打分 | 毫秒级常规高吞吐精排基线 |
| **Pointwise 因果二元精排** | Qwen3-Reranker (`0.6B/4B/8B`) | $N$ 条共享 Query KV 并行 Prefill | $1$（取 `yes/no` Logits 局部归一化） | 无跨文档交互，但具 32K 长窗与强指令感知 | 复杂指令条件过滤 + 低延迟主力精排 |
| **自回归 Listwise 滑窗** | RankGPT / RankZephyr | $\lceil (N - m)/s \rceil + 1$ 轮串行窗口 | 约 $4m \approx 80$ 词元/窗（逐个生成 `[i] > ...`） | 强局部全注意力比较，但解码步多、怕格式幻觉 | 离线蒸馏教师或 Top-20 小集合终审 |
| **单步词元 Listwise 精排** | **FIRST**（Reddy et al., EMNLP 2024） | 单窗（$N=20$）或滑窗串行 Prefill | **$1$ 词元/窗**（直接按首词元字母 Logits 排序） | 兼具窗口内全交互与加权头部精度，省去自回归链 | 低延迟列表重排、在线检索伪相关反馈 |

#### 3.2 FIRST 首词元单步解码：字母防切分契约与倒数秩加权 RankNet 损失

自回归 Listwise Reranker 在线上落地的最大痛点在于**串行解码与均匀损失失配**：每窗生成完整排列 `[D] > [A] > ...` 需要自回归解码 $60 \sim 80$ 个词元，占据了单窗一半以上的耗时；且训练时使用的标准语言模型交叉熵 $\mathcal{L}_{\text{LM}} = -\sum_{t=1}^{|y|} \log P_\theta(y_t \mid x, y_{<t})$ 对“把第 1 名和第 2 名排反”与“把第 19 名和第 20 名排反”施加几乎相同的梯度惩罚，与检索评测（nDCG@10 / MRR 极度看重头部排位）目标错位。

Reddy et al.（*FIRST: Faster Improved Listwise Reranking with Single Token Decoding*, EMNLP 2024, `arXiv:2406.15657`；核实自 `castorini/rank_llm` `rank_listwise_os_llm.py`）通过三项协同改造彻底砍掉了自回归生成链：
1. **单 Token 字母标识符 `[A]..[Z]` 防 BPE 多词元切分**：既然要在生成**第 1 个候选标识符**的瞬间直接读取词表 Logits 给全部 $m$ 个段落打分，每个候选标识符在分词器中**必须严格对应单个词表 Token**！若沿用 RankGPT 的数字编号 `[1]..[20]`，主流 BPE 分词器会把两位数 `10`、`11` 拆成 `'1' + '0'` 两个子词——首词元位置的 `'1'` Logit 会同时混杂 `[1]` 与 `[10]..[19]` 的概率，根本无法一一拆解！FIRST 改用单大写字母 `A..Z`（最多覆盖单窗 $m \le 26$ 条段落，源码开启 `use_alpha=True, use_logits=True` 并在 Prompt 末尾预填左括号 `f"{prompt}["`），保证 `ord('A')..ord('T')` 在首步输出层拥有互不干扰的独立词表维。
2. **倒数平均秩加权联合损失（Weighted RankNet + $\mathcal{L}_{\text{LM}}$）**：记第 $i$ 条段落的真实局部排名为 $r_i \in \{1, \dots, m\}$（$r_i = 1$ 最相关），模型在生成首个标识符位置对字母词元 $t_i$ 输出的原始 Logit 为 $s_i$。FIRST 引入按对 $(i, j)$ 真实排名倒数加权的成对排序损失 $\mathcal{L}_{\text{Rank}}$ 并与序列损失联合优化：
   $$\mathcal{L}_{\text{Joint}} = \mathcal{L}_{\text{LM}} + \lambda\,\mathcal{L}_{\text{Rank}}, \qquad \mathcal{L}_{\text{Rank}} = \sum_{r_i < r_j} \frac{1}{r_i + r_j}\,\log\!\bigl(1 + \exp(s_j - s_i)\bigr)$$
   （注：当 $i$ 为按真实排名排好序的下标时权重即简写为论文 Eq. 2 的 $\frac{1}{i + j}$）。对比头部第 1、2 名倒置（权重 $\frac{1}{1+2} = \frac{1}{3}$）与尾部第 9、10 名倒置（权重 $\frac{1}{9+10} = \frac{1}{19}$），头部错序受到的梯度惩罚是尾部的 **$6.33\times$**！这迫使模型在 Prefill 最后一个位置的隐藏态中就按头部优先精度校准好全部候选的相对 Logits。
3. **推理期 `max_tokens=1` 零回退排序**：线上推理时（对照 `rank_listwise_os_llm.py` 中 `generate_logprobs_async(prompt=f"{prompt}[", min_tokens=1, max_tokens=1, logprobs=30, temperature=0.0)`），引擎只需做一次并行 Prefill 取首词元 Top Logprobs，按合法字母 `A..T` 的对数概率降序排列即可瞬间吐出完整结果串（如 `[C] > [A] > [B] ...`），从根源上消灭了排列语法解析失败、幻觉编造不存在文档 ID 或漏输出候选等顽疾，实测端到端精排延迟直接下降约 $50\%$。

```text
两阶段检索与大模型重排序全链路协同架构（从离线正样本感知挖负到在线分层精排）：

  [离线表示微调：NV-Retriever 正样本感知挖负 + Qwen3 五项分母假负例掩码]
    Teacher 召回候选 ──► TopK-PercPos 过滤: 剔除 s(q, d-) ≥ 0.95·s(q, d+) (防漏标正例劫持低温梯度!)
                     ──► InfoNCE 训练: 在线掩码 m_ij = 0 (若 s_ij > s_pos + 0.1 或 d_j == d_i+) + SLERP 合并

  [在线分层检索漏斗：Recall (Top-100) ──► Pointwise (Top-20) ──► Listwise FIRST (Top-5)]
    Query q + Instruct ──► 左填充 [EOS] 池化 ──► ANN 召回纯文档向量库 Top-100
                       ──► Qwen3-Reranker (闭合 <think></think> + 共享 Query KV Cache + yes/no 局部 Softmax) 筛出 Top-20
                       ──► FIRST 单窗/自底向上滑窗 ([A]..[T] 单字符标识 + max_tokens=1 首词元 Logits 降序) 锁定最终 Top-5
```

---

### 4. 可运行 Python 3 标准库仿真：正样本感知难负例过滤、假负例掩码梯度、左填充池化与 FIRST 滑窗精排

以下脚本仅使用 Python 3 标准库（`math`、`typing`），端到端复现并断言核验了：（1）NV-Retriever `TopK-PercPos(95%)` 相比固定阈值 `TopK-Abs(0.70)` 在高低置信查询下的双向去噪优势，以及 Qwen3 在线假负例掩码 $m_{ij}$ 对低温排斥梯度的精确清零；（2）Decoder-only 模型在左/右填充批次下的 `last_token_pool` 对齐与 Qwen3-Reranker `{yes, no}` 二元 `log_softmax` 的词表平移不变性；（3）RankGPT 自底向上滑窗将第 98 名（下标 97）黄金段落冒泡至 Rank 1 的全过程，以及 FIRST 首词元单步解码节省 $80\times$ 输出词元与加权 RankNet 的头部错序放大惩罚：

```python
import math
from typing import Dict, List, Tuple


def filter_positive_aware_negatives(
    pos_score: float,
    cand_scores: List[Tuple[str, float]],
    mode: str = "perc_pos",
    threshold: float = 0.95,
    top_k: int = 4,
) -> List[Tuple[str, float]]:
    """NV-Retriever Algorithm 1-3: Positive-aware hard-negative mining filters."""
    valid: List[Tuple[str, float]] = []
    for doc_id, s in sorted(cand_scores, key=lambda x: -x[1]):
        if mode == "naive_topk":
            keep = True
        elif mode == "abs_thresh":
            keep = s < threshold
        elif mode == "margin_pos":
            keep = s < (pos_score - threshold)
        elif mode == "perc_pos":
            keep = s < (pos_score * threshold)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        if keep:
            valid.append((doc_id, s))
            if len(valid) == top_k:
                break
    return valid


def infonce_grad_and_masked_loss(
    s_pos: float,
    hard_negs: List[Tuple[str, float]],
    inbatch_docs: List[Tuple[str, float]],
    pos_doc_id: str,
    tau: float = 0.05,
    use_qwen3_mask: bool = True,
    margin: float = 0.10,
) -> Dict[str, float]:
    """Compute InfoNCE loss and exact gradient wrt s_pos & s_neg (Qwen3 Eq. 1 mask)."""
    pos_term = math.exp(s_pos / tau)
    neg_entries: List[Tuple[str, float, float]] = []
    masked_count = 0
    for doc_id, s_ij in hard_negs + inbatch_docs:
        is_false_neg = (doc_id == pos_doc_id) or (s_ij > s_pos + margin)
        m_ij = 0.0 if (use_qwen3_mask and is_false_neg) else 1.0
        if m_ij == 0.0:
            masked_count += 1
        neg_entries.append((doc_id, s_ij, m_ij * math.exp(s_ij / tau)))

    z = pos_term + sum(w for _, _, w in neg_entries)
    p_pos = pos_term / z
    loss = -math.log(p_pos)
    grad_s_pos = -(1.0 - p_pos) / tau
    max_false_neg_grad = max(
        (w / z) / tau
        for (doc_id, s_ij, w) in neg_entries
        if (doc_id == pos_doc_id or s_ij > s_pos + margin)
    )
    return {
        "loss": loss,
        "p_pos": p_pos,
        "grad_s_pos": grad_s_pos,
        "max_fn_push_grad": max_false_neg_grad,
        "masked_count": float(masked_count),
    }


def last_token_pool_1d(
    hidden_states: List[List[float]], attention_mask: List[List[int]]
) -> List[float]:
    """Mirror Qwen3-Embedding last_token_pool across left- and right-padded batches."""
    batch_size = len(hidden_states)
    left_padding = sum(row[-1] for row in attention_mask) == batch_size
    if left_padding:
        return [row[-1] for row in hidden_states]
    seq_lens = [sum(row) - 1 for row in attention_mask]
    return [hidden_states[b][seq_lens[b]] for b in range(batch_size)]


def qwen3_binary_reranker_score(logit_yes: float, logit_no: float) -> float:
    """Stable binary log-softmax score matching Qwen3-Reranker compute_logits()."""
    m = max(logit_yes, logit_no)
    exp_yes = math.exp(logit_yes - m)
    exp_no = math.exp(logit_no - m)
    return exp_yes / (exp_yes + exp_no)


def rankgpt_bottom_up_sliding_window(
    candidates: List[Tuple[str, float]],
    window_size: int = 20,
    stride: int = 10,
) -> Tuple[List[str], int, int, int]:
    """Simulate castorini/rank_llm SlidingWindowScheduler + autoregressive vs FIRST decode."""
    assert 0 < stride <= window_size
    working = list(candidates)
    end = len(working)
    rank_start = 0
    windows_run = 0
    ar_decode_tokens = 0
    first_decode_tokens = 0

    while end > rank_start:
        start = max(end - window_size, rank_start)
        cur_w = end - start
        if cur_w <= 0:
            break
        windows_run += 1
        # Oracle / FIRST first-token logit descending sort within [start:end]
        working[start:end] = sorted(working[start:end], key=lambda x: -x[1])
        ar_decode_tokens += 4 * cur_w  # e.g., "[A] > [B] ..." ~ 4 tokens per candidate
        first_decode_tokens += 1       # FIRST: max_tokens=1 single-token logit extraction
        if start == rank_start:
            break
        end -= stride

    return [doc_id for doc_id, _ in working], windows_run, ar_decode_tokens, first_decode_tokens


def first_weighted_ranknet_loss_and_grads(
    first_token_logits: List[float], true_ranks: List[int]
) -> Tuple[float, List[float]]:
    """FIRST Eq. 2: Reciprocal-rank weighted RankNet loss & dL/ds_k on 1st-token logits."""
    m = len(first_token_logits)
    loss = 0.0
    grads = [0.0] * m
    for i in range(m):
        for j in range(m):
            if true_ranks[i] < true_ranks[j]:
                w = 1.0 / (true_ranks[i] + true_ranks[j])
                diff = first_token_logits[i] - first_token_logits[j]
                # Standard RankNet logistic loss: log(1 + exp(s_j - s_i)) = log(1 + exp(-diff))
                sig = 1.0 / (1.0 + math.exp(diff))
                loss += w * math.log1p(math.exp(-diff))
                grads[i] -= w * sig
                grads[j] += w * sig
    return loss, grads


# --- 1. Positive-Aware Hard-Negative Mining (NV-Retriever) & Qwen3 False-Negative Mask ---
# Query A (high-confidence match, pos=0.84) vs Query B (low-score domain query, pos=0.52)
cands_q_high = [("fn_dup", 0.86), ("fn_paraphrase", 0.82), ("hn_1", 0.78), ("hn_2", 0.74), ("hn_3", 0.71), ("hn_4", 0.68)]
cands_q_low = [("fn_unlabeled", 0.56), ("hn_1", 0.48), ("hn_2", 0.45), ("hn_3", 0.42), ("hn_4", 0.39)]

abs_q_high = [d for d, _ in filter_positive_aware_negatives(0.84, cands_q_high, "abs_thresh", 0.70, top_k=2)]
abs_q_low = [d for d, _ in filter_positive_aware_negatives(0.52, cands_q_low, "abs_thresh", 0.70, top_k=2)]
perc_q_high = [d for d, _ in filter_positive_aware_negatives(0.84, cands_q_high, "perc_pos", 0.95, top_k=2)]
perc_q_low = [d for d, _ in filter_positive_aware_negatives(0.52, cands_q_low, "perc_pos", 0.95, top_k=2)]

# Fixed threshold 0.70 drops true hard negatives (0.78, 0.74) on Query A, yet leaks false negative (0.56) on Query B!
assert abs_q_high == ["hn_4"] and "fn_unlabeled" in abs_q_low
assert perc_q_high == ["hn_1", "hn_2"] and perc_q_low == ["hn_1", "hn_2"]

unmasked = infonce_grad_and_masked_loss(
    0.76, [("hn_1", 0.71), ("hn_2", 0.68)], [("pos_doc", 0.76), ("fn_near", 0.89), ("ib_1", 0.35)],
    pos_doc_id="pos_doc", tau=0.05, use_qwen3_mask=False,
)
masked = infonce_grad_and_masked_loss(
    0.76, [("hn_1", 0.71), ("hn_2", 0.68)], [("pos_doc", 0.76), ("fn_near", 0.89), ("ib_1", 0.35)],
    pos_doc_id="pos_doc", tau=0.05, use_qwen3_mask=True,
)
assert masked["masked_count"] == 2 and masked["max_fn_push_grad"] == 0.0
assert unmasked["max_fn_push_grad"] > 15.0 and masked["loss"] < unmasked["loss"]

# --- 2. Decoder-Only Left/Right Padding EOS Pooling & Binary Yes/No Reranker Calibration ---
# Sequence 0 has 2 real tokens [10.0, 20.0] + 2 pads; Sequence 1 has 4 real tokens [1, 2, 3, 40.0]
right_h = [[10.0, 20.0, 999.0, 999.0], [1.0, 2.0, 3.0, 40.0]]
right_m = [[1, 1, 0, 0], [1, 1, 1, 1]]
left_h = [[999.0, 999.0, 10.0, 20.0], [1.0, 2.0, 3.0, 40.0]]
left_m = [[0, 0, 1, 1], [1, 1, 1, 1]]
assert last_token_pool_1d(right_h, right_m) == [20.0, 40.0]
assert last_token_pool_1d(left_h, left_m) == [20.0, 40.0]

# Binary yes/no normalization stays invariant to irrelevant vocabulary shift c
s_base = qwen3_binary_reranker_score(4.2, 1.7)
s_shifted = qwen3_binary_reranker_score(4.2 - 12.5, 1.7 - 12.5)
assert abs(s_base - s_shifted) < 1e-15 and 0.92 < s_base < 0.93

# --- 3. Bottom-Up Sliding Window Bubble Promotion & FIRST Weighted RankNet ---
# 100 candidates where the single best passage starts buried at rank 97 (0-indexed)
cands_100 = [(f"d_{i}", float(100 - i)) for i in range(100)]
cands_100[97] = ("d_gold_97", 999.0)
ranked_ids, n_win, ar_toks, first_toks = rankgpt_bottom_up_sliding_window(cands_100, window_size=20, stride=10)
assert n_win == 9 and ranked_ids[0] == "d_gold_97"
assert ar_toks == 720 and first_toks == 9

# Compare RankNet loss penalty of a top-rank inversion (1<->2) vs a tail-rank inversion (9<->10)
ranks_1_to_10 = list(range(1, 11))
logits_top_swap = [10.0 - float(r) for r in ranks_1_to_10]
logits_top_swap[0], logits_top_swap[1] = logits_top_swap[1], logits_top_swap[0]
logits_tail_swap = [10.0 - float(r) for r in ranks_1_to_10]
logits_tail_swap[8], logits_tail_swap[9] = logits_tail_swap[9], logits_tail_swap[8]
loss_clean, _ = first_weighted_ranknet_loss_and_grads([10.0 - float(r) for r in ranks_1_to_10], ranks_1_to_10)
loss_top_swap, grads_top = first_weighted_ranknet_loss_and_grads(logits_top_swap, ranks_1_to_10)
loss_tail_swap, _ = first_weighted_ranknet_loss_and_grads(logits_tail_swap, ranks_1_to_10)
top_vs_tail_penalty = (loss_top_swap - loss_clean) / (loss_tail_swap - loss_clean)
assert grads_top[0] < 0.0 and top_vs_tail_penalty > 6.0

print(
    f"Positive-Aware Mining: Abs(0.70)->Q_high={abs_q_high}, Q_low={abs_q_low} (FN leaked!) | "
    f"PercPos(95%)->Q_high={perc_q_high}, Q_low={perc_q_low}"
)
print(
    f"InfoNCE FN Mask (tau=0.05): unmasked_loss={unmasked['loss']:.3f} (FN_push_grad={unmasked['max_fn_push_grad']:.2f}) -> "
    f"masked_loss={masked['loss']:.3f} (masked={int(masked['masked_count'])}, FN_push_grad={masked['max_fn_push_grad']:.1f})"
)
print(
    f"Decoder Pooling & Reranker: EOS_pool={last_token_pool_1d(left_h, left_m)}, "
    f"P(yes|yes,no)={s_base:.6f} (shift_diff={abs(s_base - s_shifted):.1e})"
)
print(
    f"Listwise Sliding Window (N=100, m=20, s=10): windows={n_win}, gold@97->rank={ranked_ids.index('d_gold_97') + 1}, "
    f"decode_tokens={ar_toks}->{first_toks} ({ar_toks / first_toks:.0f}x fewer), top_vs_tail_swap_penalty={top_vs_tail_penalty:.2f}x"
)
print("All hard-negative mining, Qwen3 embedding/reranker, and FIRST listwise reranking checks passed.")
```

```text
Positive-Aware Mining: Abs(0.70)->Q_high=['hn_4'], Q_low=['fn_unlabeled', 'hn_1'] (FN leaked!) | PercPos(95%)->Q_high=['hn_1', 'hn_2'], Q_low=['hn_1', 'hn_2']
InfoNCE FN Mask (tau=0.05): unmasked_loss=2.775 (FN_push_grad=16.79) -> masked_loss=0.451 (masked=2, FN_push_grad=0.0)
Decoder Pooling & Reranker: EOS_pool=[20.0, 40.0], P(yes|yes,no)=0.924142 (shift_diff=0.0e+00)
Listwise Sliding Window (N=100, m=20, s=10): windows=9, gold@97->rank=1, decode_tokens=720->9 (80x fewer), top_vs_tail_swap_penalty=6.72x
All hard-negative mining, Qwen3 embedding/reranker, and FIRST listwise reranking checks passed.
```
---

## 延伸 / 追问

**追问 1：为什么 Listwise Reranker 极其敏感输入段落的初始顺序（Position Bias / 首位与末位偏置）？在训练与推理调度上有哪些低开销解法？**
1. **训练期洗牌增强与推理期校准**：未经专门去偏微调的 LLM 在处理 20 条长段落时，往往高估窗口开头（Primacy Bias）与结尾（Recency Bias）的候选而忽略中间段落。`RankZephyr` 在蒸馏训练集中主动对输入候选顺序做随机重排（Order Shuffling Augmentation）迫使模型摆脱位置依赖；在零样本推理阶段，若延迟预算允许，可采用校准重排或分治锦标赛调度（如 **DealRank** 按初筛名次轮询发牌（Round-Robin Dealing）将强候选均匀打散到各并行子组，用 2 轮并发请求替代 9 轮串行滑窗，在保持 nDCG@10 持平的同时将中位延迟降低约 $75\%$）。
2. **漏斗前置 Pointwise 稳定锚定**：在生产链路上，先用无位置偏置的 Pointwise Reranker（如 `Qwen3-Reranker`）把 Top-100 压缩并重排为高纯度的 Top-20，最后仅对这 20 条运行 **1 次无滑窗的 FIRST 单步列表重排**，既完全消除了多轮串行滑窗延迟，又大幅减轻了垃圾长尾段落对注意力分布的干扰。

**追问 2：在部署 Qwen3-Reranker 或 FIRST 这类基于 Causal LLM 的重排序器时，为什么必须显式强制 `temperature=0` 并关闭或约束采样器？为什么远程 OpenAI 兼容接口跑 FIRST 容易踩坑？**
1. **防随机采样打乱排列**：核查 `castorini/rank_llm` 源码注释可见，部分推理后端在未显式传参时会默认回退至 `temperature=1.0` 随机采样，这会直接打乱生成的排列序列并导致列表重排指标平白下跌约 `0.02 nDCG@10`；因此无论是自回归排列还是单步取 Logprobs，都必须锁死贪婪模式 `temperature=0.0`。
2. **Top-Logprobs 截断限制**：OpenAI 兼容 HTTP 接口通常对单位置返回的 `top_logprobs` 数量设有硬上限（如最多返回前 5 或 20 个词元）。若某条相关性极差的候选字母 `[R]` 掉出了全词表前 20 个高概率 Token，客户端就会拿不到它的真实 Logit；因此 `rank_llm` 要求进程内直连 vLLM（或像 Qwen3-Reranker 那样通过 `allowed_token_ids` 将合法输出词表严格限制在候选标识符集合内）才能完整提取全候选分数。

**追问 3：既然 LLM Reranker（Pointwise / Listwise）判别精度远高于双塔 Embedding，线上能不能把它的历史打分直接蒸馏回第一阶段召回器，实现检索闭环自进化？**
1. **伪相关反馈与 KL 散度蒸馏**：完全可以，且正是工业界性价比最高的闭环迭代路径。离线收集线上真实脱敏 Query，先跑现有召回器拿到 Top-100，再依次经 `TopK-PercPos` 筛除假负例或直接让 `Qwen3-Reranker` / `FIRST` 对候选集打分（FIRST 论文 §4.4 证实列表级 LLM Reranker 作为相关性反馈教师带来的召回率提升显著优于传统 BERT Cross-Encoder 教师）。
2. **软标签比硬二值标签更抗噪**：蒸馏回双塔模型时，除了使用离散正负例跑掩码 InfoNCE 外，还可以对齐教师分布在候选集上的温度缩放概率 $P_{\text{teacher}}(d_k \mid q)$ 与学生余弦分布 $P_{\text{student}}(d_k \mid q)$ 的 KL 散度——即便存在尚未标出的灰区相关段落，教师也会赋予其平滑的高软权重而非一刀切归为 `0`，从而自然化解假负例冲突。

---

## 常见误区

- **误区一：“微调向量召回模型时，难负例挖得越接近 Query 分数越好，或者只要设一个固定的余弦上限（如 `> 0.75` 一律剔除）就能干净滤掉所有假负例。”**
  事实：**盲目取最高分负例会把漏标的真相关文档当成负样本，在低温 InfoNCE（$\tau \le 0.05$）下触发灾难性的排斥梯度；而固定绝对阈值无法适配不同查询的正例基准分差异！** 高置信简单查询的正例分常达 `0.85+`，固定 `0.75` 上限会误杀最关键的真难负例；低置信专业查询的正例分可能仅 `0.50`，`0.75` 上限又会彻底漏放 `0.55` 分的假负例。必须以正样本自身分数为动态锚点（如 NV-Retriever `TopK-PercPos` 取 $95\%$ 正例分上限，或 Qwen3 的 $s_{ij} > s(q_i, d_i^+) + 0.1$ 动态掩码）才能精准去噪。
- **误区二：“把 Decoder-only 大模型改成 Embedding 模型时，像 BERT 一样直接对最后一层做 Mean Pooling 或固定取最后一个位置 `hidden_states[:, -1]` 就行，Padding 方向无所谓；而且为了一致性，Query 和 Document 两边都应该加上相同的 `Instruct` 前缀。”**
  事实：**因果注意力掩码下前序词元看不见后文，必须靠最末尾的 `[EOS]` 词元汇聚全句语义；若在右填充（`padding_side='right'`）批次上直接切 `[:, -1]`，短序列取出的全是末尾 `PAD` 位置的垃圾状态！** 必须启用左填充或按真实非零掩码长度索引末尾；同时工程上**只能在 Query 侧拼 `Instruct`、Document 侧必须保持纯净原文**，否则每换一种下游检索任务都得重编亿级文档向量库。
- **误区三：“Listwise LLM Reranker 滑窗从前往后滑和从后往前滑效果一样；而 FIRST 想用首词元 Logits 给 20 条段落排序，直接复用原版 `[1]..[20]` 数字编号读取词表概率即可。”**
  事实：**从前往后（Top-Down）滑窗无法将落在窗口外的尾部高相关文档带回头部，必须采用自底向上（Bottom-Up）滑窗才能保证底部黄金段落逐级冒泡至 Top-$K$；且多位数编号在 BPE 分词器中会被拆成多个子词（如 `10 -> '1' + '0'`），导致首词元 `'1'` 的 Logit 混叠了 `[1]` 与 `[10]..[19]`！** FIRST 必须改用单 Token 字母标识符 `[A]..[Z]` 并辅以倒数平均秩加权 RankNet 训练，才能在 `max_tokens=1` 首步解码中无歧义地还原完整头部排序。

---

## 参考

- 选题线索：[Question406/LLM-interview-handbook（`amazon-rerank-llm.md` 与 `fund-rag.md`）](https://github.com/Question406/LLM-interview-handbook/blob/ff48b0ccb31c5361ff54cdc5f7b0ca13479e5952/content/handbooks/us-tech/questions/amazon/amazon-rerank-llm.md)（固定 commit `ff48b0cc`），结合原论文与官方开源源码核实扩展。
- NV-Retriever 正样本感知难负例挖掘论文：Moreira et al., [NV-Retriever: Improving text embedding models with effective hard-negative mining (ICLR 2025)](https://arxiv.org/abs/2407.15831)（`arXiv:2407.15831v2`，§3.1 Algorithms 1–3 `TopK-MarginPos` / `TopK-PercPos`, §4.3 Ablation Study）。
- Qwen3 Embedding & Reranker 论文与官方源码：Zhang et al., [Qwen3 Embedding: Advancing Text Embedding and Reranking Through Foundation Models](https://arxiv.org/abs/2506.05176)（`arXiv:2506.05176v3`，§2 Architecture & Binary Yes/No Reranking Score, §3.1 Masked InfoNCE Eq. 1, §3.2 SLERP Merging）；官方仓库 [QwenLM/Qwen3-Embedding (`README.md`, `docs/training/SWIFT.md`)](https://github.com/QwenLM/Qwen3-Embedding/blob/44548aa5f0a0aed1c76d64e19afe47727a325b8f/README.md)（固定 commit `44548aa5`）。
- Listwise LLM Reranking 与 FIRST 单步词元重排论文及源码：Sun et al., [Is ChatGPT Good at Search? Investigating Large Language Models as Re-Ranking Agents (EMNLP 2023)](https://arxiv.org/abs/2304.09542)（`arXiv:2304.09542v3`）；Pradeep et al., [RankZephyr: Effective and Robust Zero-Shot Listwise Reranking is a Breeze!](https://arxiv.org/abs/2312.02724)（`arXiv:2312.02724v1`）；Reddy et al., [FIRST: Faster Improved Listwise Reranking with Single Token Decoding (EMNLP 2024)](https://arxiv.org/abs/2406.15657)（`arXiv:2406.15657v1`，§3.2 Single-Token Alphabetic Identifiers & Weighted RankNet Eq. 2–3）；官方实现 [castorini/rank_llm (`src/rank_llm/scheduling/sliding.py`, `src/rank_llm/rerank/listwise/rank_listwise_os_llm.py`)](https://github.com/castorini/rank_llm/blob/a345f4ad750c81ce4d9cfc498949b97203c1999b/src/rank_llm/rerank/listwise/rank_listwise_os_llm.py)（固定 commit `a345f4ad`，核查日期：2026-12-13）。
