---
id: llm-0058
title: 大规模预训练数据工程演进（FineWeb / DCLM 抽取去重悖论、DoReMi / Data Mixing Laws 域配比优化与受限数据多轮尺度律）是如何协同突破脏语料稀释、最坏域劫持与独特词元枯竭瓶颈的？
category: llm
tags: [pretraining-data, minhash-lsh, fineweb-dclm, doremi-mixing-laws, data-constrained-scaling]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型数据工程与预训练面试题库（Question406/LLM-interview-handbook dt-global-dedup / dt-dclm-wet / dt-doremi-mix / dt-repeat-epoch 专题）扩展改编；FineWeb、DataComp-LM、DoReMi、Data Mixing Laws、RegMix、Scaling Data-Constrained Language Models 论文及 huggingface/datatrove、sangmichaelxie/doremi 源码核实（见参考）
status: published
updated: 2026-12-23
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-23
    updated: 2026-12-23
---

## 问题

在万亿词元（Multi-Trillion-Token）大模型预训练与中训练（Mid-Training / Annealing）流水线中，团队常遇到三类反直觉的“数据工程陷阱”：（a）对横跨十余年的全量 Common Crawl 快照做了一次彻底的全局 MinHash 近重复去重，或者先做去重再跑启发式质量过滤，结果下游 MMLU / Core 分数反而显著低于按单快照独立去重；（b）直接把 280M 代理模型跑 `DoReMi`（Group DRO）学出的域权重拿去训练百亿主模型，发现高噪声脏网页域权重被一路顶满、代码与推理域被挤压；（c）当高质量独特词元（Unique Tokens）见顶时，不确定该继续扩参数量还是多训几个 Epoch，且未去重的语料让“4 Epoch 安全线”彻底失真。围绕从 **WARC 正文重抽取与分布式 MinHash-LSH 去重边界（`FineWeb` & `DataComp-LM`）$\to$ 代理模型域配比优化（`DoReMi`、`Data Mixing Laws` 与 `RegMix`）$\to$ 受限数据双衰减尺度律与退火配比（`Data-Constrained Scaling` & `Annealing`）** 的完整技术栈，请回答以下三个递进问题：

1. **为什么 `DataComp-LM` 放弃 Common Crawl 预置 `WET` 纯文本而回退到 `WARC` 原始 HTML 重抽取？在分布式 `MinHash + LSH` 近重复去重中，`FineWeb` 为何发现“跨 96 个快照全局去重”反而不如“单快照独立去重”，且质量过滤必须置于签名聚类之前？** 请推导 MinHash 估计 Jaccard 相似度的无偏性及 $b$ 桶 $r$ 行 LSH 的 S 型碰撞曲线 $P_{\text{cand}}(s) = 1 - (1 - s^r)^b$ 与陡峭拐点 $\tau \approx (1/b)^{1/r}$；结合 `huggingface/datatrove` 四阶段源码剖析传递性并查集（Transitive Union-Find）的桥接误合并与无质量偏序留根机制，解释全局去重如何逆向抬升早期快照中的一次性垃圾页占比。
2. **在多源预训练域配比（Domain Mixing）中，`DoReMi` 的 Group DRO 在线镜像上升（Mirror Ascent）究竟在优化什么目标？为什么未清洗的高熵噪声域会劫持 `DoReMi`，而 `Data Mixing Laws` 与 `RegMix` 如何用离线小模型回归突破这一局限？** 请结合 `sangmichaelxie/doremi` 源码写出相对参考模型的逐词元超额损失裁剪与域权重指数更新律，分析小模型向大模型迁移的目标错位；对比 Ye et al. 的指数交互混合定律 $L_i(\mathbf{r}) = c_i + k_i \exp(\sum_j t_{ij} r_j)$ 与 `RegMix` 的 Dirichlet 采样 + Top-$K$ 回归均值方案，说明如何识别域间协同（$t_{ij} < 0$）与域间冲突（$t_{ij} > 0$）。
3. **当高质量独特词元 $U_D$ 受限时，Muennighoff et al. 的受限数据尺度律（Data-Constrained Scaling Laws）如何修正 Chinchilla 最优算力分配？为什么未去重的近似重复簇会让名义 Epoch 预算失真，以及主预训练末段的退火（Annealing）如何协同补齐推理能力？** 请写出有效数据量 $D'$ 与有效参数量 $N'$ 的指数饱和公式及渐近上界 $U_D(1 + R_D^*)$，利用拟合半衰常数 $R_N^* \approx 5.31 < R_D^* \approx 15.39$ 严格解释为何受限算力最优点会向“更小模型 + 更多轮次”偏移（以及为何 4 Epoch 经验律绝不可照搬至后训练 SFT/DPO）。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-23

**构建高质量万亿级预训练语料的核心，不是追求单一的“最高去重率”或“全自动黑盒配比”，而是打通抽取保真、局部去重拓扑、可解释域交互建模与有效词元预算核算的闭环：（1）在抽取与去重层（`DCLM` & `FineWeb` / `datatrove`），Common Crawl 预置 `WET` 会破坏代码缩进、数学公式并混入侧栏导航，用 `Resiliparse` / `Trafilatura` 从 `WARC` HTML 重抽取可在固定过滤下直接抬升 Core 指标逾 `2.5` 个点；`FineWeb` 采用 5-gram 与 `14×8=112` 个梅森素数仿射哈希（LSH 拐点 $\tau = (1/14)^{1/8} \approx 0.719$），并证伪了“全局去重必然更优”的直觉——跨 96 个快照按时间迭代全局去重会删掉跨年反复被引用的常青优质教程（旧快照 `2013-48` 被删达 `90%`），导致幸存切片被一次性广告与乱码页主导；同时因并查集按集合大小/对序留根而不看文档质量，必须坚持“先质量过滤、后 MinHash 去重”，防止脏桥接页吞并优质簇后在后置过滤中整簇团灭；（2）在多域配比层，`DoReMi` 利用冻结参考模型计算非负超额损失 $\max(\ell_\theta - \ell_{\text{ref}}, 0)$ 并做对数空间镜像上升，本质优化最坏域遗憾（Minimax Excess Loss），一旦混入不可学习的随机模板噪声域便会持续误判为“欠拟合”而疯狂倾斜权重；`Data Mixing Laws` 用显式指数交互模型 $L_i(\mathbf{r}) = c_i + k_i \exp(\sum_j t_{ij} r_j)$ 刻画跨源促进与干扰，`RegMix` 则在 1M 极小代理上按令牌分布缩放的 Dirichlet 先验采样并用 LightGBM 预测全量 `Pile-CC` 验证损失（取 Top-100 均值鲁棒迁移），以不足 `1%` 算力避免最坏域劫持；（3）在受限词元与阶段演进层（`Datablations`），重复词元与过剩参数遵循双指数衰减 $D' = U_D + U_D R_D^*(1 - e^{-R_D/R_D^*})$，前 4 个 Epoch（$R_D=3$）保留超 `93%` 的新词元价值，但无穷重复严格受限于渐近天花板 $U_D(1 + R_D^*)$；由于过剩参数半衰期 $R_N^* \approx 5.31$ 远短于重复数据半衰期 $R_D^* \approx 15.39$，数据受限下的最优算力分配必须比无约束 Chinchilla 选更小的模型、训更多轮次，辅以末段线性降学习率的去污退火（Annealing）精准注入高质数学与代码能力。**

在展开数学推导与源码实现前，建议结合题库内已有相关题目串联完整训练与治理知识网：关于分词器（BPE）多语言词元膨胀、Scaling Laws 基础与涌现评测口径，请参阅 [llm-0007](llm-0007-tokenization-bpe-budget.md) 与 [llm-0011](llm-0011-scaling-data-emergence.md)；关于序列打包（BFD Packing / `cu_seqlens`）防止跨文档注意力污染及梯度累积损失归一化，请参阅 [llm-0053](llm-0053-large-vocab-fused-ce-sequence-packing-ga.md)；关于强弱模型筛选合成数据、标注质量混合评估、抗泄漏基准去污及全链路数据删除血缘，请参阅 [llm-0020](llm-0020-synthetic-data-difficulty-verification.md)、[engineering-0007](engineering-0007-annotation-quality-eval.md)、[engineering-0014](engineering-0014-agent-benchmark-leakage-resistant-evaluation.md) 与 [engineering-0043](engineering-0043-ai-data-deletion-lineage.md)。

---

### 1. 网页抽取保真与分布式近重复去重：`DCLM` / `FineWeb` 源码级机制与全局去重悖论

#### 1.1 为什么 `WET` 抽取缺陷不可逆？`WARC` 重抽取与分类器级联

许多早期开源语料（如 C4、RedPajama-v1）直接消费 Common Crawl 预生成的纯文本 `WET` 文件以节省解析 CPU。`DataComp-LM`（Li et al., NeurIPS 2024）在 2,000 亿文档（240T 词元）的对照实验中证明：**正文抽取决定了下游数据清洗的不可逆上限**——`WET` 采用粗糙的通用去标签规则，会抹平代码块的缩进层级、打碎表格与数学符号，并将边栏推荐与页脚版权混入正文；一旦代码或教程的结构在抽取期损毁，下游再强的质量分类器也只能将其当作低质碎文本丢弃。固定 RefinedWeb 启发式规则、仅改用 `Resiliparse`（较 `Trafilatura` 快约 `8x`）或 `Trafilatura(favour_precision=True)` 从原始 HTML（`WARC`）重新抽取，7B 模型在 Core 评测集上即稳定提升 **`+2.5` 个百分点以上**。随后再用以指令/科普高质文本（如 `OpenHermes-2.5 + ELI5`）为正样本训练的轻量 `fastText` 分类器保留 Top-10%，或如 `FineWeb-Edu` 用大模型标注蒸馏线性教育分回归头筛选 1.3T 词元，才能在不破坏长尾符号结构的前提下提纯知识密度。

#### 1.2 `datatrove` 四阶段 MinHash-LSH 数学原理、顺序铁律与“全局去重劣化”机理

为在百亿文档上避免 $O(N^2)$ 两两比对，工业界标准采用 **Shingling + 梅森素数仿射 MinHash + LSH 分桶 + 并查集传递聚类**（核实自 `huggingface/datatrove` 的 `src/datatrove/pipeline/dedup/minhash.py` 与 `examples/fineweb.py`）：

- **无偏 Jaccard 估计与 S 型碰撞阈值**：将归一化后的文本切为词级 $n$-gram 集合 $A, B$（`FineWeb` 取 `n_grams=5`），先用 64-bit `SHA-1` 映射至整数域，再通过 $K = b \times r$ 组双射线性同余置换 $\pi_k(x) = (a_k x + b_k) \bmod p$（其中 $p = 2^{61}-1$ 为梅森素数，$a_k \in [1, p-1], b_k \in [0, p-1]$）取集合最小值 $h_k(A) = \min_{x \in A}\pi_k(x)$。由均匀随机置换对称性，全集 $A \cup B$ 的最小哈希元素落入交集 $A \cap B$ 的概率精确等于 Jaccard 相似度：
  $$\Pr\big[h_k(A) = h_k(B)\big] = J(A, B) = \frac{|A \cap B|}{|A \cup B|}$$
  将 $K$ 个签名划分为 $b$ 个桶（Buckets/Bands）、每桶 $r$ 个哈希拼接为联合键。只要任意一个桶内 $r$ 个哈希全部相等（碰撞概率 $s^r$，其中 $s = J(A,B)$），文档对即进入重复边集，故进入候选对的总概率遵循经典 **S 型门控曲线**：
  $$P_{\text{cand}}(s) = 1 - \big(1 - s^r\big)^b, \qquad \tau_{\text{inflect}} \approx \left(\frac{1}{b}\right)^{1/r}$$
  对照 `FineWeb` 配置（$b = 14, r = 8, K = 112$）：拐点阈值位于 $\tau = (1/14)^{1/8} \approx \mathbf{0.7190}$；当低相似文档 $s = 0.30$ 时误召回概率仅为 $0.092\%$，而当近重复文档 $s = 0.80$ 时捕获概率高达 $1 - (1 - 0.8^8)^{14} \approx \mathbf{92.35\%}$。
- **工程铁律一：为什么质量过滤必须在 MinHash 之前执行？** 对照 `datatrove` 四阶段实现（① `MinhashDedupSignature` 分桶排序写盘 $\to$ ② `MinhashDedupBuckets` 优先队列归并相邻相等签名并输出 `<f1, d1, f2, d2>` 边 $\to$ ③ `MinhashDedupCluster` 单机并查集传递闭包聚类 $\to$ ④ `MinhashDedupFilter` 仅保留每簇根节点），这里暗藏两个源码级陷阱：第一，**传递性桥接（Transitive Bridging）**——即使干净文档 $A$ 与 $C$ 互不相似，若某篇夹杂大量通用页脚模板的低质网页 $B$ 恰好在第 1 桶撞上 $A$、在第 9 桶撞上 $C$，并查集就会将 $\{A, B, C\}$ 合并为同一簇并只留 **1 篇**；第二，**无质量偏序留根**——`union(v_a, v_b)` 仅按连通分量大小与 `.dups` 遍历顺序选根，完全不比较文档质量分！若把 `Gopher/FineWebQualityFilter` 放在去重之后，一旦低质桥接页 $B$ 被选为簇根保留而优质副本 $A, C$ 被去重删光，紧接着的质量过滤又会把 $B$ 删掉，造成**整簇优质语料全军覆没**。先行过滤不仅保住留根质量，还能提前剪断海量模板桥接边。
- **工程铁律二：为什么 `FineWeb` 跨 96 个快照全局去重反而不如单快照独立去重？** `FineWeb` 最初从最新快照 `2023-50` 倒序向最老快照 `2013-48` 做跨快照迭代全局 MinHash（将语料压至 4T 词元），结果训练出的模型远逊于 RefinedWeb。单独解剖 `2013-48` 快照发现：**被全局去重保留下来的 `10%` 数据（31B 词元）训练出的模型，性能竟然显著差于被删掉的那 `90%` 数据（单独内部去重后 171B 词元）！** 根源在于互联网抓取的生存偏差：能够跨越十年在几十个快照中反复存活的网页，恰恰是高权威文档、标准库教程与维基百科等优质内容；而只出现过一次的孤立网页则充斥着短命电商广告、SEO 关键词堆砌与动态时间戳垃圾页。全局去重将优质常青页面的自然频次硬削为 `1` 份，却将 96 个快照各自独有的一次性长尾垃圾 `100%` 保留并变相大幅上采样！改为**每个快照内部独立执行 MinHash 去重**（产出 15T 词元，消除单次抓取内上万规模的机器复制簇，同时保留跨时间窗的自然高质权重）后，下游基准全面反超。

---

### 2. 多源域配比优化：`DoReMi` 最坏域博弈陷阱 vs `Data Mixing Laws` 与 `RegMix` 回归预测

当清洗完网页、代码、数学、论文与书籍等 $M$ 个异构数据域后，如何确定训练混合权重 $\mathbf{r} = (r_1, \dots, r_M) \in \Delta^{M-1}$（满足 $\sum_{m=1}^M r_m = 1, r_m \ge 0$）？直接按磁盘剩余词元占比混合会让网页淹没高密度推理语料，而人工拍脑袋扫配比在大模型上算力不可承受。工业界演化出三代小代理引导范式：

| 配比优化范式与代表工作 | 代理信号与核心数学优化目标 | 小模型搜索开销 | 核心优势与线上失效边界 |
| :--- | :--- | :---: | :--- |
| **在线分布鲁棒重加权（`DoReMi`, Xie et al. 2023）** | 训 1 个参考小模型 $\theta_{\text{ref}}$ + 1 个动态重加权代理 $\theta$，对正超额损失 $\lambda_m = \mathbb{E}[\max(\ell_\theta - \ell_{\text{ref}}, 0)]$ 做对数镜像上升 | **`2` 次**小模型训练（如 280M） | 无需预设下游任务即可加速收敛（Pile 上 8B 达同精度快 `2.6x`）；**极易被高熵脏网页域劫持**，且最坏域目标不等价于目标任务最优 |
| **显式函数混合定律（`Data Mixing Laws`, Ye et al. 2024）** | 在若干采样配比上训小模型，拟合跨源指数交互律 $L_i(\mathbf{r}) = c_i + k_i \exp(\sum_{j=1}^M t_{ij} r_j)$，嵌套步数/规模幂律外推 | **`~10–30` 次**小模型短跑 | 显式揭示跨源促进（$t_{ij}<0$）与冲突（$t_{ij}>0$），可针对任意目标验证集权重 $\sum_i w_i L_i(\mathbf{r})$ 精确求解 |
| **超微型回归仿真（`RegMix`, Liu et al. 2024）** | 按可用词元缩放 Dirichlet 采样 512 组配比训 `1M` 超小模型（1B 词元），用 LightGBM 预测 `Pile-CC` 验证损失，百万次仿真取 Top-100 均值 | **`<1%`** 主训练 FLOPs（极低成本） | 绕开显式函数形式假设，利用跨规模秩不变性（Rank Invariance）稳健防极值过拟合；仍依赖验证代理损失与下游任务的单调相关性 |

#### 2.1 `DoReMi` 源码级更新机制与“高熵噪声域劫持”诊断

对照 `sangmichaelxie/doremi`（`doremi/trainer.py` L246-260 & L330-355）源码，`DoReMi` 分三步运行：先在基线配比 $\mathbf{p}_{\text{base}}$ 上训出固定大小的参考模型 $\theta_{\text{ref}}$；再初始化同规模代理模型 $\theta_0$ 与域权重 $\boldsymbol{\alpha}_0$，在每步梯度累积结束时收集全卡逐词元交叉熵差值并裁剪负值（忽略已学得比参考模型更好的词元）：
$$s_{t, m} = \frac{1}{|B_{t,m}|}\sum_{x \in B_{t,m}} \max\!\big(\ell_\theta(x) - \ell_{\text{ref}}(x),\; 0\big)$$
随后在概率单纯形上执行带均匀探索下界 $\epsilon$（默认 $10^{-3}$）的 **指数梯度 / 镜像上升（Entropic Mirror Ascent）** 更新域权重，并以时间平均权重 $\bar{\boldsymbol{\alpha}} = \frac{1}{T}\sum_{t=1}^T \boldsymbol{\alpha}_t$ 作为最终大模型重采样配方：
$$\tilde{\alpha}_{t, m} \propto \alpha_{t-1, m} \exp\!\big(\eta \cdot s_{t, m}\big), \qquad \alpha_{t, m} = (1 - \epsilon)\frac{\tilde{\alpha}_{t, m}}{\sum_{j=1}^M \tilde{\alpha}_{t, j}} + \frac{\epsilon}{M}$$
面试核心追问是：**为什么不能把未经分域净化的语料直接喂给 `DoReMi`，也不能把代理权重原封不动照搬为最终生产配方？**
1. **不可约噪声与参考失配导致的最坏域死锁**：虽然理论上理想参考模型 $\ell_{\text{ref}}(x)$ 旨在扣除词元固有熵（Aleatoric Entropy），但在工程实践中，若某个脏网页域混有大量半随机爬虫碎片、UUID/哈希串或格式错乱表格，或者分域粒度过粗将高质技术帖与广告页混为一谈，小容量参考模型与动态代理在不同采样分布下对该域的拟合波动会使 $\max(\ell_\theta - \ell_{\text{ref}}, 0)$ 长期维持高位；Group DRO 的极小极大（Minimax）天性会不断将权重抽离早已被快速学懂的干净代码/百科域，倾注到永远降不下来的低质域上。
2. **最坏域均衡 $\neq$ 核心下游能力最大化**：`DoReMi` 旨在让所有域都不掉队，而真实旗舰模型往往要求在数学、代码、多语言与工具调用切片上定向拔尖；故工业界（如 AFM 2025 实践）仅在**严格分域清洗后**将 `DoReMi` 当作主预训练初值，并必须结合下游验证切片二次校准。

#### 2.2 `Data Mixing Laws` 指数交互矩阵与 `RegMix` 秩不变回归

为摆脱最坏域假设并将目标直接锚定在开发者关心的验证域集合上，Ye et al.（ICLR 2025 / arXiv:2403.16952）发现第 $i$ 个验证域的交叉熵损失随训练配比 $\mathbf{r}$ 呈高度可预测的指数线性组合形式：
$$L_i(\mathbf{r}) = c_i + k_i \exp\!\left(\sum_{j=1}^M t_{ij} r_j\right)$$
其中 $c_i > 0$ 为仅调整数据配比无法消除的域不可约下界，$k_i > 0$ 为尺度系数，而交互项 $t_{ij}$ 定量刻画了训练域 $j$ 对验证域 $i$ 的跨源迁移效应：**$t_{ij} < 0$ 代表正迁移协同**（如对话数据促进通用网页理解、代码促进形式逻辑），**$t_{ij} > 0$ 代表负迁移干扰**（如过量符号乱码损害散文流畅度）。在给定目标验证权重 $w_i$ 后，最小化显式聚合损失 $\min_{\mathbf{r} \in \Delta^{M-1}} \sum_i w_i L_i(\mathbf{r})$ 即可自动把对目标域全是正 $t_{ij}$ 的噪声源压至 $r_j = 0$，并利用步数与模型规模的嵌套幂律外推到大算力预算。`RegMix`（Liu et al., ICLR 2025）则进一步将代理模型缩至仅 **1M 参数**，以自然词元占比乘稀疏因子 $[0.1, 5.0]$ 作为 Dirichlet 参数 $\boldsymbol{\alpha}$ 采样 512 组覆盖边界又不超出真实库存上限的配比（防止给库存不足 `1%` 的小域开出 `60%` 权重导致严重过采样枯竭），拟合 `LightGBM` 预测与下游任务相关性最强的宽覆盖 `Pile-CC` 验证损失（与 HellaSwag 相关系数近 `1.0`，优于单调性失真的 WikiText），在百万候选仿真后取 **Top-100 配比均值**以消除回归树边界方差。

---

### 3. 受限数据双衰减尺度律（Data-Constrained Scaling Laws）与末段退火（Annealing）

#### 3.1 重复词元与过剩参数的非对称半衰期：$R_N^* < R_D^*$ 如何改写最优算力分配？

标准 Chinchilla 定律 $L(N, D) = A / N^\alpha + B / D^\beta + E$ 默认训练词元 $D$ 全部来自未见过的新数据（1 Epoch），且无论可用独特数据量多寡，增加参数 $N$ 总能按固定幂次降低损失。然而在高质数学、许可书籍与小语种场景中，**真正去重后的独特词元池 $U_D$ 是有硬上限的**。Muennighoff et al.（*Scaling Data-Constrained Language Models*, NeurIPS 2023）对高达 9B 参数、900B 训练词元的 400 次实验拟合出了**受限数据双衰减尺度律（Eq. 14 & Eq. 17）**：设总训练词元 $D = U_D(1 + R_D)$（即重复次数 $R_D = \text{Epochs} - 1$），对应单轮 Chinchilla 匹配参数上限 $U_N = \min\{N_{\text{opt}}(U_D), N\}$（在 C4 上 $U_N \approx 0.051 U_D$）及过剩参数倍数 $R_N = \max(N / U_N - 1, 0)$，有效数据量 $D'$ 与有效参数量 $N'$ 均遵循指数饱和衰减：
$$D' = U_D + U_D R_D^* \Big(1 - e^{-R_D / R_D^*}\Big), \qquad N' = U_N + U_N R_N^* \Big(1 - e^{-R_N / R_N^*}\Big), \qquad L(U_N, U_D, R_N, R_D) = \frac{A}{(N')^\alpha} + \frac{B}{(D')^\beta} + E$$
代入论文在 182 组受控运行上拟合出的精确参数（$A=521, B=1488, E=1.87, \alpha=\beta=0.353$，以及关键半衰常数 **$R_D^* = 15.3878$、$R_N^* = 5.3097$**），可以直接推导出三条决定百亿训练成败的定量工程准则：

1. **“4 Epoch 无损区”与硬性有效词元天花板**：当 $R_D \ll R_D^*$ 时，一阶泰勒展开给出 $D' \approx U_D(1 + R_D) = D$。具体到 **4 个 Epoch（重复 $R_D = 3$ 次）**，平均每个处理词元依然保留了 $\frac{D'}{4 U_D} = \frac{1 + 15.3878(1 - e^{-3/15.3878})}{4} \approx \mathbf{93.14\%}$ 的新数据等效价值，验证损失与等量全新数据几乎无异；但当 $R_D \to \infty$ 时，无论再烧多少 GPU 小时重复遍历，$D'$ 永远无法突破严格渐近上界 $D'_{\max} = U_D(1 + R_D^*) \approx \mathbf{16.39\,U_D}$！
2. **为什么隐藏的近似重复簇会让“4 Epoch 预算”暗中崩塌？** 公式中的 $U_D$ 必须是**彻底去除精确与近似重复后的真实独特词元数**。若原始语料标称 `400B` 词元却未做 MinHash 去重，内部平均转载簇大小达 $c_{\text{dup}} = 5$（真实独特词元仅 $U_{\text{true}} = 80\text{B}$），当你以为安全地训了 `4` 个名义 Epoch（共 `1600B` 词元，预期 $D' \approx 1490.3\text{B}$）时，模型实际上已经对同一批真实内容反复咀嚼了 **$20$ 个真实 Epoch（$R_{\text{true}} = 19$）**，真实有效数据量骤跌至 $952.9\text{B}$，不仅算力大幅贬值，还会严重污染近重复基准测试集。
3. **为什么受限算力下应选“更小模型 + 更多轮次”？** 注意到两个半衰常数的显著非对称性：**$R_N^* (5.31) < R_D^* (15.39)$**——在固定独特词元池 $U_D$ 上盲目堆砌超出 $U_N$ 的过剩参数，其边际收益衰减速度是重复遍历数据的近 **`2.9` 倍**（多出来的参数没有新模式可学，只会加速死记硬背同一批样本）！因此当算力预算 $C \approx 6ND$ 超过单轮 Chinchilla 点时，受限最优轨迹会显著向**压低参数量 $N$、适度增加训练轮次（Epochs）**方向偏折（例如在 $U_D=100\text{B}$、$36\times$ 基础算力下，无约束 Chinchilla 盲目指向 `30.60B @ 6.00 Epochs`，而受限双衰减最优点收敛于更紧凑的 `23.97B @ 7.66 Epochs`）。同时切记：**4 Epoch 经验律仅适用于百亿词元级自监督预训练**，后训练 SFT / DPO 样本量小且监督信号极强，重复十余轮会迅速触发灾难性模板背诵与分布坍缩。

#### 3.2 主预训练末段退火（Mid-Training / Annealing）：能力注入与低成本数据源探针

即便全程按合理配比训练，早期大步长高学习率阶段仍以广泛吸收通用世界知识为主。以 `Llama 3`（Dubey et al., 2024）与 `AFM` 为代表的现代流水线将预训练末尾切出独立的**退火阶段（Annealing，如 Llama 3 405B 最后 `40M` 词元或中训练最后数千亿词元）**：一方面将学习率线性衰减至 `0`，另一方面**剧烈切换数据混合分布**（如 Llama 3 退火配比切至 `50%` 高质通用 + `25%` 数学推理 + `17%` 代码 + `8%` 多语言，对高价值小域局部多轮上采样，但**严禁混入 GSM8K / MATH 等评测集对应的同源训练集刷分**）。工程上，退火还提供了一个极高性价比的**新数据源快速评估探针（Annealing Data Probe）**：无需从零重训几万亿词元，只需从主预训练末段同一 Checkpoint 分叉出短程退火（混入 `10%~30%` 待测新清洗语料 vs 纯基线退火），即可在低噪声零学习率终点高灵敏度地测出新语料对推理与长上下文切片的真实净增益。

```text
万亿词元预训练数据工程全栈闭环（Extraction → Per-Snapshot Dedup → Domain Mixing → Constrained Scaling）：

  [Common Crawl 原始 HTML (WARC) + 代码/数学/书籍多源库]
         │
         ▼  1. 结构保真抽取与前置质量过滤 (DCLM & FineWeb Stage 0)
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ • 弃用破坏缩进与公式的预置 WET，用 Resiliparse / Trafilatura 重抽 HTML   │
  │ • 质量过滤必须在 MinHash 前执行！剪断通用页脚桥接边，防低质簇根连坐团灭   │
  └────────────────────────────────────┬──────────────────────────────────────┘
                                       ▼
            2. 快照内独立 MinHash-LSH 去重 (datatrove 14×8 Mersenne Pipeline)
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ • 5-gram SHA1 → (a·x+b) mod (2^61-1) → b=14, r=8 (拐点 τ≈0.719, P_0.8≈92%)│
  │ • 按单快照独立去重而非跨 96 快照全局去重，保护跨年常青高质页不被垃圾稀释  │
  └────────────────────────────────────┬──────────────────────────────────────┘
                                       ▼
            3. 代理模型域配比寻优与双衰减算力/退火调度 (Mixing & Scaling Layer)
  ┌───────────────────────────────────────────────────────────────────────────┐
  │ • 先洗净高熵脏域防 DoReMi 镜像上升死锁；用 Mixing Laws / RegMix 回归定配比│
  │ • 核算去重后真 U_D：因 R_N*(5.31) < R_D*(15.39)，受限算力选更小 N + 多轮次│
  │ • 末段线性降 LR 退火（Annealing）定向抬升去污数学/代码占比并兼作数据探针  │
  └───────────────────────────────────────────────────────────────────────────┘
```

---

### 4. 可运行 Python 3 标准库仿真：MinHash-LSH 门控与全局去重悖论、`DoReMi` vs `Mixing Laws` 及受限数据尺度律验证

下面的纯 Python 3 标准库脚本（仅依赖 `hashlib`、`math`、`random`、`typing`）对上述三大核心定理与源码契约进行端到端数值验证：（1）复现 `datatrove` / `FineWeb` 的 `14×8` 梅森素数仿射 MinHash 无偏估计与 LSH 拐点 $\tau = (1/14)^{1/8} \approx 0.7190$，验证“先去重后过滤”因低质桥接页当选并查集簇根导致整簇归零（`0` vs `2` 存活），以及跨 20 个快照全局去重稀释常青高质网页（均质 `0.445 -> 0.264`）；（2）复现 `DoReMi` 镜像上升被高熵不可约噪声域劫持（抢走 `79.1%` 权重、目标验证损失劣化至 `2.1654`），对比 `Data Mixing Laws` 指数交互模型将噪声源精确清零并寻得最优配比（验证损失降至 `1.3960`）；（3）代入 Muennighoff et al. 精确拟合参数（$R_D^* = 15.3878, R_N^* = 5.3097$），验证 4 Epoch 保留 `93.1%` 词元价值、未去重 `5x` 簇导致真实有效数据量腰斩（`1490.3B -> 952.9B`），以及 $36\times$ 受限算力下最优模型规模从无约束 Chinchilla 的 `30.60B @ 6.00ep` 偏移至 `23.97B @ 7.66ep`：

```python
import hashlib
import math
import random
from typing import Dict, List, Tuple


def verify_minhash_lsh_and_fineweb_scope() -> Dict[str, float]:
    """Verify datatrove/FineWeb MinHash LSH S-curve, transitive bridge clustering, and global vs per-dump quality."""
    # 1) FineWeb / datatrove MinhashConfig: b=14 buckets, r=8 hashes/bucket (112 total), Mersenne prime 2^61 - 1
    b_bands, r_rows = 14, 8
    s_curve = lambda s: 1.0 - (1.0 - s**r_rows) ** b_bands
    inflection_tau = (1.0 / b_bands) ** (1.0 / r_rows)  # (1/14)^(1/8) = 0.719008...
    p_at_030 = s_curve(0.30)
    p_at_075 = s_curve(0.75)
    p_at_080 = s_curve(0.80)  # datatrove docstring: 1-(1-0.8^8)^14 = 0.923548 (~0.924)

    # Verify MinHash unbiased Jaccard estimator: hash shingles with 64-bit SHA1 first (as in datatrove),
    # then apply bijective Mersenne affine permutations (a*x + b) mod (2^61 - 1)
    mersenne_p = (1 << 61) - 1
    rng = random.Random(20261223)
    num_hashes = b_bands * r_rows
    a_params = [rng.randint(1, mersenne_p - 1) for _ in range(num_hashes)]
    b_params = [rng.randint(0, mersenne_p - 1) for _ in range(num_hashes)]

    def sha1_u61(idx: int) -> int:
        return int.from_bytes(hashlib.sha1(f"5gram_{idx}".encode()).digest()[:8], "little") & mersenne_p

    set_a = {sha1_u61(i) for i in range(0, 100)}
    set_b = {sha1_u61(i) for i in range(20, 120)}  # 80 overlap / 120 union -> exact Jaccard = 2/3
    j_exact = len(set_a & set_b) / len(set_a | set_b)
    sig_a = [min((a * x + b) % mersenne_p for x in set_a) for a, b in zip(a_params, b_params)]
    sig_b = [min((a * x + b) % mersenne_p for x in set_b) for a, b in zip(a_params, b_params)]
    j_est = sum(1 for ha, hb in zip(sig_a, sig_b) if ha == hb) / num_hashes

    # 2) Transitive Union-Find false-merge bridge + why quality filtering MUST precede MinHash (datatrove docstring)
    # Doc0 (clean tutorial, qual=0.92), Doc1 (noisy boilerplate bridge, qual=0.15) shares bands with Doc0 & Doc2,
    # Doc2 (clean reference, qual=0.88). If Filter runs AFTER Dedup and Union-Find root is Doc1, entire cluster dies!
    docs = [(0, 0.92), (1, 0.15), (2, 0.88)]
    edges_raw = [(1, 0), (1, 2)]

    def uf_keep_roots(doc_ids: List[int], pairs: List[Tuple[int, int]]) -> List[int]:
        parent = {d: d for d in doc_ids}
        size = {d: 1 for d in doc_ids}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for u, v in pairs:
            if u in parent and v in parent:
                ru, rv = find(u), find(v)
                if ru != rv:
                    if size[ru] < size[rv]:
                        ru, rv = rv, ru
                    parent[rv] = ru
                    size[ru] += size[rv]
        return sorted({find(d) for d in doc_ids})

    kept_dedup_first = [d for d in uf_keep_roots([0, 1, 2], edges_raw) if dict(docs)[d] >= 0.50]
    clean_ids = [d for d, q in docs if q >= 0.50]
    kept_filter_first = uf_keep_roots(clean_ids, edges_raw)

    # 3) FineWeb Global vs Per-Snapshot Dedup paradox across K=20 snapshots:
    # Suppose each snapshot has 30 evergreen high-quality pages (q=0.90, recurring across all 20 dumps)
    # and 70 ephemeral one-off low-quality ads/spam pages (q=0.25, unique to each dump).
    k_dumps = 20
    evergreen_per_dump, ephemeral_per_dump = 30, 70
    q_high, q_low = 0.90, 0.25
    per_dump_avg_q = (k_dumps * evergreen_per_dump * q_high + k_dumps * ephemeral_per_dump * q_low) / (
        k_dumps * (evergreen_per_dump + ephemeral_per_dump)
    )
    global_kept_high = evergreen_per_dump * 1
    global_kept_low = ephemeral_per_dump * k_dumps
    global_avg_q = (global_kept_high * q_high + global_kept_low * q_low) / (global_kept_high + global_kept_low)

    return {
        "tau": inflection_tau,
        "p_030": p_at_030,
        "p_075": p_at_075,
        "p_080": p_at_080,
        "j_err": abs(j_est - j_exact),
        "survivors_dedup_first": float(len(kept_dedup_first)),
        "survivors_filter_first": float(len(kept_filter_first)),
        "per_dump_avg_q": per_dump_avg_q,
        "global_avg_q": global_avg_q,
    }


def verify_doremi_and_data_mixing_laws() -> Dict[str, float]:
    """Verify DoReMi Group-DRO mirror ascent pathology on noisy domain vs Data Mixing Laws optimization."""
    # 1) DoReMi (Xie et al., 2023; doremi/trainer.py L252-260):
    # Domains: 0=Clean_Code_Math, 1=Curated_Web, 2=High_Entropy_Noisy_Boilerplate
    # Noisy domain 2 has high unlearnable variation relative to a weak ref -> persistent positive excess loss 0.38!
    alpha = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    eta, eps = 1.0, 1e-3
    hist = [[w] for w in alpha]
    for step in range(1, 31):
        excess = [
            max(0.0, 0.55 * math.exp(-0.18 * step)),
            max(0.0, 0.30 * math.exp(-0.12 * step)),
            0.38,
        ]
        log_w = [math.log(alpha[i]) + eta * excess[i] for i in range(3)]
        m_log = max(log_w)
        lse = m_log + math.log(sum(math.exp(v - m_log) for v in log_w))
        alpha = [(1.0 - eps) * math.exp(log_w[i] - lse) + eps / 3.0 for i in range(3)]
        for i in range(3):
            hist[i].append(alpha[i])

    doremi_avg_w = [sum(h) / len(h) for h in hist]

    # 2) Data Mixing Laws (Ye et al., 2024 Eq. 7): L_i(r) = c_i + k_i * exp(sum_j t_ij * r_j)
    c = [0.80, 1.10, 2.60]
    k = [1.20, 1.00, 0.90]
    t_mat = [
        [-1.80, -0.25, +0.45],  # Code/Math: helped by Code/Math & Web, hurt by Noisy_Boilerplate
        [-0.35, -1.30, +0.30],  # Curated_Web: helped by Web & Code/Math, hurt by Noisy_Boilerplate
        [+0.10, -0.10, -0.15],
    ]
    val_weights = [0.45, 0.55, 0.0]

    def target_val_loss(r: List[float]) -> float:
        total = 0.0
        for i in range(3):
            if val_weights[i] > 0:
                lin = sum(t_mat[i][j] * r[j] for j in range(3))
                total += val_weights[i] * (c[i] + k[i] * math.exp(lin))
        return total

    loss_uniform = target_val_loss([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])
    loss_doremi_noisy = target_val_loss(doremi_avg_w)

    best_r = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]
    best_loss = float("inf")
    for i0 in range(101):
        for i1 in range(101 - i0):
            r_cand = [i0 / 100.0, i1 / 100.0, (100 - i0 - i1) / 100.0]
            val_l = target_val_loss(r_cand)
            if val_l < best_loss:
                best_loss = val_l
                best_r = r_cand

    return {
        "doremi_noisy_weight": doremi_avg_w[2],
        "loss_uniform": loss_uniform,
        "loss_doremi_noisy": loss_doremi_noisy,
        "loss_mixlaw_opt": best_loss,
        "opt_r_code": best_r[0],
        "opt_r_web": best_r[1],
        "opt_r_noisy": best_r[2],
    }


def verify_data_constrained_scaling_and_dup_inflation() -> Dict[str, float]:
    """Verify Muennighoff et al. (2023) Eq. 14/17 effective decay, compute shift, and hidden-dup epoch trap."""
    # Exact learned constants from Muennighoff et al. (NeurIPS 2023, Table 1 & Eq. 17):
    rd_star, rn_star = 15.3878, 5.3097
    alpha_c, beta_c = 0.353, 0.353
    a_coef, b_coef, e_irr = 521.0, 1488.0, 1.87

    def eff_units(u: float, r_rep: float, r_star: float) -> float:
        if r_rep <= 0.0:
            return u
        return u + u * r_star * (1.0 - math.exp(-r_rep / r_star))

    # 1) Value retention at 4 epochs (R_D = 3 repeats) vs 64 epochs (R_D = 63) vs infinite-epoch ceiling
    u_d_b = 100.0  # in billions (100B unique tokens)
    d_eff_4ep = eff_units(u_d_b, r_rep=3.0, r_star=rd_star)  # 4 epochs -> D = 400B
    retention_4ep = d_eff_4ep / (4.0 * u_d_b)  # ~0.931 (>93% of fresh-token value!)
    d_eff_64ep = eff_units(u_d_b, r_rep=63.0, r_star=rd_star)
    d_eff_asymp = u_d_b * (1.0 + rd_star)  # strict ceiling: 16.3878 * U_D = 1638.8B

    # 2) Hidden near-duplicate inflation trap:
    # Raw corpus claims "400B tokens" trained for 4 nominal epochs (D = 1600B), believing D' = 1490.3B.
    # If average near-dup cluster size is c_dup = 5 -> true unique U_true = 80B, true epochs = 20 (R_true = 19),
    # slashing true effective tokens down to 952.9B (a 36% loss of effective data)!
    d_eff_naive_belief = eff_units(400.0, r_rep=3.0, r_star=rd_star)
    d_eff_true_with_dups = eff_units(80.0, r_rep=19.0, r_star=rd_star)

    # 3) Compute-optimal allocation shift under fixed U_D = 100B (U_N_cap = 0.051 * U_D = 5.10B) and 36x compute:
    # Because R_N* (5.31) < R_D* (15.39), excess parameters decay ~2.9x faster than repeated tokens!
    u_d = 100e9
    u_n_cap = u_d * 0.051  # 5.10B

    def dc_loss_eq17(n: float, d: float) -> float:
        un = min(u_n_cap, n)
        ud = min(u_d, d)
        rn = max(0.0, (n / un) - 1.0)
        rd = max(0.0, (d / ud) - 1.0)
        np = eff_units(un, rn, rn_star)
        dp = eff_units(ud, rd, rd_star)
        return a_coef / (np**alpha_c) + b_coef / (dp**beta_c) + e_irr

    mult = 36.0
    nd_tot = (u_n_cap * u_d) * mult
    n_chin = u_n_cap * math.sqrt(mult)  # 30.60B @ 6.00 epochs
    d_chin = u_d * math.sqrt(mult)
    loss_chin = dc_loss_eq17(n_chin, d_chin)

    best_n, best_loss = n_chin, loss_chin
    for i in range(10, 400):
        nc = u_n_cap * (i / 20.0)
        dc = nd_tot / nc
        lv = dc_loss_eq17(nc, dc)
        if lv < best_loss:
            best_loss = lv
            best_n = nc

    return {
        "retention_4ep": retention_4ep,
        "d_eff_4ep": d_eff_4ep,
        "d_eff_64ep": d_eff_64ep,
        "d_eff_asymp": d_eff_asymp,
        "d_eff_naive": d_eff_naive_belief,
        "d_eff_true_dups": d_eff_true_with_dups,
        "n_chinchilla_b": n_chin / 1e9,
        "best_n_dc_b": best_n / 1e9,
        "epochs_dc": (nd_tot / best_n) / u_d,
        "loss_chin": loss_chin,
        "best_loss_dc": best_loss,
    }


if __name__ == "__main__":
    mh = verify_minhash_lsh_and_fineweb_scope()
    assert abs(mh["tau"] - 0.719008) < 1e-5 and mh["p_030"] < 0.002 and abs(mh["p_080"] - 0.923548) < 1e-5
    assert mh["j_err"] < 0.05
    assert mh["survivors_dedup_first"] == 0.0 and mh["survivors_filter_first"] == 2.0
    assert mh["per_dump_avg_q"] > mh["global_avg_q"] + 0.14, "Global dedup across crawls dilutes evergreen high-quality share!"

    dm = verify_doremi_and_data_mixing_laws()
    assert dm["doremi_noisy_weight"] > 0.75, "Unfiltered high-entropy noisy domain hijacks DoReMi Group-DRO weights!"
    assert dm["loss_doremi_noisy"] > dm["loss_uniform"] > dm["loss_mixlaw_opt"]
    assert dm["opt_r_noisy"] == 0.0 and dm["opt_r_code"] > 0.50

    dc = verify_data_constrained_scaling_and_dup_inflation()
    assert dc["retention_4ep"] > 0.93 and dc["d_eff_64ep"] < dc["d_eff_asymp"]
    assert dc["d_eff_true_dups"] < 0.65 * dc["d_eff_naive"], "Undeduplicated 5x clusters slash true effective tokens by >35%!"
    assert dc["best_n_dc_b"] < dc["n_chinchilla_b"] and dc["best_loss_dc"] < dc["loss_chin"]

    print(
        f"[MinHash & FineWeb] tau=(1/14)^(1/8)={mh['tau']:.4f}, P(s=0.30)={mh['p_030']:.4f}, P(s=0.80)={mh['p_080']:.4f}; "
        f"Bridge_Survivors(dedup_first={int(mh['survivors_dedup_first'])} vs filter_first={int(mh['survivors_filter_first'])}); "
        f"AvgQuality(per_dump={mh['per_dump_avg_q']:.3f} vs global_dedup={mh['global_avg_q']:.3f})"
    )
    print(
        f"[DoReMi vs MixingLaws] NoisyDomain_DRO_weight={dm['doremi_noisy_weight']:.3f}; "
        f"TargetValLoss: DoReMi_noisy={dm['loss_doremi_noisy']:.4f} > Uniform={dm['loss_uniform']:.4f} > "
        f"MixLaw_Opt={dm['loss_mixlaw_opt']:.4f} (opt_r=[{dm['opt_r_code']:.2f}, {dm['opt_r_web']:.2f}, {dm['opt_r_noisy']:.2f}])"
    )
    print(
        f"[Data-Constrained Scaling] 4ep_retention={dc['retention_4ep']:.3f} (D'_64ep={dc['d_eff_64ep']:.1f}B < asymp={dc['d_eff_asymp']:.1f}B); "
        f"DupTrap_D'(nominal_4ep={dc['d_eff_naive']:.1f}B vs true_20ep={dc['d_eff_true_dups']:.1f}B); "
        f"OptModel(Chinchilla={dc['n_chinchilla_b']:.2f}B@6.00ep -> DC_Opt={dc['best_n_dc_b']:.2f}B@{dc['epochs_dc']:.2f}ep)"
    )
```

运行输出：

```text
[MinHash & FineWeb] tau=(1/14)^(1/8)=0.7190, P(s=0.30)=0.0009, P(s=0.80)=0.9235; Bridge_Survivors(dedup_first=0 vs filter_first=2); AvgQuality(per_dump=0.445 vs global_dedup=0.264)
[DoReMi vs MixingLaws] NoisyDomain_DRO_weight=0.791; TargetValLoss: DoReMi_noisy=2.1654 > Uniform=1.6325 > MixLaw_Opt=1.3960 (opt_r=[0.61, 0.39, 0.00])
[Data-Constrained Scaling] 4ep_retention=0.931 (D'_64ep=1613.1B < asymp=1638.8B); DupTrap_D'(nominal_4ep=1490.3B vs true_20ep=952.9B); OptModel(Chinchilla=30.60B@6.00ep -> DC_Opt=23.97B@7.66ep)
```

## 延伸 / 追问

**追问 1：词面级 `MinHash` 近重复去重与向量级语义去重（`SemDeDup`, Abbas et al. 2023）在万亿级流水线中该如何分工，为什么绝对不能直接用单一全局余弦阈值一刀切删样本？**

两者必须按**“词面先砍克隆、语义后筛同质信号、按簇价值分层留存”**的顺序级联：① 先跑便宜且边界确定的词级 5-gram `MinHash + LSH`（或后缀数组精确子串去重）清除转载克隆与机器模板，避免海量近似文本挤爆下游向量聚类桶；② `SemDeDup` 利用预训练编码器提取文档嵌入并做 $k$-means 聚类，仅在同簇内部移除余弦相似度高于阈值 $\epsilon$ 的冗余点。工程上若用全局单一阈值（如 `cos > 0.90` 直接删）会触发严重**过度删除（Over-deduplication）**——例如同一道竞赛数学题的三种不同证明路径（代数法、几何法、归纳法）题面高度相似、句向量极近，一刀切会系统性抹杀推理多样性！因此必须按数据域与可验证性分层校准“删除率 vs 分层留出集收益”拐点，在高价值数学/代码簇内结合程序 AST 或推理步骤签名保留多条异构代表，并对被删样本做人工抽检监控误杀率。

**追问 2：当语料源从离线快照变为每日持续抓取的流式网页（没有天然固定的 96 个归档快照边界）时，该如何设计增量去重索引而不重蹈“全局去重劣化”覆辙？**

流式生产的最佳实践是**“滑动时间窗内近重复去重 + 跨窗高频模板/污染指纹定点精准拦截”**：① 按固定摄入时间窗（如每 `2~4` 周或固定百亿词元批次）切分逻辑分片，在单窗内独立运行 `datatrove` 四阶段 MinHash-LSH（将 `window_id` 纳入分桶隔离命名空间），既消除短期突发转载洪峰，又允许跨季度持续活跃的高权威参考文档保留合理的自然出现频次；② 跨时间窗仅维护两张全局持久索引（可通过 `MinhashDedupBuckets(index_folder=...)` 或行级精确哈希实现）：一张是高频网页导航/免责声明等行级样板戏黑名单（Sentence/Boilerplate Dedup），另一张是全量评测基准的 13-gram / 8-gram **去污指纹库（Decontamination Index）**，确保测试题零泄漏的同时不伤害长周期高质知识分布。

**追问 3：用 1M~280M 小代理模型优化出的域混合配比（如 `DoReMi`、`Data Mixing Laws` 或 `RegMix`）迁移到 70B+ 旗舰模型时，在什么条件下会打破“秩不变性（Rank Invariance）”而失效？该如何防御？**

小模型代理依赖的核心假设是“配比 $\mathbf{r}$ 在小规模验证损失上的优劣排序在大规模上保持单调一致”，但该假设在两类场景下会局部破裂：① **容量门控型高阶推理数据**（如超长链形式化数学证明、跨文件大型仓库提交记录）在 1M~100M 极小模型上因模型容量不足完全学不动、损失降幅微弱，代理回归会低估其在大模型涌现区间的边际价值；② **目标错位**，即预训练交叉熵损失与后训练指令遵循、工具调用成功率并非严格线性对应。防御手段是采用**“嵌套尺度外推 + 退火探针复核 + 留一源消融”**：先用 `Data Mixing Laws` 嵌套步数与多档模型规模（如 `100M -> 400M -> 1B`）检验交互系数 $t_{ij}$ 是否随规模漂移，对高阶代码/推理域设定保底配额下限；在注入百亿主模型长跑前，先在已有大模型 Checkpoint 上跑短程退火探针（Annealing Probe）并检查各域独立去污留出集，确认主域涨分未引发通用/多语言切片负迁移后再锁定配比。

## 常见误区

- **误区一：认为预训练语料去重越彻底越好（跨全量历史快照做一次全局 MinHash 必然优于单快照去重），或者认为去重和质量过滤谁先谁后结果一样**。`FineWeb` 实证表明跨 96 个快照全局去重会把跨年存活的常青优质教程削成单份，反而让旧快照中一次性出现的低质广告页占比飙升；而 `datatrove` 并查集聚类不按质量选根，若将质量过滤放在 MinHash 之后，低质模板桥接页一旦当选簇根又被后置过滤器剔除，会连带误杀整簇优质文档。
- **误区二：认为无需先清洗脏数据，直接跑一遍 `DoReMi`（Group DRO）就能自动把垃圾网页权重降为 `0` 并直接拿去训大模型**。`DoReMi` 最大化的是相对参考模型的正超额损失 $\max(\ell_\theta - \ell_{\text{ref}}, 0)$；未过滤的随机爬虫噪声或混杂垃圾域因损失迟迟无法收敛，反而会被 Group DRO 当作“最难学懂的弱势域”持续追投权重（最坏域劫持），因此必须先做分域清洗，或改用面向目标验证集优化的 `Data Mixing Laws` / `RegMix`。
- **误区三：认为“重复训练 4 个 Epoch 无损”是一条与去重状态和训练阶段无关的普适常数，或者在独特数据不足时仍按标准 Chinchilla 比例同步放大模型参数量**。Muennighoff et al. 的 4 Epoch 近似无损结论严格建立在**彻底去重后的真实独特词元 $U_D$** 与**自监督预训练阶段**之上——未去重的 `5x` 转载簇会把名义 4 Epoch 暗中放大为真实 20 Epoch，后训练 SFT/DPO 重复数轮就会严重过拟合；且因过剩参数半衰期（$R_N^* \approx 5.31$）远短于数据重复半衰期（$R_D^* \approx 15.39$），独特词元受限时应选更小模型训更多轮次，而非堆大空转参数。

## 参考

- [Question406/LLM-interview-handbook — `dt-global-dedup.md`、`dt-dclm-wet.md`、`dt-doremi-mix.md` & `dt-repeat-epoch.md`（Pinned Commit `ff48b0cc`）](https://github.com/Question406/LLM-interview-handbook/blob/ff48b0ccb31c5361ff54cdc5f7b0ca13479e5952/content/handbooks/data-team-interview/questions/labs/dt-global-dedup.md)（公开数据工程面试题线索来源：涵盖 FineWeb 快照去重边界、DCLM WARC 抽取、DoReMi 迁移局限与受限词元多轮训练；核实日期：2026-12-23）
- [Penedo et al., *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale* (NeurIPS 2024 Datasets & Benchmarks, arXiv:2406.17557v2)](https://arxiv.org/abs/2406.17557) 与官方流水线源码 [huggingface/datatrove — `examples/fineweb.py` & `src/datatrove/pipeline/dedup/minhash.py`（Pinned Commit `441859a8`）](https://github.com/huggingface/datatrove/blob/441859a817523971db38ced2612b08f80b194d76/src/datatrove/pipeline/dedup/minhash.py)
- [Li et al., *DataComp-LM: In Search of the Next Generation of Training Sets for Language Models* (NeurIPS 2024, arXiv:2406.11794v4)](https://arxiv.org/abs/2406.11794) 与官方代码库 [mlfoundations/dclm（Pinned Commit `361714bd`）](https://github.com/mlfoundations/dclm/tree/361714bdd60bb9b7f4b2d8354cebbf0dec0c329e)
- [Xie et al., *DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining* (NeurIPS 2023, arXiv:2305.10429v4)](https://arxiv.org/abs/2305.10429) 与源码 [sangmichaelxie/doremi — `doremi/trainer.py`（Pinned Commit `7cde52d1`）](https://github.com/sangmichaelxie/doremi/blob/7cde52d1848737aa967ecbdb9e643cf334de160d/doremi/trainer.py)
- [Ye et al., *Data Mixing Laws: Optimizing Data Mixtures by Predicting Language Modeling Performance* (ICLR 2025, arXiv:2403.16952v2)](https://arxiv.org/abs/2403.16952)、[Liu et al., *RegMix: Data Mixture as Regression for Language Model Pre-training* (ICLR 2025, arXiv:2407.01492v2)](https://arxiv.org/abs/2407.01492)（源码 [sail-sg/regmix `dd9d1c3b`](https://github.com/sail-sg/regmix/tree/dd9d1c3b2d7c1756b1a90f0ad7603068e9856cc6)）以及 [Muennighoff et al., *Scaling Data-Constrained Language Models* (NeurIPS 2023, arXiv:2305.16264v5)](https://arxiv.org/abs/2305.16264)
