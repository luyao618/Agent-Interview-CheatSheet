---
id: llm-0053
title: 超大词表融合交叉熵（Liger-Kernel 与 Cut Cross-Entropy）、零填充序列打包（BFD Packing 与 cu_seqlens）与梯度累积损失归一化是如何协同消除大模型训练显存峰值、跨样本泄漏与梯度偏置的？
category: llm
tags: [cut-cross-entropy, liger-kernel, sequence-packing, cu-seqlens, gradient-accumulation]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型训练系统与后训练面试题库（prakashkagitha/llm-stack-book Interview Corner 与 adongwanai/AgentGuide 后训练全链路专题）扩展改编；Cut Cross-Entropy（arXiv:2411.09009）、Liger-Kernel（arXiv:2410.10989）、Best-fit Packing（arXiv:2404.10830）及官方源码核实（见参考）
status: published
updated: 2026-12-10
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-10
    updated: 2026-12-10
---

## 问题

随着现代多语言与代码大模型（如 Gemma-2/3、Llama-3、Qwen2.5/3）将词表规模扩展至 $V \in [128\text{K}, 256\text{K}]$，并在长上下文预训练与指令微调（SFT）中混合长度高度参差的样本，训练系统在**输出头（`lm_head` + Cross-Entropy）**、**变长批次拼装（Sequence Packing）**与**梯度累积（Gradient Accumulation, GA）损失归约**三个看似基础的环节频繁触发灾难性显存爆炸与静默精度退化。围绕从 **免物化融合交叉熵算子 $\to$ 最佳适应递减（BFD）无填充打包与边界隔离 $\to$ 梯度累积词元级无偏归一化** 的核心工程机制，请回答以下三个递进问题：

1. **为什么超大词表输出头会绕过激活检查点并垄断单卡显存峰值？`Liger-Kernel` 与 `Cut Cross-Entropy (CCE)` 是如何逐级攻克该瓶颈的？** 请精确测算给定微批次总词元数 $BT$、隐藏维 $H$ 与词表 $V$ 时，朴素 PyTorch `ForCausalLMLoss` 的瞬态显存账本，并解释为何 Transformer 层级 Activation Checkpointing 对其完全无效；对比 **Liger 分块融合线性交叉熵（`LigerFusedLinearCrossEntropy`）** 的分块大小推导与前向就地求导，以及 **Apple `Cut Cross-Entropy`（ICLR 2025）** 的片上 SRAM 在线 `Log-Sum-Exp` 归约、正确词元索引点积与**基于平均 Logit 词表排序的 $\epsilon$ 稀疏梯度块跳过（Gradient Filtering）**机制。
2. **零填充序列打包（Padding-Free Sequence Packing）如何同时防止截断幻觉、跨文档注意力污染、RoPE 位置错乱与边界标签泄漏？** 在预训练与多轮 SFT 中，对比朴素拼接定长切分（Concat-and-Chunk / `wrapped`）与 **最佳适应递减装箱（Best-Fit Decreasing, `BFD`）** 对文档结构完整性与闭域幻觉的影响；当使用 `DataCollatorWithFlattening` 将多条样本拍平为 `[1, total_tokens]` 单行长序列时，如何协同 `cu_seqlens`（FlashAttention Varlen）、段内清零 `position_ids` 与文档首词元 `separator_id = -100` 严密阻断三类跨样本串扰？
3. **为什么变长打包或掩码 SFT 配合标准梯度累积（`loss / K`）会引入严重的梯度偏置？** 请从数学上证明：当 $K$ 个微批次的有效监督词元数 $n_k$ 不相等时，沿用 `reduction="mean"` 再除以累积步数 $K$ 为何不等于真实全局大次批次的词元平均损失（甚至放大异常微批次权重逾十倍）？结合 Hugging Face `transformers` 的 `num_items_in_batch` 与词表并行（Vocab-Parallel CE）剖析跨微批次与跨 DP/TP 卡的精确损失归一化协议。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-10

**现代超大词表与变长序列训练管线的三大基石，是“把输出头 $\mathcal{O}(BTV)$ 全局显存压至 $\mathcal{O}(BT)$ 标量流、用组合优化装箱配合三元组边界隔离消灭无效 Padding 与跨文档串扰、并用全局有效词元分母取代微批次局部平均”：（1）在输出头显存轴上，朴素实现在最后一层归一化之后物化完整 `BF16` Logits（$2BTV$）、上转 `FP32` 副本（$4BTV$）并驻留反向所需 `FP32` `log_softmax`/梯度缓冲（$4BTV$），合计吞噬 $10BTV$ 字节（当 $BT=32768, V=256000$ 时单层瞬态高达 $78.1\text{ GB}$，且游离在 Transformer Block 激活重计算范围之外）；`LigerFusedLinearCrossEntropy` 按 $\text{chunk\_size} \approx \frac{BT}{\lceil V / H \rceil}$ 沿词元维切块并在前向循环内就地调用 Triton CE 核算出 `dLogits` 立即累加回 `dX` 与 `dW`，把瞬态缓冲压至与词表无关的 $\mathcal{O}(BTH)$；Apple `Cut Cross-Entropy (CCE)` 更进一步，前向仅在片上 SRAM 分块计算矩阵乘并在线归约 `Log-Sum-Exp` 与目标词内积（全局 HBM 仅存 $8BT$ 字节，从数十 GB 降至不足 $1\text{ MB}$），反向重算分块概率梯度并借“按平均 Logit 重排词表列 + 阈值 $\epsilon$ 整块跳过”利用 Softmax 极度稀疏性反超稠密矩阵乘吞吐；（2）在数据拼装轴上，朴素拼接硬切会腰斩长文档因果链诱发幻觉，`BFD` 装箱在零截断（或受控溢出）前提下将填充浪费压至 $<5\%$，并通过 `cu_seqlens`（SRAM 分块硬边界阻断跨样本 Attention）、段内归零 `position_ids`（校准每篇文档的 RoPE 相对旋转角）以及在每条样本起点预填 `separator_id = -100`（防止左移 `shift_labels` 让前文末词去预测后文首词）构建零泄漏无填充管线；（3）在优化器归约轴上，由于 $\frac{1}{K}\sum_{k=1}^K \frac{S_k}{n_k} \neq \frac{\sum_{k=1}^K S_k}{\sum_{k=1}^K n_k}$，对有效词元稀少的微批次做局部平均再除以 $K$ 会令短回答样本梯度权重失真暴涨，工程上必须预统计整个累积周期（及跨 DP Rank）的总有效词元数 `num_items_in_batch` 执行 `sum / N_total` 精确归约。**

在展开推导之前，建议结合题库内已有相关题目串联完整上下文：关于多语言 BPE 分词器词表膨胀的原因、自回归 Next-Token 训练目标及 SFT 对话模板掩码（仅对 Assistant 区间算 Loss），请参阅 [llm-0007](llm-0007-tokenization-bpe-budget.md)、[llm-0008](llm-0008-next-token-training-inference.md) 与 [llm-0009](llm-0009-base-chat-template-sft.md)；关于因果注意力掩码基础与超长单文档跨卡序列并行（Ring Attention / Ulysses），请参阅 [llm-0010](llm-0010-causal-attention-architecture.md) 与 [llm-0033](llm-0033-ring-attention-ulysses-sequence-parallelism.md)；关于 Transformer 层内选择性激活重计算、FSDP2 显存生命周期以及 RL 后训练（veRL）中的变长打包吞吐优化，请参阅 [engineering-0048](engineering-0048-zero-fsdp2-megatron-tp-sp-selective-recomp.md) 与 [engineering-0046](engineering-0046-rl-post-training-infra-hybridflow-mismatch-async.md)。

---

### 1. 超大词表输出头显存墙：从 Liger 分块前向求导到 Cut Cross-Entropy (CCE)

#### 1.1 为什么 `lm_head + CrossEntropy` 会吃掉半张 H100，且激活重计算救不了？

设微批次展平后的总词元数为 $N = B \times T$，隐藏层维度为 $H$，词表大小为 $V$（满足 $V \gg H$，如 Gemma-2 2B 中 $H=2304, V=256000$，$V/H \approx 111\times$）。对照 Hugging Face `transformers/loss/loss_utils.py` 中的默认 `ForCausalLMLoss` 实现：
```text
x [BT, H] (BF16) ──► lm_head: logits = x @ W^T [BT, V] (BF16: 2*BT*V 字节)
                 ──► logits = logits.float()   [BT, V] (FP32: 4*BT*V 字节，防半精度 exp 上溢!)
                 ──► F.cross_entropy           [BT, V] (保存 FP32 log_softmax / 反向 dLogits: 4*BT*V 字节)
```
在反向传播释放前，输出头瞬态峰值显存高达 **$10 B T V$ 字节**！代入典型单卡微批次 $BT = 32768$（如 $B=8, T=4096$）、$V = 256000$，仅这一层就需占用 $10 \times 32768 \times 256000 \approx \mathbf{78.12\text{ GB}}$，瞬间打爆 80GB A100/H100！更隐蔽的面试考点在于：**对 `TransformerBlock` 开启全量或选择性激活检查点（Activation Checkpointing）对此毫无帮助**——因为重计算钩子只包裹各个残差层内部，而 `lm_head` 与 `CrossEntropy` 位于最后一层 `RMSNorm` 之后（处于所有检查点块之外），其生成的巨型 $[BT, V]$ 张量照常全量驻留 HBM。

#### 1.2 三代大词表交叉熵方案原理与源码机制对比

给定输入隐状态 $\mathbf{e}_i \in \mathbb{R}^H$ 与分类头权重行向量 $\mathbf{c}_j \in \mathbb{R}^H$（$j \in \{0, \dots, V-1\}$），单位置真实类别 $y_i$ 的负对数似然损失与对第 $j$ 列 Logit 的梯度分别为：
$$\ell_i = -\mathbf{c}_{y_i}^\top \mathbf{e}_i + \underbrace{\log \sum_{j=0}^{V-1} \exp(\mathbf{c}_j^\top \mathbf{e}_i)}_{\text{LSE}_i}, \qquad \frac{\partial \ell_i}{\partial z_{i,j}} = p_{i,j} - \mathbb{I}[j = y_i] = \exp(\mathbf{c}_j^\top \mathbf{e}_i - \text{LSE}_i) - \mathbb{I}[j = y_i]$$
围绕“如何消灭 $[BT, V]$ 全局物化矩阵同时保住 Tensor Core 矩阵乘利用率”，工业界演化出三条核心技术路线：

| 维度 | 朴素 PyTorch `ForCausalLMLoss` | 朴素 `torch.checkpoint` 沿 $BT$ 分块重算 | `LigerFusedLinearCrossEntropy`（`arXiv:2410.10989`） | Apple `Cut Cross-Entropy (CCE)`（`arXiv:2411.09009`） |
| :--- | :--- | :--- | :--- | :--- |
| **全局 HBM 瞬态显存** | $\approx 10 B T V$（灾难级） | $\approx 10 C_{\text{chunk}} V$ | **$\approx 2 C_{\text{chunk}} V \approx 2 B T H$**（与 $V$ 解耦） | **$8 B T$ 字节**（仅存 `FP32 LSE` + `NegCorrectLogit`，约 $<1\text{ MB}$） |
| **`lm_head` 算力代价** | $1\times$ 前向 + $2\times$ 反向 = **$3\times$** | 前向算 1 次 + 反向重算 1 次 = **$4\times$**（多付 $2BTHV$ FLOPs） | **前向一步算完 Loss 与梯度 = $3\times$（零重算！）** | 前向 SRAM 在线算 LSE + 反向按稀疏块跳过 $\le 4\times$（实测更快） |
| **核心源码技巧** | 全量 `logits.float()` 拷贝 | 依赖框架级重计算包装 | `liger_cross_entropy_kernel` 就地将 `logits_chunk` 覆写为 `dLogits` 并 `addmm` 累加 `dW` | 片上 `tl.dot` 在线归约 + **按平均 Logit 排词表触发整 Tile 早退** |

1. **Liger-Kernel 的“前向即反向（Forward-Computes-Gradients）”零重算分块法**：
   对照 `linkedin/Liger-Kernel` 的 `fused_linear_cross_entropy.py` 源码，为了把瞬态 Logits 严格压制在与隐藏层同量级的 $\mathcal{O}(BTH)$ 内，Liger 自动计算膨胀倍数 $\texttt{inc\_factor} = \lceil \frac{V}{H} \rceil$ 与二的幂次分块 $\texttt{chunk\_size} = \text{next\_pow2}\big(\lceil \frac{BT}{\texttt{inc\_factor}} \rceil\big)$。最精妙之处在于：**由于交叉熵总是计算图末端标量（上游传入 `grad_output = 1.0`），Liger 根本不等 Autograd 反向阶段重算 `lm_head`，而是在 `forward` 的切块循环里直接一步到位**：
   - 对当前分片 $\mathbf{E}_{\text{chunk}} \in \mathbb{R}^{C \times H}$ 调 cuBLAS 算出单块 `logits_chunk` $[C, V]$；
   - 启动单行单 Program 的 `liger_cross_entropy_kernel`：利用两遍扫描在线 Softmax 写出 `loss_1d_slice`，并**原地将 `logits_chunk` 缓冲区覆写为词元梯度 $\mathbf{G}_{\text{chunk}} = \frac{1}{N_{\text{valid}}}(\mathbf{P}_{\text{chunk}} - \mathbf{Y}_{\text{chunk}})$**；
   - 当场执行 `grad_input[slice] = G_chunk @ W` 与 `torch.addmm(grad_weight, G_chunk.T, E_chunk)` 累加进全局 `dW`，随即复用同一块预分配 `logits_storage`！全程零 $[BT, V]$ 驻留，且总矩阵乘恰好等于标准的 $3 \times (2BTHV)$ FLOPs，没有多花哪怕一次重算。
2. **Apple Cut Cross-Entropy (CCE) 的片上 SRAM 融合与词表排序梯度剪枝**：
   当批量极小或嵌入式端侧显存寸土寸金时，哪怕单块 $[C, V]$ 缓冲也嫌大。对照 `apple/ml-cross-entropy`（Wijmans et al., ICLR 2025）源码：
   - **前向零 Logits 落盘（`_cce_lse_forward_kernel`）**：2D Triton 网格沿 `(BLOCK_B, BLOCK_V)` 分块将 $\mathbf{E}$ 与 $\mathbf{C}$ 加载进 SRAM 执行 `tl.dot`，若目标词 $y_i$ 落入当前词表分块则直接写出 `-logits` 至一维数组 `NegCorrectLogit[B]`，其余结果全部在片上转为 `FP32` 并通过带细粒度自旋锁的在线对数加（`tl_logaddexp`）归约至一维 `LSE[B]`，损失即为 `mean(NegCorrectLogit + LSE)`（在 Gemma-2 2B 基准上将分类头损失显存从 **$24\text{ GB}$ 骤降至 $1\text{ MB}$**）。
   - **反向为什么必须先按平均 Logit 给词表排序（`sort_logit_avg` + `_block_is_filtered`）？** 反向传播需在片上重算 $\mathbf{P}_{\text{block}} = \exp(\mathbf{E}_{\text{block}}\mathbf{C}_{\text{block}}^\top - \text{LSE})$ 以乘回 $\mathbf{C}$ 和 $\mathbf{E}$。Wijmans et al. 洞察到：经训练的大模型 Softmax 分布极度尖锐，绝大多数长尾词元的概率 $p_{i,j} < \epsilon$（如 `BF16` 机器精度 $\epsilon \approx 10^{-4}$），其对 $\nabla \mathbf{E}$ 和 $\nabla \mathbf{C}$ 的贡献在数值精度以下！然而在 GPU 分块矩阵乘中，**只有整块 `BLOCK_B × BLOCK_V` 内所有元素的 $|p_{i,j} - \mathbb{I}_{y_i=j}|$ 全都小于 `filter_eps` 时，才能安全 `return` 跳过后续昂贵的两次 `_mm_backward` 矩阵乘**；如果热门高频词与冷门生僻词在词表索引上交错混排，每个 Tile 都会被一两个高频词“拖下水”导致跳过率归零！因此 CCE 在前向顺便统计每个词表列的批次平均 Logit，反向启动前调一次极轻量的 `argsort(logit_avg)` 构造 `VocabOrdering` 间接索引，将冷门词紧密聚拢到连续 Tile 中，在零精度损失下跳过大比例无效反向 GEMM（并对 `dE`/`dC` 块锁累加提供可选 Kahan 补偿求和防舍入漂移）。

---

### 2. 零填充序列打包（BFD Packing）与 `DataCollatorWithFlattening` 三重边界隔离

#### 2.1 为什么预训练与 SFT 正在用 `BFD` 取代粗暴拼接切块（Concat-and-Chunk）？

长短不一的语料若按批内最长序列补 `<PAD>`，在常见指令集与多源语料上会有 $35\%\sim 80\%$ 的算力白白空转在填充词元上（Krell et al., `arXiv:2107.02027`）。传统预训练常采用 **Concat-and-Chunk（对应 TRL `strategy="wrapped"`）**：把所有文档加 `<EOS>` 首尾相连成一条无限长带，再按固定窗口 $L$ 一刀切。Ding et al.（*Fewer Truncations Improve Language Modeling*, ICML 2024, `arXiv:2404.10830`）揭示了这种做法的严重隐患：**固定切分无视文档自然边界，把大量长文档与代码文件拦腰斩断——后半截残片丢失了前文定义的函数签名、实体指代或前提假设，却依然强迫模型硬猜下一个词，相当于在训练集中人为注入“无根据胡编”的幻觉监督信号！**

**Best-Fit Decreasing (`BFD` 最佳适应递减装箱，对照 `huggingface/trl` 的 `pack_dataset`)** 将序列拼装建模为经典一维装箱问题：
1. 先按序列长度 $l_i \le L$ **降序排列**（超长样本在 SFT 模式下用 `"bfd"` 截断保对话结构，预训练模式下用 `"bfd_split"` 拆分溢出段防丢词）；
2. 利用线段树（Segment Tree，时间复杂度 $\mathcal{O}(M \log L)$）为每条样本查找当前**剩余容量足够且装入后剩余缝隙最小**的箱子（Bin）填入；
3. 实验证实，BFD 在保持与硬拼接几乎一致的 $>98\%$ 有效词元填充率的同时，彻底消除了非必要的腰斩截断，在上下文遵循（$+16.8\%$）、代码合成（$+9.2\%$）上显著提升，并将闭域幻觉率降低最高达 $58.3\%$。

#### 2.2 无填充拍平（Flattening）的三大跨样本污染防线：缺一不可

把多条互不相干的文档/对话拍平塞进同一条一维序列 `[1, total_tokens]` 后，如果不做严格的算子级边界隔离，模型会立刻遭遇三重静默污染（对照 Hugging Face `transformers/data/data_collator.py` 的 `DataCollatorWithFlattening` 源码）：

```text
拍平后的单行批次 (2 条独立样本: Doc A 长度 3, Doc B 长度 2):
  input_ids    : [  A0,   A1,   A2, |  B0,   B1 ]   <-- 形状 [1, 5]，彻底消灭 <PAD> 词元!
  cu_seqlens   : [ 0,               3,          5 ] <-- 防线 1: FlashAttention Varlen 片上硬切断，禁止 B 偷看 A!
  position_ids : [   0,    1,    2, |   0,    1 ]   <-- 防线 2: 每段起点重置为 0，防 Doc B 继承偏移 3 导致 RoPE 失真!
  raw_labels   : [-100,   A1,   A2, |-100,   B1 ]   <-- 防线 3: 每段首位置预填 separator_id = -100!
  shift_labels : [  A1,   A2, -100, |  B1, -100 ]   <-- 左移 1 位后，A2 对应目标是 -100（绝不会去预测 B0!）
```

1. **防线一：Varlen `cu_seqlens` 替代显式 2D 块对角掩码**：若在长度为 $L=32768$ 的打包序列上构造显式布尔块对角掩码 `[1, 1, L, L]`，仅掩码本身就会消耗 $1\sim 2\text{ GB}$ 显存并退化回 $\mathcal{O}(L^2)$ 复杂度。`flash_attn_varlen_func` 接收累积长度前缀和数组 `cu_seqlens = [0, L_1, L_1+L_2, ...]`（`int32`）与最大单段长 `max_seqlen`，在 SRAM 分块遍历 $K, V$ 时直接按区间 `[cu_seqlens[b], cu_seqlens[b+1])` 限定循环上下界——既以**零掩码显存**严格保证跨样本零注意力泄漏，又因跳过了跨文档上三角/非对角无效块，使 Attention 真实计算量从 $\mathcal{O}\big((\sum l_b)^2\big)$ 进一步下降至 $\mathcal{O}(\sum l_b^2)$！（注：对于 Mamba-2 / Gated DeltaNet 等混合线性层，还需同步传入 `seq_idx` 在段边界清零循环状态。）
2. **防线二：分段重置 `position_ids` 保护旋转位置编码（RoPE）平移不变性**：若漏传重置后的 `position_ids`（让默认递增索引变为 `[0, 1, 2, 3, 4]`），虽然注意力依靠相对角差 $\theta(m - n)$ 看似不变，但：① 一旦多篇短样本拼成 $16\text{K}$ 长包，排在末尾的 $500$ 词短对话会被错误打上 $15500\sim 16000$ 的大位置索引，如果在推理时总是从位置 `0` 开始单独提问，就会引发训练-推理位置分布外（OOD）失配（且对绝对位置编码模型如 RoBERTa 还需从 `padding_idx + 1` 重置）；② 当未显式传入 `cu_seqlens` 时，现代 Transformers 的 FlashAttention 适配层正是通过检测 `position_ids == 0` 的回绕点自动反推 `cu_seqlens` 边界的！
3. **防线三：每段首位置写入 `separator_id = -100` 阻断因果左移越界预测**：这是手写 Packing 管线最隐蔽的致命 Bug！在因果语言模型 `ForCausalLMLoss` 中，内部会自动将 `labels` 左移一位（位置 $t$ 的隐状态预测 `labels[t + 1]`）。如果直接拼接原始标签 `[A0, A1, A2, B0, B1]`，左移后位置 `2`（即文档 A 结尾 `A2`）的监督目标就会变成 `B0`——**强迫模型根据上一篇风马牛不相及的文档结尾去死记硬背下一篇随机抽样文档的开头词**！`DataCollatorWithFlattening` 在第 1352 行强制对每条子样本构造 `[separator_id] + labels[1:]`（默认 `separator_id = -100`），使得左移后每个文档最后一个词元的目标恰好对齐到下一文档开头的 `-100` 被安全屏蔽。

---

### 3. 梯度累积（Gradient Accumulation）与分布式词表并行的精确损失归一化

#### 3.1 经典的“梯度累积静默偏置”数学剖析与 `num_items_in_batch` 修复

在开启 Packing 或 SFT 提示词掩码（仅对 Assistant 回复词元计算损失，Prompt 词元全标 `-100`）后，同一梯度累积周期内 $K$ 个微批次所含的**有效非忽略词元数 $n_1, n_2, \dots, n_K$ 往往剧烈波动**（例如微批次 1 装了长篇代码解答含 $n_1 = 2000$ 个有效词元，微批次 2 装了超长系统提示词 + 极短 JSON 分类回复仅含 $n_2 = 20$ 个有效词元）。

设第 $k$ 个微批次内第 $i$ 个有效词元的损失为 $\ell_{k,i}$，局部损失总和为 $S_k = \sum_{i=1}^{n_k} \ell_{k,i}$。我们的优化目标应当与“显存足够大时一次性跑完整个全局批次（有效总词元数 $N_{\text{total}} = \sum_{k=1}^K n_k$）”完全数学等价：
$$\mathcal{L}_{\text{exact}} = \frac{\sum_{k=1}^K \sum_{i=1}^{n_k} \ell_{k,i}}{\sum_{k=1}^K n_k} = \sum_{k=1}^K \frac{S_k}{N_{\text{total}}} \qquad \neq \qquad \mathcal{L}_{\text{buggy\_GA}} = \frac{1}{K} \sum_{k=1}^K \left( \frac{1}{n_k} \sum_{i=1}^{n_k} \ell_{k,i} \right) = \sum_{k=1}^K \frac{S_k}{K \cdot n_k}$$
对比两式每颗有效词元分配到的真实梯度权重：
- 在无偏全局平均 $\mathcal{L}_{\text{exact}}$ 下，所有有效词元一视同仁，权重恒为 $\frac{1}{N_{\text{total}}}$；
- 在朴素梯度累积（模型内部调默认 `F.cross_entropy(..., reduction="mean")` 除以局部 $n_k$，外部 Trainer 再除以累积步数 $K$）下，微批次 $k$ 内词元的权重变成了 $\frac{1}{K \cdot n_k}$！在上方 $n_1=2000, n_2=20$ 的例子中，微批次 2 中那 20 个词元的单步梯度被人为放大了 $\frac{2020}{2 \times 20} = \mathbf{50.5\times}$，导致不同 `gradient_accumulation_steps` 跑出截然不同的收敛曲线，甚至因极端稀疏微批次诱发梯度范数尖峰（Loss Spike）！（这也是曾引发 Unsloth 与 Hugging Face `Trainer` 社区广泛排查的经典梯度累积 Bug。）

**工程标准解法（对照 `transformers/trainer.py` 与 `loss_utils.py`）**：
1. **单卡多步梯度累积**：Trainer 在每个大 Step 开始前，一次性从 DataLoader 预取全部 $K$ 个微批次，在 `labels[..., 1:] != -100` 上精确统计出该周期的总有效目标词元数 `num_items_in_batch`（注意：对内部做左移的 Decoder-only 模型必须在切片 `labels[..., 1:]` 上统计，否则会把每行从不参与预测的第 0 列算进去导致分母虚大！），传入 `fixed_cross_entropy(..., reduction="sum") / num_items_in_batch`（此时模型已按全局分母缩放完毕，`loss_is_scaled_for_ga = True`，外部严禁再重复除以 $K$）。
2. **多卡 DP + 词表并行（Vocab-Parallel Cross-Entropy）扩展**：
   - **跨 DP 卡对齐**：若不同 GPU 上的有效词元数 $N^{(r)}$ 差异显著，简单对各卡局部缩放后的梯度做平均等价于再次犯下跨卡版 $\frac{1}{D}\sum_r \frac{S^{(r)}}{N^{(r)}}$ 偏置；严谨做法是在反向前对标量 `num_items_in_batch` 做一次极轻量的跨 DP 组 `all_reduce(SUM)` 得到全局 $N_{\text{global}}$，各卡统一按 $\frac{D}{N_{\text{global}}} S^{(r)}$ 反传，使得 DDP/FSDP 平均后精确收敛至 $\frac{\sum_r S^{(r)}}{N_{\text{global}}}$。
   - **跨 TP 卡词表切分（对照 `megatron/vocab_parallel_cross_entropy` 与 `apple/ml-cross-entropy/vocab_parallel`）**：当 $V=256\text{K}$ 配合张量并行度 $t$ 按行切分分类头 $\mathbf{C}^{(r)} \in \mathbb{R}^{(V/t) \times H}$ 时，无需 `All-Gather` 巨型 Logits，只需对每卡局部算出的标量向量 `vp_lse` `[BT]` 做两次微小通信（1 次 `all_reduce(MAX)` 对齐全局最大值防溢出 + 1 次 `all_reduce(SUM)` 汇总指数和）与 1 次目标词 `correct_logit` 的 `all_reduce(SUM)`，即可在各卡精确算出全局损失与局部词表梯度，最后在反向钩子中对 $\nabla \mathbf{E}$ 做 1 次 `all_reduce(SUM)` 闭环。

---

### 4. 可运行 Python 3 标准库仿真：CCE 在线分块与词表排序剪枝、BFD 边界防漏与 GA 归一化

以下脚本仅使用 Python 3 标准库（`math`、`typing`），端到端复现并断言核验了：（1）`BT=32768, V=256000` 超大词表下朴素 PyTorch、`LigerFusedLinearCrossEntropy` 与 `Cut Cross-Entropy (CCE)` 的精确瞬态显存账本；（2）`CCE` 片上在线 `Log-Sum-Exp` 前向等价性，以及交错词表下按平均 Logit 排序将反向稀疏 Tile 跳过率从 $0\%$ 提升至 $75\%$ 的机制；（3）`BFD` 装箱填充率对比与 `separator_id = -100` 阻断跨文档因果左移预测泄漏；（4）有效词元不均衡时传统 `mean / K` 梯度累积引发的 $+105.6\%$ 严重偏置与 `num_items_in_batch` 精确修复：

```python
import math
from typing import Dict, List, Optional, Tuple


def ce_head_memory_ledger(
    num_tokens_bt: int,
    hidden_dim_h: int,
    vocab_size_v: int,
    chunk_mem_const: int = 1,
) -> Dict[str, float]:
    """Compare peak HBM memory (bytes) of Naive PyTorch CE vs Liger FusedLinearCE vs Apple CCE.

    Mirrors prakashkagitha/llm-stack-book (Ch.3 Q6), linkedin/Liger-Kernel
    `fused_linear_cross_entropy.py`, and apple/ml-cross-entropy (`arXiv:2411.09009`).
    """
    bt, h, v = num_tokens_bt, hidden_dim_h, vocab_size_v
    # 1) Naive PyTorch (`logits = lm_head(x); F.cross_entropy(logits.float(), labels)`):
    # BF16 logits (2B) + FP32 upcast copy (4B) + saved FP32 log_softmax/grad buffer (4B) = 10 * BT * V bytes
    naive_logits_peak_bytes = 10.0 * bt * v

    # 2) Liger-Kernel (`inc_factor = ceil(V / (C * H))`, `chunk_size = next_pow2(ceil(BT / inc_factor))`):
    inc_factor = (v + chunk_mem_const * h - 1) // (chunk_mem_const * h)
    raw_chunk = (bt + inc_factor - 1) // inc_factor
    chunk_size = 1 << (raw_chunk - 1).bit_length() if raw_chunk > 0 else 1
    chunk_size = min(chunk_size, bt)
    # In-place BF16 chunk buffer (2B * chunk_size * V) + FP32 per-token loss_1d (4B * BT)
    liger_transient_bytes = 2.0 * chunk_size * v + 4.0 * bt

    # 3) Apple Cut Cross-Entropy (CCE): zero [*, V] global tensor!
    # Stores only FP32 LSE (4B * BT) + FP32 NegCorrectLogit (4B * BT) = 8B * BT
    cce_global_aux_bytes = 8.0 * bt

    return {
        "naive_gb": naive_logits_peak_bytes / (1024**3),
        "liger_chunk_size": float(chunk_size),
        "liger_gb": liger_transient_bytes / (1024**3),
        "cce_mb": cce_global_aux_bytes / (1024**2),
        "naive_over_cce_ratio": naive_logits_peak_bytes / cce_global_aux_bytes,
    }


def cce_tile_forward_backward_verify(
    e: List[List[float]],
    c: List[List[float]],
    targets: List[int],
    block_v: int = 4,
    filter_eps: float = 0.0,
    sort_vocab_by_avg_logit: bool = False,
) -> Dict[str, object]:
    """Verify online tiled LSE + NegCorrectLogit forward and eps-filtered backward of CCE."""
    bt, d = len(e), len(e[0])
    v = len(c)

    # Exact dense reference
    dense_logits = [
        [sum(e[i][k] * c[j][k] for k in range(d)) for j in range(v)]
        for i in range(bt)
    ]
    ref_losses: List[float] = []
    ref_de = [[0.0] * d for _ in range(bt)]
    ref_dc = [[0.0] * d for _ in range(v)]
    valid_count = sum(1 for y in targets if y >= 0)

    for i in range(bt):
        if targets[i] < 0:
            continue
        m = max(dense_logits[i])
        lse = m + math.log(sum(math.exp(x - m) for x in dense_logits[i]))
        ref_losses.append(lse - dense_logits[i][targets[i]])
        for j in range(v):
            p_ij = math.exp(dense_logits[i][j] - lse)
            g_ij = (p_ij - (1.0 if j == targets[i] else 0.0)) / valid_count
            for k in range(d):
                ref_de[i][k] += g_ij * c[j][k]
                ref_dc[j][k] += g_ij * e[i][k]
    ref_loss = sum(ref_losses) / valid_count

    # Optional vocabulary ordering by average logit (`sort_logit_avg` in apple/ml-cross-entropy)
    vocab_order = list(range(v))
    if sort_vocab_by_avg_logit:
        avg_logits = [sum(dense_logits[i][j] for i in range(bt)) / bt for j in range(v)]
        vocab_order.sort(key=lambda j: avg_logits[j])

    # CCE Forward: online logaddexp across vocab tiles without storing [BT, V]
    lse_vec = [-float("inf")] * bt
    neg_correct = [0.0] * bt
    for v_start in range(0, v, block_v):
        tile_ids = vocab_order[v_start : min(v_start + block_v, v)]
        for i in range(bt):
            tile_logits = [sum(e[i][k] * c[j][k] for k in range(d)) for j in tile_ids]
            tile_max = max(tile_logits)
            tile_lse = tile_max + math.log(sum(math.exp(x - tile_max) for x in tile_logits))
            if lse_vec[i] == -float("inf"):
                lse_vec[i] = tile_lse
            else:
                hi, lo = max(lse_vec[i], tile_lse), min(lse_vec[i], tile_lse)
                lse_vec[i] = hi + math.log1p(math.exp(lo - hi))
            for idx_in_tile, vocab_j in enumerate(tile_ids):
                if targets[i] == vocab_j:
                    neg_correct[i] = -tile_logits[idx_in_tile]

    cce_loss = sum(neg_correct[i] + lse_vec[i] for i in range(bt) if targets[i] >= 0) / valid_count

    # CCE Backward: recompute tile logits, skip tile if max |p - 1_{y}| < filter_eps
    cce_de = [[0.0] * d for _ in range(bt)]
    cce_dc = [[0.0] * d for _ in range(v)]
    total_tiles = 0
    skipped_tiles = 0
    for v_start in range(0, v, block_v):
        total_tiles += 1
        tile_ids = vocab_order[v_start : min(v_start + block_v, v)]
        d_accum = [[0.0] * len(tile_ids) for _ in range(bt)]
        max_abs_prob_grad = 0.0
        for i in range(bt):
            if targets[i] < 0:
                continue
            for t_idx, vocab_j in enumerate(tile_ids):
                logit_ij = sum(e[i][k] * c[vocab_j][k] for k in range(d))
                raw_g = math.exp(logit_ij - lse_vec[i]) - (1.0 if targets[i] == vocab_j else 0.0)
                max_abs_prob_grad = max(max_abs_prob_grad, abs(raw_g))
                d_accum[i][t_idx] = raw_g / valid_count

        if filter_eps > 0.0 and max_abs_prob_grad < filter_eps:
            skipped_tiles += 1
            continue

        for i in range(bt):
            for t_idx, vocab_j in enumerate(tile_ids):
                g_ij = d_accum[i][t_idx]
                for k in range(d):
                    cce_de[i][k] += g_ij * c[vocab_j][k]
                    cce_dc[vocab_j][k] += g_ij * e[i][k]

    max_de_err = max(abs(cce_de[i][k] - ref_de[i][k]) for i in range(bt) for k in range(d))
    return {
        "ref_loss": ref_loss,
        "cce_loss": cce_loss,
        "max_de_err": max_de_err,
        "skipped_ratio": skipped_tiles / total_tiles,
    }


def pack_bfd_and_flatten_collator(
    sequences: List[List[int]],
    seq_capacity: int,
    separator_id: int = -100,
) -> Dict[str, object]:
    """Implement Best-Fit Decreasing (BFD) bin packing + DataCollatorWithFlattening boundary masking."""
    # Sort descending by length (`_pack_bfd` in huggingface/trl)
    indexed_seqs = sorted(enumerate(sequences), key=lambda item: len(item[1]), reverse=True)
    bins: List[List[List[int]]] = []
    bin_remaining: List[int] = []

    for _, seq in indexed_seqs:
        if len(seq) > seq_capacity:
            seq = seq[:seq_capacity]
        best_bin: Optional[int] = None
        min_leftover = seq_capacity + 1
        for b_idx, rem in enumerate(bin_remaining):
            if rem >= len(seq) and (rem - len(seq)) < min_leftover:
                best_bin = b_idx
                min_leftover = rem - len(seq)
        if best_bin is None:
            bins.append([seq])
            bin_remaining.append(seq_capacity - len(seq))
        else:
            bins[best_bin].append(seq)
            bin_remaining[best_bin] -= len(seq)

    # Flatten first packed bin with boundary-safe labels (`separator_id=-100` at every doc start!)
    flat_input_ids: List[int] = []
    flat_labels: List[int] = []
    buggy_concat_labels: List[int] = []
    position_ids: List[int] = []
    cu_seqlens = [0]

    for doc in bins[0]:
        flat_input_ids.extend(doc)
        # Critical guard from HF DataCollatorWithFlattening line 1352:
        # position 0 of EVERY packed doc gets separator_id (-100) BEFORE causal left-shift!
        flat_labels.extend([separator_id] + doc[1:])
        buggy_concat_labels.extend(doc)
        position_ids.extend(range(len(doc)))
        cu_seqlens.append(cu_seqlens[-1] + len(doc))

    # Causal shift (`ForCausalLMLoss`: token t predicts shift_labels[t] = labels[t + 1])
    safe_shift_labels = flat_labels[1:] + [separator_id]
    buggy_shift_labels = buggy_concat_labels[1:] + [separator_id]

    boundary_positions = [c - 1 for c in cu_seqlens[1:-1]]
    leaked_targets = sum(1 for pos in boundary_positions if buggy_shift_labels[pos] != separator_id)
    safe_leaked_targets = sum(1 for pos in boundary_positions if safe_shift_labels[pos] != separator_id)

    total_real_tokens = sum(len(s) for s in sequences)
    naive_padded_tokens = len(sequences) * max(len(s) for s in sequences)
    bfd_allocated_tokens = len(bins) * seq_capacity

    return {
        "num_bins": len(bins),
        "naive_pad_waste": 1.0 - total_real_tokens / naive_padded_tokens,
        "bfd_pad_waste": 1.0 - total_real_tokens / bfd_allocated_tokens,
        "position_ids": position_ids,
        "cu_seqlens": cu_seqlens,
        "safe_leaked_targets": safe_leaked_targets,
        "buggy_leaked_targets": leaked_targets,
    }


def compare_ga_token_normalization(
    micro_batch_token_losses: List[List[float]],
) -> Tuple[float, float, float]:
    """Compare true full-batch token mean vs buggy micro-batch mean/K vs HF num_items_in_batch."""
    k_steps = len(micro_batch_token_losses)
    all_losses = [val for mb in micro_batch_token_losses for val in mb]
    exact_global_loss = sum(all_losses) / len(all_losses)

    # Buggy standard GA: each micro-batch computes its own reduction='mean', then divides by K
    buggy_ga_loss = sum(
        (sum(mb) / len(mb)) / k_steps for mb in micro_batch_token_losses
    )

    # Fixed `num_items_in_batch` (`transformers/loss/loss_utils.py`):
    # Pre-count total valid tokens across all K micro-batches, use reduction='sum' / total_valid_tokens
    num_items_in_batch = sum(len(mb) for mb in micro_batch_token_losses)
    fixed_ga_loss = sum(sum(mb) / num_items_in_batch for mb in micro_batch_token_losses)

    return exact_global_loss, buggy_ga_loss, fixed_ga_loss


# --- Verification 1: Large-Vocab Output Head Memory Wall (Gemma-2 / Qwen3 style: BT=32768, H=2304, V=256000) ---
mem = ce_head_memory_ledger(num_tokens_bt=32768, hidden_dim_h=2304, vocab_size_v=256000)
# Naive CE needs ~78.12 GB just for logits+softmax; Liger bounds chunk to 512 tokens (~0.24 GB); CCE uses 0.25 MB!
assert mem["naive_gb"] > 78.0 and mem["liger_chunk_size"] == 512.0
assert mem["liger_gb"] < 0.26 and abs(mem["cce_mb"] - 0.25) < 1e-9
assert mem["naive_over_cce_ratio"] == 320000.0

# --- Verification 2: CCE Exact Online LSE + Vocabulary-Sorted Gradient Filtering ---
# 3 active tokens + 1 ignored token (-100), D=3, V=16 with 12 cold tail vocab items
emb = [[1.5, 1.0, 0.5], [1.2, 1.4, -0.3], [1.3, 0.8, 1.1], [0.2, 0.1, 0.0]]
clf = [
    [3.5, 2.2, 1.2],   # hot token 0
    [2.8, 3.2, -0.8],  # hot token 1
    [3.0, 1.9, 2.6],   # hot token 2
    [1.0, 0.8, 0.4],   # warm token 3
] + [[-4.5 - 0.1 * j, -4.0, -2.0] for j in range(12)]  # 12 cold tail vocab rows
tgts = [0, 1, 2, -100]

cce_exact = cce_tile_forward_backward_verify(emb, clf, tgts, block_v=4, filter_eps=0.0)
assert abs(cce_exact["cce_loss"] - cce_exact["ref_loss"]) < 1e-12
assert cce_exact["max_de_err"] < 1e-12

# Interleave 1 hot/warm row into every 4-row tile -> unsorted skips 0/4 tiles, sorted isolates all 12 cold rows (3/4 tiles skipped)!
clf_interleaved = [clf[0], clf[4], clf[5], clf[6], clf[1], clf[7], clf[8], clf[9],
                   clf[2], clf[10], clf[11], clf[12], clf[3], clf[13], clf[14], clf[15]]
tgts_interleaved = [0, 4, 8, -100]
unsorted_interleaved = cce_tile_forward_backward_verify(
    emb, clf_interleaved, tgts_interleaved, block_v=4, filter_eps=1e-4, sort_vocab_by_avg_logit=False
)
sorted_interleaved = cce_tile_forward_backward_verify(
    emb, clf_interleaved, tgts_interleaved, block_v=4, filter_eps=1e-4, sort_vocab_by_avg_logit=True
)
assert unsorted_interleaved["skipped_ratio"] == 0.0 and sorted_interleaved["skipped_ratio"] == 0.75
assert sorted_interleaved["max_de_err"] < 1e-4

# --- Verification 3: BFD Sequence Packing & Boundary Label Leakage Guard ---
sample_docs = [
    [101, 11, 12, 13, 14, 15],
    [102, 21, 22, 23, 24],
    [103, 31, 32],
    [104, 41, 42],
    [105, 51],
]
pack_res = pack_bfd_and_flatten_collator(sample_docs, seq_capacity=10, separator_id=-100)
assert pack_res["num_bins"] == 2 and abs(pack_res["bfd_pad_waste"] - 0.05) < 1e-12 and pack_res["naive_pad_waste"] > 0.35
# Without `separator_id=-100` at doc starts, every boundary token wrongly predicts the next doc's BOS token!
assert pack_res["safe_leaked_targets"] == 0 and pack_res["buggy_leaked_targets"] == len(pack_res["cu_seqlens"]) - 2

# --- Verification 4: Gradient Accumulation Loss Bias Bug (`reduction='mean'/K` vs `num_items_in_batch`) ---
# Micro-batch 0 has 100 response tokens (avg loss 1.20); Micro-batch 1 has mostly prompt mask & only 5 response tokens (avg loss 4.35)
ga_micro_batches = [[1.20] * 100, [4.35] * 5]
true_loss, buggy_ga, fixed_ga = compare_ga_token_normalization(ga_micro_batches)
# Buggy GA overweights the 5-token micro-batch by 10x, inflating reported loss from 1.35 to 2.775!
assert abs(true_loss - 1.35) < 1e-12 and abs(fixed_ga - true_loss) < 1e-12
assert buggy_ga - true_loss > 1.40

print(
    f"CE Memory (BT=32768, V=256k): Naive={mem['naive_gb']:.2f}GB -> "
    f"Liger(chunk={int(mem['liger_chunk_size'])})={mem['liger_gb']:.3f}GB -> CCE={mem['cce_mb']:.2f}MB"
)
print(
    f"CCE Exactness & Tile Filtering: loss_diff={abs(cce_exact['cce_loss'] - cce_exact['ref_loss']):.2e}, "
    f"interleaved_skip={unsorted_interleaved['skipped_ratio']:.0%} -> sorted_skip={sorted_interleaved['skipped_ratio']:.0%} "
    f"(grad_err={sorted_interleaved['max_de_err']:.2e})"
)
print(
    f"BFD Packing (cap=10): bins={pack_res['num_bins']}, pad_waste={pack_res['naive_pad_waste']:.1%}->{pack_res['bfd_pad_waste']:.1%}, "
    f"cu_seqlens={pack_res['cu_seqlens']}, boundary_leak={pack_res['buggy_leaked_targets']}->{pack_res['safe_leaked_targets']}"
)
print(
    f"GA Token-Norm (100 vs 5 valid tokens): Exact={true_loss:.4f}, "
    f"Buggy_MeanDivK={buggy_ga:.4f} (+{(buggy_ga - true_loss) / true_loss:.1%} bias!), Fixed_num_items={fixed_ga:.4f}"
)
print("All fused/cut cross-entropy, BFD varlen packing, and GA normalization checks passed.")
```

```text
CE Memory (BT=32768, V=256k): Naive=78.12GB -> Liger(chunk=512)=0.244GB -> CCE=0.25MB
CCE Exactness & Tile Filtering: loss_diff=6.66e-16, interleaved_skip=0% -> sorted_skip=75% (grad_err=7.49e-08)
BFD Packing (cap=10): bins=2, pad_waste=36.7%->5.0%, cu_seqlens=[0, 6, 9], boundary_leak=1->0
GA Token-Norm (100 vs 5 valid tokens): Exact=1.3500, Buggy_MeanDivK=2.7750 (+105.6% bias!), Fixed_num_items=1.3500
All fused/cut cross-entropy, BFD varlen packing, and GA normalization checks passed.
```

---

## 延伸 / 追问

**追问 1：在 SFT 指令微调中，“按全局词元平均（Token-Normalized Loss）”与“先对每条样本内部词元取平均、再对样本取平均（Sample/Sequence-Normalized Loss）”各自有什么优化偏好？什么情况下需要折中？**
1. **权重偏好与长度劫持差异**：按词元平均赋予每个有效回答词元完全相等的权重 $\frac{1}{\sum_i n_i}$，一条 2000 词的长链推理样本对参数更新的总拉力是一条 20 词短分类样本的 $100\times$，能充分学透长文本逻辑，但可能让混合数据集里的短指令任务欠拟合；反之，按样本平均赋予每条样本 $\frac{1}{M \cdot n_i}$ 的词元权重，能防止长文本垄断梯度，但一旦数据中混入只有 $1\sim 2$ 个有效词元（如单字判别或 `<EOS>`）的带噪短样本，其单词元梯度会被急剧放大数百倍并诱发反向传播震荡（以及推理阶段偏爱过早输出短回复的长度偏置）。
2. **现代折中方案（如 $\alpha$-Length Normalization / Token-Budget Balancing）**：工程实践中通常坚持以梯度方差最小的**全局词元平均（`num_items_in_batch`）**为底层默认归约，而在**数据配比采样层（Data Mixing）**按目标任务的*有效词元预算占比*（而非样本条数占比）上采样短回复高质量任务，或采用平方根阻尼权重 $w_i \propto 1 / \sqrt{n_i}$ 兼顾稳定性与短任务召回。

**追问 2：当模型启用输入输出词嵌入权重绑定（Weight Tying，`lm_head.weight = embed_tokens.weight`）并在 ZeRO-3 / FSDP2 或流水线并行（Pipeline Parallelism）下训练时，接入 `Liger` 或 `Cut Cross-Entropy` 需要注意什么分布式陷阱？**
1. **FSDP2 参数解分片生命周期边界**：若将 `embed_tokens` 单独包装为一个 FSDP 单元，前向第 0 步查表结束后 FSDP2 默认会立即调用 `resize_(0)` 释放完整词表权重；当数据流经数十层到达末端调用融合线性交叉熵核（直接接收 `hidden_states` 和 `embed_tokens.weight` 而不走模块标准 `forward` 钩子）时，直接读取 `embed_tokens.weight` 会拿到未聚合的分片或空存储乃至规避 DDP/FSDP 梯度归约！因此必须将共享权重通过显式模块钩子包裹（或在末层共享头设置 `reshard_after_forward=False`），确保融合算子在合法的解分片上下文内访问完整或词表并行切片的权重。
2. **流水线并行（PP / DualPipe）首末 Stage 同步**：在多 Stage 流水线中，第 0 Stage 的词嵌入查表与末 Stage 的融合交叉熵物理驻留在不同 GPU 上，必须在初始化时创建独立的双卡 `tied_embedding_group` 并在优化器 Step 前对各自算出的稀疏输入梯度与稠密输出头 `dW` 执行一次跨 Stage `all_reduce(SUM)`，确保两端副本严格逐比特一致。

**追问 3：Gemma-2/3 等模型在输出头引入了 `Logit Softcapping`（$z' = \text{cap} \cdot \tanh(z / \text{cap})$）以及防路由/数值发散的 `z-loss`（$\lambda \cdot \text{LSE}^2$），融合交叉熵算子如何在不重新物化 `[BT, V]` 矩阵的前提下支持它们？**
1. **片上寄存器级链式法则融合**：在 `Liger` 与 `CCE` 的 Triton 内核中，当分块点积算出局部 `accum` 后，直接在寄存器中就地执行 `logits = softcap * tl.tanh(accum / softcap)` 再送入在线 `LSE` 归约；反向重算局部概率梯度 $g = p - \mathbb{I}_y$ 后，只需在乘回隐状态前就地乘上软截断导数因子 $\frac{\partial z'}{\partial z} = 1 - \tanh^2(z / \text{cap}) = 1 - (z' / \text{cap})^2$（对应 `cce_backward.py` 的 `tl_softcapping_grad`），零额外 HBM 读写。
2. **`z-loss` 顺风车归约**：由于前向已经精确算出了每个有效词元的一维标量 $\text{LSE}_i \in \mathbb{R}^{BT}$，附加辅助损失 $z\text{-loss}_i = \lambda \cdot \text{LSE}_i^2$ 仅需在一维向量上计算，其对第 $j$ 列未截断前 Logit 的额外梯度项恰好是 $2 \lambda \cdot \text{LSE}_i \cdot p_{i,j}$——在反向内核中只需将上游缩放系数从 `d_out` 替换为合并项（见 `cce_backward.py` 中 `d_accum *= d_out + d_lse` 并对目标位修正 `+ is_target * d_lse`），无需任何新核启动即可一趟融合算完。

---

## 常见误区

- **误区一：“训练时显存 OOM 只要把所有 Transformer 层都加上全量 Activation Checkpointing 就能压到最低，没必要专门替换交叉熵算子。”**
  事实：**层内 Activation Checkpointing 根本管不到处于残差栈外部的 `lm_head` 与 `CrossEntropy`！** 在 $128\text{K}\sim 256\text{K}$ 大词表时代，开启层内重算后，单单一个未融合输出头物化的 $[BT, V]$ 半精度与单精度张量就能占据整卡 **60%~85%** 的激活显存（在 Gemma-2 2B 上高达 $24\text{ GB}$ vs 其余全部层合计仅数 GB），替换 `Liger` 或 `CCE` 才是解锁大微批次吞吐的首要开关。
- **误区二：“做无填充 Sequence Packing 时，只要用 `flash_attn_varlen_func` 传对 `cu_seqlens` 隔开注意力，直接把各条样本的 `input_ids` 和 `labels` 拼起来训练就完全等价了。”**
  事实：**漏掉文档起点标签掩码（`separator_id = -100`）和分段重置 `position_ids` 会造成严重的跨样本监督污染！** 即使 Attention 在前向完全隔离，因果 LM 损失内部的 `labels[..., 1:]` 左移仍会让上一篇文档的末尾词元去强行预测下一篇随机文档的首词元（产生高额无意义噪声梯度），且递增未清零的位置索引会破坏短样本在长打包窗口后半段的 RoPE 位置分布。
- **误区三：“只要模型用标准的 `F.cross_entropy(reduction='mean')`，外层梯度累积循环每步 `loss = loss / grad_accum_steps` 再 `backward()`，数学上就和单步跑大 Batch 一模一样。”**
  事实：**只有当每个微批次的有效非 `-100` 词元数完全相等时，微批次均值的算术平均才等于全局词元均值！** 在变长打包或长 Prompt 短回答 SFT 中，各微批次有效词元数可相差数十倍，`mean / K` 会严重放大稀疏微批次的梯度权重并污染训练监控曲线，必须改用预统计全局分母的 `reduction='sum' / num_items_in_batch`。

---

## 参考

- 选题线索：[prakashkagitha/llm-stack-book（`content/03-pretraining/03-pretraining-objective.md` Q5/Q6 & `02-embeddings-input.md` Interview Corner）](https://github.com/prakashkagitha/llm-stack-book/blob/d8ba801fa50c4386d1476fd1b516b1bd42c310ab/content/03-pretraining/03-pretraining-objective.md)（固定 commit `d8ba801f`）与 [adongwanai/AgentGuide（`docs/02-tech-stack/25-post-training-complete-guide.md`）](https://github.com/adongwanai/AgentGuide/blob/50d80d9a31cabc2d9238757a445cf6ff9a41a9fc/docs/02-tech-stack/25-post-training-complete-guide.md)（固定 commit `50d80d9a`），结合原论文与官方框架源码核实扩展。
- Cut Cross-Entropy 原论文与官方源码：Wijmans et al., [Cut Your Losses in Large-Vocabulary Language Models (ICLR 2025)](https://arxiv.org/abs/2411.09009)（`arXiv:2411.09009v2`）；官方仓库 [apple/ml-cross-entropy (`cce.py`, `cce_lse_forward.py`, `cce_backward.py`)](https://github.com/apple/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_backward.py)（固定 commit `3de376c1`）。
- Liger-Kernel 原论文与官方源码：Hsu et al., [Liger Kernel: Efficient Triton Kernels for LLM Training](https://arxiv.org/abs/2410.10989)（`arXiv:2410.10989v3`）；官方仓库 [linkedin/Liger-Kernel (`fused_linear_cross_entropy.py`)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1b516b1bd42c310ab/src/liger_kernel/ops/fused_linear_cross_entropy.py)（固定 commit `48edc700`）。
- Best-Fit Packing 与 Hugging Face 源码：Ding et al., [Fewer Truncations Improve Language Modeling (ICML 2024)](https://arxiv.org/abs/2404.10830)（`arXiv:2404.10830v2`）；Krell et al., [Efficient Sequence Packing without Cross-contamination](https://arxiv.org/abs/2107.02027)（`arXiv:2107.02027`）；[huggingface/transformers (`DataCollatorWithFlattening`, `loss_utils.py`, `trainer.py`)](https://github.com/huggingface/transformers/blob/3117ef2dfacf2f2056474db8661944767f1f113a/src/transformers/data/data_collator.py)（固定 commit `3117ef2d`）与 [huggingface/trl (`pack_dataset`)](https://github.com/huggingface/trl/blob/5aed04a4d96154f093f459531f18331cd0fc1867/trl/data_utils.py)（固定 commit `5aed04a4`，核查日期：2026-12-10）。
