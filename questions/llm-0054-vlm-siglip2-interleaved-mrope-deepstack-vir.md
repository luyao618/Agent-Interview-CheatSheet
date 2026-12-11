---
id: llm-0054
title: 原生多模态视觉语言架构（SigLIP 2、原生动态分辨率、交错式 M-RoPE、DeepStack 与内容自适应路由 ViR）是如何协同突破固定网格形变、频谱失衡与视觉词元爆炸瓶颈的？
category: llm
tags: [vlm, siglip2, interleaved-mrope, deepstack, dynamic-resolution]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开多模态大模型面试题库（WeThinkIn/AIGC-Interview-Book 第 5.4 章与 wanshuiyin/ARIS-in-AI-Offer VLM 专题）扩展改编；SigLIP 1/2（arXiv:2303.15343, 2502.14786）、Qwen2/2.5/3-VL（arXiv:2409.12191, 2502.13923, 2511.21631）、InternVL3.5（arXiv:2508.18265）及 Transformers 源码核实（见参考）
status: published
updated: 2026-12-12
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-12-12
    updated: 2026-12-12
---

## 问题

现代多模态大语言模型（VLM / MLLM，如 Qwen2.5-VL、Qwen3-VL、InternVL3.5、PaliGemma 2）已从早期“固定正方形裁剪 + 瓶颈重采样器（Q-Former）+ 一维展平位置编码”的外挂缝合范式，全面演进为原生可变长宽比与跨层融合架构。围绕从 **视觉塔对比预训练与动态分辨率 $\to$ 三维时空旋转位置编码演进 $\to$ 零额外词元跨层注入与内容自适应压缩** 的核心架构链路，请回答以下三个递进问题：

1. **为什么新一代开源 VLM 视觉塔普遍从 CLIP 转向 SigLIP / SigLIP 2，并从拼接式分块（AnyRes Tiling）演进到原生动态分辨率（Native Dynamic Resolution）？** 请从梯度耦合与跨卡通信角度对比 CLIP 对称 InfoNCE 与 SigLIP 成对 Sigmoid 损失，推导为何 SigLIP 必须引入约 $-10$ 的可学习负偏置 $b$ 以避免训练初期被 $\mathcal{O}(N^2)$ 负样本淹没，并说明 SigLIP 2 如何补齐细粒度定位与原生比例（`NaFlex`）短板；对比 LLaVA-NeXT `AnyRes` 固定网格切图与 Qwen2.5-VL 原生动态分辨率（`smart_resize` + 2D-RoPE + `112×112` 窗口/全局混合注意力）的复杂度与失真边界。
2. **多模态旋转位置编码是如何从 `M-RoPE`（Qwen2-VL）演进到 `Interleaved-MRoPE` + 显式文本时间戳（Qwen3-VL）的？** 请澄清 `mrope_section` 的真实维度单位（半 `head_dim` 频率对数而非实数维度数）及 `rotate_half` 下的镜像切分方式；剖析为何分块式 `[16, 24, 24]` 会引发长视频频谱失衡，而交错式 `[24, 20, 20]` 能在严格保持纯文本 1D RoPE 等价性的同时打通全频段时序建模；并推导跨模态衔接偏移量 `mrope_position_deltas` 的增量解码校正公式，以及为何 Qwen3-VL 用 `<3.0 seconds>` 文本时间戳取代 Qwen2.5-VL 的绝对时间步长缩放。
3. **如何在不引爆 LLM 上下文词元预算的前提下兼顾细粒度视觉感知与系统吞吐？** 请对比固定 $2\times 2$ 空间合并（Pixel Unshuffle / PatchMerger）、**Qwen3-VL `DeepStack` 跨层残差特征注入**（为何能在零新增视觉词元下恢复浅层边缘/OCR 细节）与 **InternVL3.5-Flash 视觉分辨率路由器（`ViR` + `ViCO` 一致性训练 + `DvD` 视语解耦部署）** 的数学机制与工程权衡。

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-12-12

**现代原生 VLM 架构演进的核心逻辑，是在“不扭曲原始视觉几何、不破坏语言预训练位置先验、不引爆解码器序列长度”三重约束下最大化多粒度信息通量：（1）在视觉编码层，SigLIP 用逐元素独立 Sigmoid 二分类损失取代 CLIP 全局行列 Softmax，不仅消除了跨卡 `All-Gather` 全局归一化分母耦合，还借初始化 $b \approx -10$ 压制初期 $N(N-1)$ 个负样本对梯度的垄断，SigLIP 2 更融合解码器字幕定位（LocCa）、自蒸馏掩码预测（SILC）与 `NaFlex` 原生比例重采样补齐密集感知短板；与此同时，Qwen2.5-VL 用按 $28\text{ px}$ 整除的原生动态网格配合“28 层 $112\times 112$ 局部窗口注意力 + 4 层全局注意力”将大图 ViT 复杂度从 $\mathcal{O}(N_v^2)$ 压回近似线性，规避了固定缩放形变与 AnyRes 跨块割裂；（2）在位置与时序层，M-RoPE 将 `head_dim=128` 的 $64$ 组旋转频率对映射至 $(t, h, w)$ 三轴（纯文本令 $m_t=m_h=m_w$ 精确退化为 1D RoPE），并由 `rope_deltas = max_pos + 1 - seq_len` 校正二维网格导致的解码期位置差；Qwen3-VL 进一步将分块式 `[16, 24, 24]`（时间轴困守最高频前 16 对）升级为 $t,h,w$ 周期轮转的 `Interleaved-MRoPE` `[24, 20, 20]` 覆盖全频谱，并用 `<3.0 seconds>` 显式文本时间戳消除 Qwen2.5-VL 绝对时间步长在长视频下的位置 ID 稀疏膨胀；（3）在融合与压缩层，Qwen3-VL `DeepStack` 抽取 ViT 第 `(8, 16, 24)` 层特征经独立 Merger 后按 `visual_pos_masks` 原地残差叠加进 LLM 前 3 层隐状态，实现“零额外词元”的多层级细节注入；InternVL3.5-Flash 则通过两阶段 `ViCO`（KL 一致性蒸馏 + 损失比百分位动态阈值路由）训练 `ViR` 按块内容动态切换 $\frac{1}{4}$（256 词元）与 $\frac{1}{16}$（64 词元）压缩率，配合 `DvD` 视语分离流水线兼顾 OCR 精度与推理吞吐。**

在展开推导之前，建议结合题库内已有相关题目串联完整上下文：关于客户端图像缩放、局部裁剪与供应商侧视觉 Token 计费规则边界，请参阅 [llm-0017](llm-0017-vision-input-resolution-budget.md)；关于多模态 RAG 图表空间结构保留以及 ColPali / ColQwen 视觉文档晚期交互检索与词元池化，请参阅 [rag-0039](rag-0039-multimodal-rag-spatial-structure.md) 与 [rag-0051](rag-0051-colpali-visual-document-retrieval-muvera-pooling.md)；关于因果自注意力掩码、超长上下文序列并行与推理引擎算子调度，请参阅 [llm-0010](llm-0010-causal-attention-architecture.md)、[llm-0033](llm-0033-ring-attention-ulysses-sequence-parallelism.md) 与 [engineering-0049](engineering-0049-flashinfer-cudagraph-sorting-free-sampling.md)。

---

### 1. 视觉塔与分辨率演进：从 CLIP / AnyRes 到 SigLIP 2 与原生动态分辨率

#### 1.1 CLIP 对称 InfoNCE vs SigLIP / SigLIP 2：为什么 $b = -10$ 偏置是点睛之笔？

给定全局批次大小 $N$、L2 归一化后的图像嵌入 $\mathbf{u}_i \in \mathbb{R}^D$ 与文本嵌入 $\mathbf{v}_j \in \mathbb{R}^D$：
- **CLIP 对称 InfoNCE 的批次耦合瓶颈**：定义缩放余弦相似度 $S_{ij} = \frac{1}{\tau}\mathbf{u}_i^\top \mathbf{v}_j$，CLIP 对相似度矩阵分别沿行（图搜文）与沿列（文搜图）做全局 Softmax：
  $$\mathcal{L}_{\text{CLIP}} = -\frac{1}{2N}\sum_{i=1}^N \left( \log \frac{\exp(S_{ii})}{\sum_{j=1}^N \exp(S_{ij})} + \log \frac{\exp(S_{ii})}{\sum_{k=1}^N \exp(S_{ki})} \right), \qquad \frac{\partial \mathcal{L}_{i\to t}}{\partial S_{ij}} = \frac{1}{N}(p_{ij} - \delta_{ij})$$
  由于概率 $p_{ij} = \frac{\exp(S_{ij})}{\sum_{k=1}^N \exp(S_{ik})}$ 的分母横跨整行全部 $N$ 个样本，任何新增或剔除一个负样本都会改变整行所有位置的梯度（**Batch-Coupled**）；在多机 DDP 训练大批量（如 $N=32\text{K}$）时，每张卡必须先 `All-Gather` 全集群特征并同步全局 `LogSumExp`，通信与显存开销随 $N$ 剧增。
- **SigLIP 成对 Sigmoid 解耦与可学习负偏置 $b \approx -10$**（Zhai et al., ICCV 2023，`arXiv:2303.15343`；对照 `transformers/models/siglip/modeling_siglip.py` 第 803–815 行）：将图文匹配视作 $N^2$ 个彼此独立的二分类逻辑回归问题，令标签 $y_{ij} = +1$（当 $i=j$）或 $-1$（当 $i \neq j$），Logit 为 $S_{ij} = e^{t'}\mathbf{u}_i^\top \mathbf{v}_j + b$：
  $$\mathcal{L}_{\text{SigLIP}} = \frac{1}{N}\sum_{i=1}^N \sum_{j=1}^N \log\big(1 + \exp(-y_{ij} S_{ij})\big), \qquad \frac{\partial \mathcal{L}_{\text{SigLIP}}}{\partial S_{ij}} = -\frac{y_{ij}}{N}\,\sigma(-y_{ij} S_{ij})$$
  此时单对样本 $(i, j)$ 的梯度**仅依赖 $S_{ij}$ 自身，与批内其余样本完全解耦（Batch-Independent）**，不仅允许环状分块（Chunked All-Pair）低内存计算，也在中等批量（如 $32\text{K}$）即达收敛甜点。
  **核心面试追问——为何必须加可学习偏置并初始化为 $b = -10$？** 训练第 0 步时随机初始化特征近似正交（$\mathbf{u}_i^\top \mathbf{v}_j \approx 0$）。若不设偏置（$b=0$），所有正负对初始概率均为 $\sigma(0)=0.5$，由于负样本对数 $N(N-1)$ 远大于正样本数 $N$（例如 $N=32768$ 时负正比高达 $32767:1$），总损失与初始梯度几乎 $100\%$ 被海量负样本刷屏，模型第一步只会盲目推开所有向量导致坍缩；当初始化 $b = -10$ 时，负样本初始损失 $-\log\sigma(10) \approx 4.54\times 10^{-5}$ 趋近于零，而正样本损失 $-\log\sigma(-10) \approx 10.00005$ 主导全部梯度，精准牵引正样本快速对齐！（注：面试中还需辨析一个高频误区——SigLIP 的批次无关性仅作用于视觉塔自身的对比预训练阶段；接入下游 VLM 做自回归训练时通常使用交叉熵损失而非对比损失，现代 VLM 如 Qwen3-VL / PaliGemma 2 青睐 **SigLIP 2**（`arXiv:2502.14786`），真正原因在于其统一融合了 **LocCa 解码器字幕与区域定位损失 + SILC/TIPS 局部到全局自蒸馏与掩码预测 + 多语言清洗与 `NaFlex` 原生比例抗锯齿双线性位置编码插值**，大幅提升了 OCR、视觉定位与密集特征质量。）

#### 1.2 高分辨率接入路线对比：固定缩放 vs AnyRes 切块 vs 原生动态分辨率

| 方案维度 | 固定正方形缩放 + 重采样（Qwen-VL / BLIP-2） | 动态网格切块拼接（LLaVA-NeXT `AnyRes` / InternVL-1.5） | 原生动态分辨率 + 窗口注意力（Qwen2.5-VL / Qwen3-VL） |
| :--- | :--- | :--- | :--- |
| **图像预处理机制** | 强制缩放到 $224^2$ 或 $448^2$，经 Q-Former 压成固定 32/256 词元 | 匹配预设网格（如 $1\times 4, 2\times 3$）切成多张 $336^2/448^2$ 子图 + 1 张全局缩略图独立过 ViT | `smart_resize` 在 `[min_pixels, max_pixels]` 预算内保比例取整至 $2P$ 倍数（如 $28\text{ px}$ 或 $32\text{ px}$），整图一体切 Patch |
| **ViT 位置编码** | 固定长度可学习 1D/2D 绝对位置表 | 子图内沿用固定绝对位置编码（子图间靠 `image_newline` 或拼图区分） | Qwen2.5-VL：纯 2D-RoPE；Qwen3-VL：双线性插值绝对位置嵌入（`align_corners=True`）+ 2D Axial RoPE |
| **ViT 算力复杂度** | 恒定 $\mathcal{O}(M_{\text{fixed}}^2)$，极快但小字全糊 | 线性于子图数 $\mathcal{O}(K \cdot M_{\text{tile}}^2)$，但**跨子图边界的表格线/长公式在 ViT 内被硬切断** | Qwen2.5-VL 在 32 层 ViT 中用 **28 层 $112\times 112$ 窗口注意力（`cu_window_seqlens`）+ 4 层全局注意力**，兼顾全图连通与近似 $\mathcal{O}(N_v)$ 线性复杂度 |

对照 `transformers/models/qwen2_vl/image_processing_qwen2_vl.py` 与 `modular_qwen2_5_vl.py` 源码：
1. **为什么 `smart_resize` 的对齐因子是 $2P$ 而非 $P$？** 因为 ViT 切出尺寸为 $P\times P$（Qwen2.5-VL 为 $14$，Qwen3-VL 为 $16$）的网格 $(H_g, W_g)$ 后，紧接着 `PatchMerger` 要对相邻 $2\times 2$ 个 Patch 做空间合并（`spatial_merge_size = 2`），故像素宽高必须同时被 $P \times 2$（即 $28$ 或 $32$）整除；若圆整后总像素超出 `max_pixels`，则按 $\beta = \sqrt{\frac{H\cdot W}{\text{max\_pixels}}}$ 等比向下取整 `floor(dim / beta / factor) * factor`，严格守住显存上界。
2. **零填充变长窗口重排技巧**：Qwen2.5-VL 并不像 Swin Transformer 那样对不满窗口的边缘做 Padding，而是以 $2\times 2$ Merger 单元为粒度构造重排索引 `window_index` 与前缀和 `cu_window_seqlens`（最大窗口 $112\text{ px}$ 对应 $8\times 8 = 64$ 个 Patch），直接喂入 FlashAttention Varlen 核；仅在第 `[7, 15, 23, 31]` 共 4 层切换回全图 `cu_seqlens` 交换跨区域全局信息，出 ViT 前通过 `torch.argsort(window_index)` 一步还原空间顺序。

---

### 2. 多模态位置编码演进：从分块 `M-RoPE` 到交错式 `Interleaved-MRoPE` 与文本时间戳

#### 2.1 `mrope_section` 的真实单位、`rotate_half` 6 段镜像与 `Interleaved-MRoPE` 频谱均衡

一维 RoPE 将注意力头维度 $d = \text{head\_dim}$（如 $128$）配对为 $d/2 = 64$ 组二维旋转频率 $\theta_k = \text{base}^{-2k/d}$（$k \in \{0, \dots, 63\}$）。Qwen2-VL 提出的 **M-RoPE** 将每个词元的位置扩展为三维坐标 $(m_t, m_h, m_w)$，但面试中有两处源码级细节极易答错：
1. **`mrope_section` 的单位是“半头维频率对数（Pairs）”而非实数维度数，且全头 128 维均参与旋转**：
   在 Qwen2-VL 中 `mrope_section = [16, 24, 24]`，三数之和为 $16 + 24 + 24 = 64 = d/2$。对照 `modeling_qwen2_vl.py` 第 142–143 行的 `recomposition_frequencies`：框架先将长为 $64$ 的半维频率向量切成 $16 (T) + 24 (H) + 24 (W)$ 三段，随后执行 `torch.cat((freq, freq), dim=-1)` 复制拼接为 $128$ 维以匹配 LLaMA 风格的半维对折旋转 `rotate_half(x) = [-x2, x1]`——因此在完整 128 维实数向量上，内存布局实际呈 `[16T, 24H, 24W, 16T, 24H, 24W]` 共 **6 段镜像交替**，没有任何维度被闲置不转。
2. **从分块式 `[16, 24, 24]` 到 Qwen3-VL 交错式 `Interleaved-MRoPE` `[24, 20, 20]`**（Bai et al., `arXiv:2511.21631`）：
   由于 $\theta_k$ 随下标 $k$ 增大按指数衰减（$k=0$ 波长最短/频率最高，$k=63$ 波长最长/频率最低），Qwen2-VL 的连续分块切法把**最高频的前 16 组（$k \in [0, 15]$）全部塞给了时间轴 $T$，而把中低频段（$k \in [16, 63]$）全部分给了空间轴 $H, W$**！这导致两个严重后果：一是时间轴完全丧失了长波长低频分量，视频一旦拉长到数十分钟，高频相位迅速混叠（Aliasing），长程时序推理急剧退化；二是空间轴缺失了最高频分辨率，不利于细粒度像素定位。
   对照 `modular_qwen3_vl.py` 第 293–307 行源码，**Qwen3-VL 将 `mrope_section` 改为 `[24, 20, 20]` 并引入步长为 3 的频段交错重排**：
   ```text
   半维 64 组频率下标 k = 0 .. 63 的轴归属对比：
   Qwen2-VL 分块式 [16,24,24] : [ T, T, ..., T (0..15) | H, H, ..., H (16..39) | W, W, ..., W (40..63) ] -> T 无低频!
   Qwen3-VL 交错式 [24,20,20] : [ T, H, W, T, H, W, ..., T, H, W (0..59) | T, T, T, T (60..63) ]        -> 三轴全频谱覆盖!
   ```
   源码实现极其精炼：先以时间分量 `freqs_thw = freq[0]` 铺底全部 64 个槽位，再令 $H$ 轴以步长 3 覆写 `slice(1, 60, 3)`（共 20 个槽位）、$W$ 轴覆写 `slice(2, 60, 3)`（共 20 个槽位），剩余 20 个步长 3 槽位外加末尾最低频 `60..63` 共 24 个槽位归属 $T$ 轴。如此一来，$T, H, W$ 三轴均匀横跨从最高频到最低频的完整频谱；同时当输入为纯文本（$m_t = m_h = m_w = m$）时，`freq[0] == freq[1] == freq[2]`，无论怎样交错抽取都严格恒等于一维标准 RoPE！

#### 2.2 跨模态偏移 `mrope_position_deltas` 推导与三代视频时间对齐演进

当图文混排进入 LLM 时，`get_rope_index`（对照 `modular_qwen2_5_vl.py` 第 399–430 行）遵循“模态内按几何展开、跨模态按最大坐标 $+1$ 顺延”的编号法则：
- 设前缀文本长为 $L_{\text{pre}}$，位置三元组同步递增 $(0,0,0) \dots (L_{\text{pre}}-1, L_{\text{pre}}-1, L_{\text{pre}}-1)$，下一模态起点 `st = L_pre`；
- 接一张合并后网格为 $H_m \times W_m$ 的静态图（序列占 $N_{\text{img}} = H_m W_m$ 个词元）：所有视觉词元时间维固定为 `st`，行维取 `st + r`（$r \in [0, H_m-1]$），列维取 `st + c`（$c \in [0, W_m-1]$）。该图最大位置 ID 为 $\text{st} + \max(H_m, W_m) - 1$，因此紧随其后的后缀文本起点为 $\text{st}_{\text{next}} = L_{\text{pre}} + \max(H_m, W_m)$。
- **为什么自回归 Decode 阶段必须保存 `mrope_position_deltas`？** 注意整段 Prompt 在 KV Cache 中占据的物理序列长度是 $L_{\text{seq}} = L_{\text{pre}} + H_m W_m + L_{\text{suf}}$，但最后一个词元的逻辑位置 ID 却是 $P_{\max} = L_{\text{pre}} + \max(H_m, W_m) + L_{\text{suf}} - 1$！因为二维网格满足 $\max(H_m, W_m) \ll H_m W_m$，逻辑位置比物理序列长度少走了整整：
  $$\Delta_{\text{mrope}} = (P_{\max} + 1) - L_{\text{seq}} = \max(H_m, W_m) - H_m W_m \le 0$$
  既降低了长多模态上下文的位置外推压力（Qwen3-VL 从 256K 扩至 1M 仅需较小 YaRN 因子），也意味着增量解码第 $s$ 步（当前缓存长度 `cache_len`）生成新文本词元时，绝不能直接拿 `cache_len` 当位置 ID，而必须加上预存的负偏移 `pos_id = cache_len + rope_deltas`，否则会在 Prompt 结尾与首个生成词之间制造剧烈的位置断层！
- **视频时间轴的三代演进**：① **Qwen2-VL** 仅按采样帧组序号 $+1$ 递增，丢失了抽帧帧率（FPS）信息，模型无法回答“事件发生在第几秒”；② **Qwen2.5-VL** 将时间步长绑定真实物理时间 $\Delta t_{\text{id}} = \text{tokens\_per\_second} \times \frac{\text{temporal\_patch\_size}}{\text{fps}}$，虽感知了绝对速率，但在数十分钟长视频下时间位置 ID 动辄暴涨至数万且极度稀疏，严重损害长程注意力并要求昂贵的多帧率均匀采样训练；③ **Qwen3-VL**（`modular_qwen3_vl.py` 第 625–653 行）将多帧视频拆分为单帧组（`video_grid_thw[:, 0] = 1`），并在每个时序块前直接插入格式化文本词元（如 `<3.0 seconds>` 或 `00:01:25`），让绝对时刻交由语言嵌入层精确理解，而 M-RoPE 位置 ID 恢复紧凑连续增长。

---

### 3. 零额外词元跨层融合与内容自适应压缩：`DeepStack`、`ViR` 与 `DvD`

#### 3.1 为什么只送 ViT 末层特征会丢细节？Qwen3-VL `DeepStack` 的零词元膨胀融合

传统“ViT 末层输出 $\to$ 单一 MLP Projector $\to$ 替换 LLM 输入 `<image>` 占位符”架构面临一个结构性两难：ViT 越往深层走，表征越偏向高层全局语义类别，而浅层和中层丰富的边缘轮廓、微小字号笔画、坐标框边界等低频局部几何信息在逐层池化与自注意力中被逐渐抹平；若把多层 ViT 特征直接沿序列维拼接喂入 LLM，视觉词元数瞬间翻 $3\sim 4$ 倍，令 LLM Prefill 算力 $\mathcal{O}(L^2)$ 爆炸。

受 Meng et al.（NeurIPS 2024，`arXiv:2406.04334`）启发并加以改造，**Qwen3-VL `DeepStack`**（对照 `modular_qwen3_vl.py` 第 425–488 行与第 512–603 行）给出了“跨层特征提取 + 独立空间合并投影 + LLM 早层原地残差相加”的零词元增长方案：
```text
ViT (27 层, SigLIP-2 初始化):
  ├─ Block 8  输出 ──► DeepStack Merger 0 (PostShuffle LN + 2x2 Merge MLP) ──► V^(0) [N_vis, d_llm]
  ├─ Block 16 输出 ──► DeepStack Merger 1 (PostShuffle LN + 2x2 Merge MLP) ──► V^(1) [N_vis, d_llm]
  ├─ Block 24 输出 ──► DeepStack Merger 2 (PostShuffle LN + 2x2 Merge MLP) ──► V^(2) [N_vis, d_llm]
  └─ Block 26 末层 ──► 主 PatchMerger     (PreShuffle  LN + 2x2 Merge MLP) ──► V_main 替换 inputs_embeds 视觉槽位

LLM 前三层原地残差注入（序列总长度 L 保持 100% 不变，新增词元数 = 0!）：
  DecoderLayer 0 输出 H^(0) ──► H^(0)[visual_pos_masks] += V^(0)
  DecoderLayer 1 输出 H^(1) ──► H^(1)[visual_pos_masks] += V^(1)
  DecoderLayer 2 输出 H^(2) ──► H^(2)[visual_pos_masks] += V^(2)
```
注意源码中的一个精妙细节：主末层 `merger` 使用 `use_postshuffle_norm=False`（先在单 Patch 维度 `1152` 上做 LayerNorm 再拼成 $4\times 1152 = 4608$ 过双层线性 GELU），而三个中间层 `deepstack_merger_list` 开启了 `use_postshuffle_norm=True`（先做 $2\times 2$ 空间重排拼成 $4608$ 维再做联合 LayerNorm），以校准不同深度中间激活的幅值分布，防止直接加进 LLM 前 3 层残差流时冲垮语言主干激活尺度。

#### 3.2 从固定 $2\times 2$ 合并到 InternVL3.5-Flash `ViR` 内容路由与 `DvD` 解耦部署

无论是 Qwen 系列的 $2\times 2$ `PatchMerger` 还是 InternVL 的 $2\times 2$ **Pixel Unshuffle**（空间到深度折叠：$[H, W, C] \to [H/2, W/2, 4C]$，将每张 $448\times 448$、$P=14$ 子图的 $32\times 32 = 1024$ 个词元恒定压为 $\frac{1}{4}$ 即 $256$ 个词元），其共同缺陷是**对整张图施加均匀一致的固定压缩率**——密集财报小字区压得太狠可能丢字，而大片蓝天、白底留白区留 $256$ 个词元又是纯粹的算力浪费。

**InternVL3.5-Flash**（Wang et al., `arXiv:2508.18265`）从算法与系统双路破局：
1. **算法侧：`ViR`（Visual Resolution Router）与两阶段 `ViCO`（Visual Consistency Learning）**：
   - **阶段一（多压缩率一致性蒸馏）**：冻结原版 InternVL3.5 作为参考模型 $\pi_{\theta_{\text{ref}}}$（固定以 $\xi = \frac{1}{4}$ 即每块 $256$ 词元推理），待训策略模型对每个图块均匀随机采样压缩率 $\xi \in \{\frac{1}{4}, \frac{1}{16}\}$（对应 $256$ 或 $64$ 词元），最小化逐词元响应分布的 KL 散度：
     $$\mathcal{L}_{\text{ViCO}} = \mathbb{E}_{\xi \sim \mathcal{U}\{\frac{1}{4}, \frac{1}{16}\}}\left[ \frac{1}{N}\sum_{i=1}^N \mathrm{KL}\Big( \pi_{\theta_{\text{ref}}}(y_i \mid y_{<i}, I_{\frac{1}{4}}) \;\Big\|\; \pi_{\theta_{\text{policy}}}(y_i \mid y_{<i}, I_{\xi}) \Big) \right]$$
     迫使模型学会在两种压缩粒度下输出高度一致的语义分布。
   - **阶段二（基于损失比的动态路由分类器训练）**：冻结 ViT、MLP 与 LLM 主干，单独训练轻量二分类路由器 `ViR`。对第 $i$ 个图块分别测算高压缩（$\frac{1}{16}$）与低压缩（$\frac{1}{4}$）下的损失比值 $r_i = \frac{\mathcal{L}_{\text{ViCO}}(y \mid I_{1/16})}{\mathcal{L}_{\text{ViCO}}(y \mid I_{1/4})}$，取滑动历史窗口第 $k$ 百分位数作为动态阈值 $\tau$ 构造监督标签：$r_i \ge \tau$（高压缩导致显著信息损失，如密集文字/公式块）标为 $1$ 走 $256$ 词元分支，$r_i < \tau$（纯色背景块）标为 $0$ 走 $64$ 词元分支。实测削减 $50\%$ 视觉词元的同时保留近 $100\%$ 基准精度。
2. **系统侧：`DvD`（Decoupled Vision-Language Deployment 视语分离部署）**：
   在多图/视频与文本混合在线服务中，稠密 ViT 属于高算术强度的计算密集型负载，而 LLM 自回归解码属于显存带宽受限型负载；若共卡串行执行，大图 ViT 编码会严重阻塞异构批次的 LLM 连续批处理（造成语言侧 GPU 空转气泡）。`DvD` 将 `ViT + ViR + MLP` 独立部署在专用视觉推理节点池，批量产出紧凑 `BF16` 视觉特征后经 RDMA / 高速 TCP 异步流式推送至纯 LLM 节点池，形成“视觉编码 $\to$ 特征传输 $\to$ 语言 Prefill/Decode”三级重叠流水线（原理与纯文本推理的 P/D 分离异曲同工），消除了跨模态阻塞。

---

### 4. 标准库仿真验证：SigLIP 偏置与解耦、动态窗口加速、交错 M-RoPE 与 ViR 路由

下面的自包含 Python 3 标准库脚本无需第三方依赖，端到端复现并断言验证了：**（1）SigLIP `-10` 偏置翻转初期正负样本损失占比及严格批次无关梯度 vs CLIP 批次耦合梯度**、**（2）Qwen2.5-VL `smart_resize` 与 32 层窗口/全局混合注意力的算力压缩比**、**（3）Qwen3-VL `Interleaved-MRoPE` 全频段覆盖、纯文本 1D 等价性与 `rope_deltas` 增量解码位置衔接**，以及 **（4）`DeepStack` 零新增词元注入与 `ViR` 百分位动态路由省词元比例**。

```python
import math
from typing import Dict, List, Sequence, Tuple


def logsigmoid(x: float) -> float:
    """Numerically stable log(sigmoid(x)) = -log(1 + exp(-x))."""
    return -math.log1p(math.exp(-x)) if x >= 0.0 else x - math.log1p(math.exp(x))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x)) if x >= 0.0 else math.exp(x) / (1.0 + math.exp(x))


def compare_clip_vs_siglip_step(
    cosine_sim: Sequence[Sequence[float]],
    temp_inv: float = 10.0,
    siglip_bias: float = -10.0,
) -> Dict[str, float]:
    """Verify SigLIP batch-independence & -10 bias vs CLIP global-softmax coupling."""
    n = len(cosine_sim)
    # 1. SigLIP loss & gradient dL/dS_{0,1} on full N vs sub-batch (N-1)
    def siglip_stats(mat: Sequence[Sequence[float]], b: float) -> Tuple[float, float, float, float]:
        m = len(mat)
        pos_loss_sum = 0.0
        neg_loss_sum = 0.0
        grad_01 = 0.0
        for i in range(m):
            for j in range(m):
                y_ij = 1.0 if i == j else -1.0
                s_ij = temp_inv * mat[i][j] + b
                nll_ij = -logsigmoid(y_ij * s_ij)
                if i == j:
                    pos_loss_sum += nll_ij
                else:
                    neg_loss_sum += nll_ij
                if i == 0 and j == 1:
                    # Pairwise unnormalized gradient wrt logit S_{0,1}: -y_{0,1} * sigmoid(-y_{0,1} * S_{0,1})
                    grad_01 = -y_ij * sigmoid(-y_ij * s_ij)
        return (pos_loss_sum + neg_loss_sum) / m, pos_loss_sum / m, neg_loss_sum / m, grad_01

    loss_b0, pos_b0, neg_b0, _ = siglip_stats(cosine_sim, b=0.0)
    loss_bm10, pos_bm10, neg_bm10, sig_g01_full = siglip_stats(cosine_sim, b=siglip_bias)
    sub_mat = [row[:-1] for row in cosine_sim[:-1]]
    _, _, _, sig_g01_sub = siglip_stats(sub_mat, b=siglip_bias)

    # 2. CLIP row-softmax unnormalized gradient wrt S_{0,1} = p_{0,1} changes when N changes!
    def clip_row0_prob01(mat: Sequence[Sequence[float]]) -> float:
        logits = [temp_inv * x for x in mat[0]]
        mx = max(logits)
        exps = [math.exp(x - mx) for x in logits]
        return exps[1] / sum(exps)

    clip_g01_full = clip_row0_prob01(cosine_sim)
    clip_g01_sub = clip_row0_prob01(sub_mat)

    return {
        "neg_share_b0": neg_b0 / loss_b0,
        "pos_share_bm10": pos_bm10 / loss_bm10,
        "siglip_grad_diff": abs(sig_g01_full - sig_g01_sub),
        "clip_grad_diff": abs(clip_g01_full - clip_g01_sub),
    }


def smart_resize_and_window_seqlens(
    height: int,
    width: int,
    patch_size: int = 14,
    merge_size: int = 2,
    window_size_px: int = 112,
    min_pixels: int = 56 * 56,
    max_pixels: int = 28 * 28 * 1280,
) -> Dict[str, object]:
    """Replicate Qwen2.5-VL smart_resize + 2x2 merger grid + window attention FLOPs reduction."""
    factor = patch_size * merge_size
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor

    grid_h, grid_w = h_bar // patch_size, w_bar // patch_size
    vit_patches = grid_h * grid_w
    llm_tokens = vit_patches // (merge_size * merge_size)

    # Window partitioning in merger-unit coordinates (112px / 14px / 2 = 4 merger units = 8 patches)
    vit_merger_window = window_size_px // patch_size // merge_size
    mh, mw = grid_h // merge_size, grid_w // merge_size
    cu_window_seqlens = [0]
    for r0 in range(0, mh, vit_merger_window):
        for c0 in range(0, mw, vit_merger_window):
            rh = min(vit_merger_window, mh - r0)
            cw = min(vit_merger_window, mw - c0)
            win_patches = (rh * merge_size) * (cw * merge_size)
            cu_window_seqlens.append(cu_window_seqlens[-1] + win_patches)

    full_attn_ops = vit_patches * vit_patches
    win_attn_ops = sum(
        (cu_window_seqlens[i + 1] - cu_window_seqlens[i]) ** 2
        for i in range(len(cu_window_seqlens) - 1)
    )
    # 32-layer ViT: 4 full-attention layers + 28 window-attention layers
    hybrid_32l_ops = 4 * full_attn_ops + 28 * win_attn_ops
    all_full_32l_ops = 32 * full_attn_ops
    return {
        "resized_hw": (h_bar, w_bar),
        "vit_patches": vit_patches,
        "llm_tokens": llm_tokens,
        "num_windows": len(cu_window_seqlens) - 1,
        "attn_speedup_32l": all_full_32l_ops / hybrid_32l_ops,
    }


def verify_mrope_and_deepstack_and_vir() -> Dict[str, object]:
    """Verify Chunked vs Interleaved M-RoPE, rope_deltas, DeepStack 0-extra-tokens, and ViR routing."""
    head_dim = 128
    half_dim = head_dim // 2  # 64 frequency pairs
    base = 500000.0
    inv_freq = [1.0 / (base ** (2 * k / head_dim)) for k in range(half_dim)]

    # 1. Compare axis assignment of 64 frequency pairs: Qwen2-VL [16,24,24] vs Qwen3-VL Interleaved [24,20,20]
    chunked_sec = (16, 24, 24)
    chunked_axes = [0] * chunked_sec[0] + [1] * chunked_sec[1] + [2] * chunked_sec[2]

    inter_sec = (24, 20, 20)
    # Exact HF Qwen3VLTextRotaryEmbedding.recomposition_frequencies logic:
    inter_axes = [0] * half_dim
    for dim, offset in enumerate((1, 2), start=1):
        length = inter_sec[dim] * 3  # 60
        for idx in range(offset, length, 3):
            inter_axes[idx] = dim

    assert len(chunked_axes) == half_dim and len(inter_axes) == half_dim
    assert (inter_axes.count(0), inter_axes.count(1), inter_axes.count(2)) == inter_sec

    # Lowest frequency index held by Temporal axis (larger index = longer wavelength / long-video range)
    max_t_idx_chunked = max(i for i, a in enumerate(chunked_axes) if a == 0)  # 15 (only high-freq!)
    max_t_idx_inter = max(i for i, a in enumerate(inter_axes) if a == 0)      # 63 (reaches lowest freq!)

    # Verify pure-text equivalence: when pos_t == pos_h == pos_w == m, Interleaved-MRoPE == 1D RoPE
    m = 37
    freqs_3d = [[m * f for f in inv_freq] for _ in range(3)]
    composed_cos = [math.cos(freqs_3d[inter_axes[i]][i]) for i in range(half_dim)] * 2
    rope_1d_cos = [math.cos(m * f) for f in inv_freq] * 2
    max_text_diff = max(abs(a - b) for a, b in zip(composed_cos, rope_1d_cos))

    # 2. Verify get_rope_index + mrope_position_deltas for [2 text] + [3x4 merged image = 12 tokens] + [3 text]
    prefix_len, img_h, img_w, suffix_len = 2, 3, 4, 3
    img_tokens = img_h * img_w  # 12 tokens in sequence, but max spatial coord is max(3,4)-1 = 3!
    total_seq_len = prefix_len + img_tokens + suffix_len  # 17
    # Prefix: [0, 1]; Image: start=2, H in [2..4], W in [2..5] -> max=5, next current_pos=6; Suffix: [6, 7, 8]
    next_after_img = prefix_len + max(img_h, img_w)  # 2 + 4 = 6
    max_pos_id = next_after_img + suffix_len - 1     # 8
    rope_delta = (max_pos_id + 1) - total_seq_len    # 9 - 17 = -8
    decode_step0_pos = total_seq_len + rope_delta    # 17 + (-8) = 9 (seamless continuation after 8!)

    # 3. Verify Qwen3-VL DeepStack residual injection adds 0 sequence tokens
    seq_hidden = [[0.1 * t, -0.2 * t] for t in range(total_seq_len)]
    visual_mask = [False] * prefix_len + [True] * img_tokens + [False] * suffix_len
    deepstack_layers = [
        [[0.05 * (lvl + 1), 0.02 * (lvl + 1)] for _ in range(img_tokens)]
        for lvl in range(3)  # extracted from ViT blocks [8, 16, 24]
    ]
    for lvl_embeds in deepstack_layers:
        v_idx = 0
        for pos, is_vis in enumerate(visual_mask):
            if is_vis:
                seq_hidden[pos][0] += lvl_embeds[v_idx][0]
                seq_hidden[pos][1] += lvl_embeds[v_idx][1]
                v_idx += 1
        assert v_idx == img_tokens
    assert len(seq_hidden) == total_seq_len  # 0 extra tokens added!

    # 4. Verify InternVL3.5-Flash ViR dynamic routing (256 vs 64 tokens per tile via percentile tau)
    # 8 tiles: 4 dense OCR/chart tiles (high KL loss when compressed 1/16) + 4 plain background tiles
    loss_1_4 = [0.20, 0.22, 0.25, 0.21, 0.20, 0.18, 0.19, 0.20]
    loss_1_16 = [0.68, 0.77, 0.85, 0.63, 0.21, 0.19, 0.20, 0.21]
    ratios = [l16 / l4 for l16, l4 in zip(loss_1_16, loss_1_4)]
    sorted_r = sorted(ratios)
    tau = 0.5 * (sorted_r[3] + sorted_r[4])  # 50th percentile dynamic threshold
    routes = [1 if r >= tau else 0 for r in ratios]  # 1 -> 256 tokens (1/4), 0 -> 64 tokens (1/16)
    routed_tokens = sum(256 if y == 1 else 64 for y in routes)
    fixed_tokens = 8 * 256

    return {
        "max_t_idx_chunked": max_t_idx_chunked,
        "max_t_idx_inter": max_t_idx_inter,
        "max_text_diff": max_text_diff,
        "rope_delta": rope_delta,
        "decode_step0_pos": decode_step0_pos,
        "deepstack_seq_len": len(seq_hidden),
        "vir_token_saving": 1.0 - routed_tokens / fixed_tokens,
        "vir_routes": routes,
    }


if __name__ == "__main__":
    # Zero-mean random-like cosine similarities on unit sphere (diagonal slightly positive at init)
    sim_matrix = [
        [0.08, -0.03, 0.02, -0.01, 0.04, -0.02, 0.01, -0.04],
        [-0.03, 0.07, -0.02, 0.03, -0.01, 0.02, -0.03, 0.01],
        [0.02, -0.02, 0.09, -0.04, 0.01, -0.01, 0.03, -0.02],
        [-0.01, 0.03, -0.04, 0.06, -0.02, 0.04, -0.01, 0.02],
        [0.04, -0.01, 0.01, -0.02, 0.08, -0.03, 0.02, -0.01],
        [-0.02, 0.02, -0.01, 0.04, -0.03, 0.07, -0.02, 0.03],
        [0.01, -0.03, 0.03, -0.01, 0.02, -0.02, 0.09, -0.03],
        [-0.04, 0.01, -0.02, 0.02, -0.01, 0.03, -0.03, 0.08],
    ]
    sig_res = compare_clip_vs_siglip_step(sim_matrix, temp_inv=10.0, siglip_bias=-10.0)
    assert sig_res["neg_share_b0"] > 0.90, "Without -10 bias, O(N^2) negatives dominate early loss!"
    assert sig_res["pos_share_bm10"] > 0.99, "With b=-10, positive pairs dominate initial gradient!"
    assert sig_res["siglip_grad_diff"] == 0.0, "SigLIP pairwise gradient must be strictly batch-independent!"
    assert sig_res["clip_grad_diff"] > 1e-3, "CLIP softmax gradient must couple across batch size!"

    dyn_res = smart_resize_and_window_seqlens(1120, 840)
    assert dyn_res["resized_hw"] == (1120, 840)
    assert dyn_res["vit_patches"] == 4800 and dyn_res["llm_tokens"] == 1200
    assert dyn_res["attn_speedup_32l"] > 7.0

    arch_res = verify_mrope_and_deepstack_and_vir()
    assert arch_res["max_t_idx_chunked"] == 15 and arch_res["max_t_idx_inter"] == 63
    assert arch_res["max_text_diff"] == 0.0
    assert arch_res["rope_delta"] == -8 and arch_res["decode_step0_pos"] == 9
    assert arch_res["deepstack_seq_len"] == 17
    assert arch_res["vir_routes"] == [1, 1, 1, 1, 0, 0, 0, 0]
    assert abs(arch_res["vir_token_saving"] - 0.375) < 1e-9

    print(
        f"[SigLIP] b=0 neg_loss_share={sig_res['neg_share_b0']:.1%} -> "
        f"b=-10 pos_loss_share={sig_res['pos_share_bm10']:.2%}; "
        f"grad_diff(N=8 vs 7): SigLIP={sig_res['siglip_grad_diff']:.1e}, CLIP={sig_res['clip_grad_diff']:.4f}"
    )
    print(
        f"[DynamicViT] 1120x840 -> patches={dyn_res['vit_patches']}, merged_tokens={dyn_res['llm_tokens']}, "
        f"windows={dyn_res['num_windows']}, 32L_attn_speedup={dyn_res['attn_speedup_32l']:.2f}x"
    )
    print(
        f"[Interleaved-MRoPE] max_temporal_freq_idx: chunked={arch_res['max_t_idx_chunked']} vs "
        f"interleaved={arch_res['max_t_idx_inter']}; text_1d_diff={arch_res['max_text_diff']:.1e}; "
        f"rope_delta={arch_res['rope_delta']} -> decode_pos0={arch_res['decode_step0_pos']}"
    )
    print(
        f"[DeepStack & ViR] deepstack_seq_len={arch_res['deepstack_seq_len']} (+0 extra tokens); "
        f"ViR routes={arch_res['vir_routes']}, token_saving={arch_res['vir_token_saving']:.1%}"
    )
```

运行输出：

```text
[SigLIP] b=0 neg_loss_share=92.7% -> b=-10 pos_loss_share=100.00%; grad_diff(N=8 vs 7): SigLIP=0.0e+00, CLIP=0.0064
[DynamicViT] 1120x840 -> patches=4800, merged_tokens=1200, windows=80, 32L_attn_speedup=7.34x
[Interleaved-MRoPE] max_temporal_freq_idx: chunked=15 vs interleaved=63; text_1d_diff=0.0e+00; rope_delta=-8 -> decode_pos0=9
[DeepStack & ViR] deepstack_seq_len=17 (+0 extra tokens); ViR routes=[1, 1, 1, 1, 0, 0, 0, 0], token_saving=37.5%
```

## 延伸 / 追问

**追问 1：在图文混合微调与预训练中，为什么每条样本内视觉/长答案与短回答词元数差异悬殊时，标准词元平均交叉熵会损害纯文本能力或短答案准确性？Qwen3-VL 与 InternVL 的“平方根重加权（Square-Root Reweighting / Square Averaging）”是如何平衡损失权重的？**

在多模态混合训练中，单条样本的有效监督词元数 $n_m$ 可从 $1$ 个词（如 VQA 是/否简答、分类标签）跨越到数千个词（如长篇纯文本代码推理、多页 OCR Markdown 转写）。若采用全局词元平均（Token-Level Mean，每样本权重 $\propto n_m$），一条 2000 词的长文本样本梯度贡献等价于 2000 条单字 VQA 样本，导致短答案视觉问答欠拟合；反之若采用样本级平均（Sample-Level Mean，每词元除以 $n_m$，每样本总权重 $\propto 1$），单字简答词元的梯度会被放大上千倍，引发严重训练震荡并侵蚀 LLM 原有的长链语言推理能力。InternVL2.5/3.5 与 Qwen3-VL 引入折中的**平方根重加权（Square Averaging）**：令单条样本内每个有效词元分配权重 $w_m = \frac{1}{\sqrt{n_m}}$（使得长度为 $n_m$ 的整条样本累计有效梯度贡献正比于 $n_m \cdot \frac{1}{\sqrt{n_m}} = \sqrt{n_m}$），在抑制超长序列霸占梯度的同时避免单字样本梯度爆炸，实现了多模态感知增益与纯文本基座零退化的帕累托平衡。

**追问 2：Flamingo / Llama-3.2-Vision 采用的“冻结 LLM + 门控交叉注意力适配器（Gated Cross-Attention）”与 Qwen-VL / InternVL 采用的“早期序列拼接自注意力（ViT-MLP-LLM 全解冻）”在能力上限与工程部署上有何本质取舍？**

两者的核心分水岭在于**视觉表征能否直接参与 LLM 主干自注意力层的全量交互重组**：（1）在 **Llama-3.2-Vision 式门控交叉注意力**中，原装 LLM 权重 $100\%$ 冻结，仅每隔若干层插入带零初始化门控 $\tanh(\alpha)$（初始 $\alpha=0 \implies \tanh(0)=0$）的 Cross-Attention 层去查询视觉特征；其最大工程红利是**完美无损保留纯文本 LLM 的一切基准表现**（当无图像输入时跳过交叉层即退化为原版文本模型），且超多图/视频词元无需塞入主干自注意力 KV Cache；但代价是 LLM 自身无法调整内部注意力头去联合推理复杂图文拓扑，在密集 OCR、精细图表几何推理与 GUI 坐标点击任务上天花板受限；（2）在 **Qwen3-VL / InternVL3.5 式序列内融合（配合渐进式多阶段解冻与平方根损失重加权）**中，视觉词元与文本词元处于同一自注意力空间自由交互，细粒度多模态推理上限显著更高，只要配合高质量纯文本回放配比即可克服早期“解冻 LLM 导致语言退化”的弊病，已成为当前旗舰全能 VLM 的主流架构。

**追问 3：多模态模型输出视觉定位框（Visual Grounding Bounding Box）时，为什么行业在“归一化浮点 `[0.123, 0.456]`”、“千分制整数 `[0, 1000]`”与“绝对像素坐标”之间经历了反复权衡？原生动态分辨率下该如何选型？**

在固定缩放或拼接切图时代，模型看不到真实原图长宽，只能预测相对比例坐标（如 `[0, 1000]` 归一化千分制整数，优于易受分词碎片影响的冗长小数）；但在极端长宽比图像（如 $300\times 3000$ 网页长截图）上，纵向 $1$ 个千分单位跨度高达 $3\text{ px}$，而横向仅 $0.3\text{ px}$，各向异性量化误差导致窄小按钮定位失准。进入 Qwen2.5-VL 原生动态分辨率时代后，由于 `smart_resize` 输入网格与真实像素尺度直接成正比，直接输出基于输入图像的**绝对像素坐标**能让视觉 Patch 2D-RoPE 网格步长与数值坐标建立恒定物理比例映射，一度提升了 GUI 点击精度；而到 **Qwen3-VL** 与跨分辨率泛化场景中，当配合 `NaFlex`/动态预算缩放时，统一的 **`[0, 1000]` 相对整数坐标系**（辅以专用坐标词元或 IoU + L1 可验证强化学习奖励 RLVR）能彻底解耦客户端重采样倍率，避免推理时调整 `max_pixels` 预算后模型预测的绝对像素值与缩放后画幅错位，工程接口更加鲁棒。

## 常见误区

- **误区一：认为 Qwen2-VL 的 `mrope_section = [16, 24, 24]` 代表实数维度数（共 64 维旋转、剩下 64 维不旋转），或者把 `head_dim` 连续切成 3 大段**。事实恰恰相反：`mrope_section` 的单位是**半头维旋转频率对数（Pairs）**，$(16 + 24 + 24) \times 2 = 128 = \text{head\_dim}$，全部 128 维实数分量都参与旋转；且因采用 LLaMA 风格的半维对折 `rotate_half`，频率向量在 `cat((freq, freq), dim=-1)` 后在内存上呈现 `[16T, 24H, 24W, 16T, 24H, 24W]` 的 6 段镜像布局；到 Qwen3-VL `Interleaved-MRoPE` 更演进为三轴在 64 组频率对上按步长 3 交错轮转，彻底消除了“时间轴只有高频、空间轴没有最高频”的频谱失衡。
- **误区二：认为现代 VLM 选用 SigLIP / SigLIP 2 作视觉塔是因为“Sigmoid 损失批次无关，所以 VLM 微调更稳定”**。这是典型的阶段张冠李戴：SigLIP 的成对 Sigmoid 损失与 $-10$ 偏置仅作用于**视觉编码器自身的图文对比预训练阶段**；当视觉塔接入 VLM 进行对齐（Stage 0/1）与指令微调（SFT）时，训练目标早已变成语言端 Next-Token 交叉熵损失，根本不存在对比批次耦合问题。VLM 选型 SigLIP 2 的真实依据是其融合了 LocCa 区域定位、SILC 自蒸馏掩码预测、多语言语料及 `NaFlex` 可变比例抗锯齿位置插值后，产出的密集空间特征质量显著优于早期低分辨率 CLIP。
- **误区三：把 InternVL 代码中的 `pixel_shuffle` 当成超分辨率上采样，或认为多模态推理在 Decode 阶段可以像纯文本一样直接用 `past_key_values.get_seq_length()` 作下一个 Token 的位置 ID**。首先，InternVL 投影器前将 $2\times 2$ 相邻块折叠进通道维（空间减半、通道乘 4、词元数缩至 $\frac{1}{4}$）在数学方向上实为下采样的 **Pixel Unshuffle（Space-to-Depth）**（官方仓库 Issue #727 已确认函数名为早期历史沿用）；其次，在采用 M-RoPE 的 VLM 中，一张 $H_m \times W_m$ 图像占据 $H_m W_m$ 个物理 KV 槽位但仅推进 $\max(H_m, W_m)$ 个逻辑位置步长，Decode 期若漏加负偏移 `mrope_position_deltas`，新生成词元的位置旋转角会发生跳跃断层，直接导致多图或高分辨率回答乱码。

## 参考

- [WeThinkIn/AIGC-Interview-Book — 5.4 AI 多模态主流模型核心技术高频考点（Pinned Commit `aa5ffa35`）](https://github.com/WeThinkIn/AIGC-Interview-Book/blob/aa5ffa35deda55eafed84bdb79d225b2a42db9ad/AI%E5%A4%9A%E6%A8%A1%E6%80%81%E5%9F%BA%E7%A1%80/4_AI%E5%A4%9A%E6%A8%A1%E6%80%81%E4%B8%BB%E6%B5%81%E6%A8%A1%E5%9E%8B%E6%A0%B8%E5%BF%83%E6%8A%80%E6%9C%AF%E9%AB%98%E9%A2%91%E8%80%83%E7%82%B9.md)（公开面试题线索来源一：涵盖原生动态分辨率演进、DeepStack 多层融合、M-RoPE / Interleaved-MRoPE 与 ViR/DvD 考题；核实日期：2026-12-12）
- [wanshuiyin/ARIS-in-AI-Offer — VLM 多模态面试 Cheat Sheet（Pinned Commit `59636aab`）](https://github.com/wanshuiyin/ARIS-in-AI-Offer/blob/59636aab0042e8aef8baec9c4f2a3dd5bde07096/docs/tutorials/vlm_multimodal_tutorial.md)（公开面试题线索来源二：涵盖 CLIP vs SigLIP 推导、`-10` 偏置分析、AnyRes vs 动态分辨率及 `mrope_section` 维度辨析；核实日期：2026-12-12）
- [Zhai et al., *Sigmoid Loss for Language Image Pre-Training* (SigLIP, ICCV 2023, arXiv:2303.15343)](https://arxiv.org/abs/2303.15343) 与 [Tschannen et al., *SigLIP 2: Multilingual Vision-Language Encoders with Improved Semantic Understanding, Localization, and Dense Features* (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786)
- [Wang et al., *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution* (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191)、[Bai et al., *Qwen2.5-VL Technical Report* (arXiv:2502.13923)](https://arxiv.org/abs/2502.13923) 与 [Bai et al., *Qwen3-VL Technical Report* (arXiv:2511.21631)](https://arxiv.org/abs/2511.21631)
- [Meng et al., *DeepStack: Deeply Stacking Visual Tokens is Surprisingly Simple and Effective for LMMs* (NeurIPS 2024, arXiv:2406.04334)](https://arxiv.org/abs/2406.04334) 与 [Wang et al., *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency* (arXiv:2508.18265)](https://arxiv.org/abs/2508.18265)
- [Hugging Face Transformers — `modular_qwen3_vl.py` / `modular_qwen2_5_vl.py` / `modeling_qwen2_vl.py`（Pinned Commit `2359e4a9`）](https://github.com/huggingface/transformers/blob/2359e4a984d6733944b35784fa795991fa30e13b/src/transformers/models/qwen3_vl/modular_qwen3_vl.py) 与 [`modeling_siglip.py`（Pinned Commit `59cbf794`）](https://github.com/huggingface/transformers/blob/59cbf794d21998903bf693809e1a98481d4a7283/src/transformers/models/siglip/modeling_siglip.py)
