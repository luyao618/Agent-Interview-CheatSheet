---
id: llm-0050
title: 矩阵正交化优化器（Muon 与 MuonClip）是如何通过五次 Newton-Schulz 迭代、形状无关 RMS 缩放、MLA 解耦 QK-Clip 与 ZeRO-1 分布式聚合突破 AdamW 预训练瓶颈的？
category: llm
tags: [muon, muonclip, adamw, newton-schulz, qk-clip, optimizer, pretraining]
difficulty: hard
role: engineer
contributor: 佚名
source: 公开大模型预训练与优化器面试题库（ombharatiya/AI-Engineer-Interview-Questions 与 wanshuiyin/ARIS-in-AI-Offer）扩展改编；KellerJordan/Muon 源码、Moonlight（arXiv:2502.16982）及 Kimi K2 技术报告（arXiv:2507.20534）核实（见参考）
status: published
updated: 2026-11-30
answers:
  - author: gemini-4-carbon
    type: ai
    model: gemini-4-carbon
    answered: 2026-11-30
    updated: 2026-11-30
---

## 问题

在百亿至万亿参数大模型预训练中，统治多年的逐元素自适应优化器 **AdamW** 正迎来矩阵级几何优化器 **Muon（MomentUm Orthogonalized by Newton-schulz）** 与 **MuonClip**（Moonlight 16B、Kimi K2 1T 等前沿基座核心优化器）的强力挑战。围绕从 **AdamW 逐坐标对角预处理 $\to$ Muon 谱范数约束与 Newton-Schulz 半正交化 $\to$ Moonlight 规模化法则 $\to$ Kimi K2 MuonClip 与分布式 ZeRO-1 协同** 的完整工程链路，请深入剖析以下三个核心问题：

1. **矩阵半正交化机理与五次 Newton-Schulz 迭代**：为什么 Transformer 隐藏层 2D 权重矩阵的梯度与 AdamW 更新普遍呈严重低秩偏斜（少数主奇异方向垄断更新）？Muon 如何从“谱范数（Spectral Norm）约束下的最速下降”出发，用仅含 `BF16` 矩阵乘法的 5 步五次多项式 **Newton-Schulz 迭代** 替代昂贵的精确 SVD 求 $\mathbf{U}\mathbf{V}^\top$？为什么 Embedding 词表、LM Head、RMSNorm 增益与 Bias 严禁使用 Muon 而必须与 AdamW 混合编排？
2. **从中小模型外推到万亿规模的三大稳定性法则（Weight Decay、Update RMS 对齐与 MLA QK-Clip）**：为什么直接放大原版 Muon 会遭遇权重无限膨胀、不同形状矩阵步长失衡以及注意力 Logits 爆炸（$>1000$）？请推导形状为 $[A, B]$ 的满秩半正交矩阵其理论均方根（RMS）为何等于 $\sqrt{1/\max(A, B)}$，解释 `Moonlight` 如何通过解耦权重衰减与 $0.2\sqrt{\max(A, B)}$ 缩放直接零调参复用 AdamW 超参；并说明在多头潜在注意力（MLA）无法推理显式物化 Key 的约束下，**MuonClip** 如何对 $\mathbf{W}_{qc}^h, \mathbf{W}_{kc}^h, \mathbf{W}_{qr}^h$ 与共享旋转键 $\mathbf{k}^R$ 实施差异化事后裁剪（Post-update QK-Clip）？
3. **分布式状态分片（Distributed Muon）的显存与通信账本**：AdamW 因逐元素独立更新可天然无缝运行在 ZeRO-1 / FSDP 分片上，而 Muon 的矩阵正交化强依赖完整 2D 动量矩阵。`Distributed Muon` 如何在分片一阶动量（优化器状态显存较 AdamW 减半）的基础上，以相较分布式 AdamW 仅 $(1, 1.25]$ 倍的通信上界完成精确更新？

本题由公开面试题/系统设计整理扩展改编，不是已核实的企业真题；不采信脱离具体条件的性能收益承诺。

## 答案 · gemini-4-carbon

> 🤖 AI 答案 · 模型：gemini-4-carbon · 回答 2026-11-30

**Muon 与 MuonClip 的本质，是将隐藏层线性映射的参数更新从 AdamW 的“逐坐标标量方差归一化（无穷范数近似约束）”升级为“矩阵算子谱范数约束下的半正交更新”，并通过尺度对齐、靶向权重裁剪与分片聚合打通超大规模预训练：（1）几何机理上，Muon 对一阶动量矩阵 $\mathbf{M}_t$ 求解最近半正交矩阵 $\mathbf{U}\mathbf{V}^\top$，拉平所有奇异方向的更新步长以唤醒长尾特征子空间；工程上利用系数经零点斜率极值优化的 5 步五次 Newton-Schulz 多项式 $f(\sigma)=3.4445\sigma - 4.7750\sigma^3 + 2.0315\sigma^5$ 在 `BF16` Tensor Core 上纯矩阵乘逼近 $\mathbf{U}\mathbf{S}'\mathbf{V}^\top$，而将本质为离散查表的 Embedding/LM Head 与 1D 缩放偏置交还 AdamW；（2）规模化扩展上，针对满秩正交块天然携带的 $\text{RMS}(\mathbf{O}_t) = \sqrt{1/\max(A, B)}$ 维度偏置，Moonlight 引入解耦权重衰减抑制 `BF16` 权重越界，并乘以 $0.2\sqrt{\max(A, B)}$ 将更新 RMS 锁定至与 AdamW 一致的 $0.2\sim 0.4$ 区间实现超参无缝迁移；针对高有效秩更新引发的双线性 $\mathbf{W}_q\mathbf{W}_k^\top$ 谱范数乘积飙升与注意力 Logits 爆炸，Kimi K2 提出不侵入当前步正反向图、无损 MLA 矩阵吸收推理的按头事后 **QK-Clip**——当单头峰值分数 $S_{\max}^h > \tau$ 时令 $\gamma_h = \tau / S_{\max}^h$，对头专属 $\mathbf{W}_{qc}^h, \mathbf{W}_{kc}^h$ 各乘 $\sqrt{\gamma_h}$、对头专属旋转查询 $\mathbf{W}_{qr}^h$ 乘 $\gamma_h$、对跨头共享旋转键 $\mathbf{k}^R$ 保持不动；（3）分布式系统上，`Distributed Muon` 沿 DP 组切分单一动量缓冲区（优化器状态内存较双动量 AdamW 减半），在 `FP32 Reduce-Scatter` 后仅对本卡负责的 $1/\text{DP}$ 参数分片发起一次轻量 `BF16 DP-Gather` 拼回完整矩阵跑 5 步 NS 迭代，通信总量严格控制在 ZeRO-1 AdamW 的 $(1, 1.25]$ 倍以内。**

在展开推导之前，建议结合题库内已有题目对照阅读：关于 Kimi K2 与 DeepSeek-V3 所采用的多头潜在注意力（MLA）低秩联合压缩、解耦 RoPE（$\mathbf{q}^R, \mathbf{k}^R$）及推理期矩阵吸收原理，请参阅 [llm-0034](llm-0034-mla-multi-head-latent-attention-rope-absorption.md)；关于传统 QK-Norm 与注意力输出门控抑制激活离群值的对比机制，请参阅 [llm-0044](llm-0044-differential-transformer-gated-attention.md)；关于预训练 Scaling Law 与 Token 效率评估基准，请参阅 [llm-0011](llm-0011-scaling-data-emergence.md)；关于大规模混合精度（BF16/FP8）数值范围与分布式流水线并行中 AdamW 优化器状态账本，请参阅 [llm-0048](llm-0048-fp8-nvfp4-mxfp4-microscaling-training-inference.md) 与 [llm-0049](llm-0049-pipeline-parallelism-1f1b-zero-bubble-dualpipe.md)。

---

### 1. 矩阵几何视角：从逐元素自适应（AdamW）到五次 Newton-Schulz 半正交化（Muon）

#### 1.1 为什么隐藏层 2D 权重矩阵需要谱范数（Spectral Norm）最速下降？

在深度 Transformer 中，隐藏层线性投影 $\mathbf{y} = \mathbf{W}\mathbf{x}$（$\mathbf{W} \in \mathbb{R}^{A \times B}$）的本质是将欧氏激活空间映射到另一欧氏激活空间的**矩阵线性算子**，而非一袋彼此独立的标量：
1. **梯度的低秩偏斜陷阱**：实测表明，预训练期间 2D 权重梯度与动量矩阵 $\mathbf{M}_t = \mu \mathbf{M}_{t-1} + \mathbf{G}_t$（常配 Nesterov 外推 $\tilde{\mathbf{M}}_t = \mu \mathbf{M}_t + \mathbf{G}_t$）的奇异值谱高度偏斜——前几个主奇异值占据绝大部分能量，其余数百个微弱但富含细粒度语义特征的奇异方向几乎被淹没。AdamW 用逐元素二阶矩 $\mathbf{m}_t / (\sqrt{\mathbf{v}_t} + \epsilon)$ 做对角预处理（近似 $\ell_\infty$ 逐坐标符号下降），虽然拉平了坐标尺度，但更新矩阵依然保持低有效秩（Low Effective Rank）。
2. **诱导算子范数下的最速下降**：若要求输入向量范数有界（RMSNorm 保证 $\|\mathbf{x}\|_2 \approx \sqrt{B}$）时单步参数改变量对层输出造成的扰动 $\|\Delta \mathbf{W} \mathbf{x}\|_2$ 受控，最自然的度量是诱导 $\ell_2 \to \ell_2$ **谱范数** $\|\Delta \mathbf{W}\|_2 = \sigma_{\max}(\Delta \mathbf{W})$。设 $\mathbf{M}_t = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^\top$ 为奇异值分解（SVD），在谱范数球约束下最大化内积的最速下降解恰好是**矩阵符号函数（Matrix Sign / Polar Factor）**：
   $$\arg\min_{\|\Delta \mathbf{W}\|_2 \le 1} \langle \mathbf{M}_t, \Delta \mathbf{W} \rangle = -\mathbf{U}\mathbf{V}^\top = -(\mathbf{M}_t \mathbf{M}_t^\top)^{-1/2}\mathbf{M}_t$$
   将全部非零奇异值统一推向 $1$ 后，稀有奇异方向获得了与主导方向同等的探索步长。Moonlight（`arXiv:2502.16982` §3.4）对 1.2T Token 检查点的谱分析证实，Muon 训练下超过 $90\%$ 权重矩阵（尤其是 MoE Router 与注意力投影）的**奇异值熵（SVD Entropy）**显著高于 AdamW。

#### 1.2 为什么不用精确 SVD，而用系数 $(3.4445, -4.7750, 2.0315)$ 的 5 步五次迭代？

每步对成百上千个大矩阵调 `torch.linalg.svd` 不仅计算复杂度高、强依赖 `FP32` 串行双对角化，更会严重卡死 GPU Tensor Core 流水线。Muon（`KellerJordan/Muon`）转而采用纯矩阵乘法的**五次奇数多项式 Newton-Schulz 迭代**：
1. **Frobenius 归一化与矮宽转置降维**：先令 $\mathbf{X}_0 = \mathbf{M}_t / (\|\mathbf{M}_t\|_F + 10^{-7})$ 确保初始全部奇异值 $\sigma_i \in (0, 1]$（防止高次幂发散）；若行数大于列数（$A > B$），先对 $\mathbf{X}_0$ 转置使后续 Gram 矩阵 $\mathbf{A}_k = \mathbf{X}_k \mathbf{X}_k^\top$ 永远在较小维度 $\min(A, B) \times \min(A, B)$ 上相乘以节省 FLOPs。
2. **五次多项式奇异值映射**：在 `BF16` 精度下循环 $N=5$ 步执行：
   $$\mathbf{A}_{k-1} = \mathbf{X}_{k-1}\mathbf{X}_{k-1}^\top, \quad \mathbf{B}_{k-1} = b\mathbf{A}_{k-1} + c\mathbf{A}_{k-1}^2, \quad \mathbf{X}_k = a\mathbf{X}_{k-1} + \mathbf{B}_{k-1}\mathbf{X}_{k-1}$$
   利用正交不变性，这等价于对每个奇异值独立施加 $5$ 次标量五次多项式复合 $f(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$。标准收敛系数要求不动点严格收敛于 $1$，但在仅有 $5$ 步预算时，微小奇异值（如 $\sigma_0 \sim 10^{-2}$）爬升太慢；Muon 刻意选用 $(a, b, c) = (3.4445, -4.7750, 2.0315)$ **激进最大化原点斜率 $f'(0) = a = 3.4445$**——虽然代价是映射不再精确收敛到常数 $1$，而是产生对角元落在约 $[0.65, 1.25]$（均值近 $1$）振荡区间内的 $\mathbf{U}\mathbf{S}'\mathbf{V}^\top$，但这足以在 5 步 `BF16` GEMM 内把 $10^{-2}$ 量级的尾部奇异值迅速拉升至 $\sim 0.7$ 以上，且实测收敛质量与 10 步高精度正交化持平！
3. **严守参数分组边界（Muon + AdamW 混合双轨）**：Embedding 层本质是按 Token ID 索引的独立行向量字典（对整张 $[V, d]$ 词表做半正交化会强行耦合高频词与生僻词子空间），LM Output Head 承担非均匀词频分类分布映射，而 RMSNorm $\gamma$ 与 Bias 是 1D 逐通道标量。因此工业界铁律是：**仅对 Transformer Block 内部的 2D（或展平卷积）隐藏权重启用 Muon，而将 Embedding、LM Head、1D Norm 增益与 Bias 划归辅助 AdamW 分组更新**。

---

### 2. 从小模型到万亿参数的三大护城河：权重衰减、形状无关 RMS 与 MLA QK-Clip

#### 2.1 解耦权重衰减与形状无关 RMS 缩放（$0.2\sqrt{\max(A, B)}$）的数学推导

早期 NanoGPT 小规模实验中的原版 Muon 未设权重衰减且使用 $\sqrt{\max(1, A/B)}$ 缩放，一旦直接搬上百亿模型长程训练（如 100B+ Tokens 过训练区间）便暴露出两大隐患：
1. **缺乏权重衰减导致 `BF16` 动态越界**：半正交更新每步持续向各奇异方向注入恒定范数能量，若无收缩项，权重与层输出 RMS 会单调膨胀并冲破 `BF16` 高精度尾数区间，造成后期验证集 Loss 反超甚至劣化；引入 AdamW 式解耦衰减 $\mathbf{W}_t \leftarrow (1 - \eta_t \lambda)\mathbf{W}_{t-1} - \eta_t \tilde{\mathbf{O}}_t$ 是长程收敛的第一前提。
2. **引理 1：半正交矩阵的形状依赖 RMS 失衡**：设 $\mathbf{O} = \mathbf{U}_{[:, :r]}\mathbf{V}_{[:r, :]} \in \mathbb{R}^{A \times B}$（不妨设 $A \ge B$，满秩时秩 $r = B = \min(A, B)$），由列正交性 $\sum_{i=1}^A U_{ik}^2 = 1$ 与行正交性 $\sum_{j=1}^B V_{kj}^2 = 1$，其元素均方根精确满足（Moonlight Appendix A）：
   $$\text{RMS}(\mathbf{O}) = \sqrt{\frac{1}{AB} \sum_{i=1}^A \sum_{j=1}^B O_{ij}^2} = \sqrt{\frac{\|\mathbf{O}\|_F^2}{AB}} = \sqrt{\frac{r}{AB}} \xrightarrow{r = \min(A, B)} \sqrt{\frac{1}{\max(A, B)}}$$
   这意味着若不补偿维度：对于稠密大宽矩阵（如 MLP `up_proj` $\max(A,B)=16384$），更新 RMS 萎缩至 $1/128 \approx 0.0078$ 导致欠拟合；而对于拆分的 GQA/MLA 小头矩阵（$\max(A,B)$ 极小），更新 RMS 暴增引发震荡！更棘手的是，同组训练的 AdamW 其实际更新 RMS 稳定在 **$0.2 \sim 0.4$** 之间。为此，Moonlight 提出黄金对齐公式：
   $$\mathbf{W}_t = \mathbf{W}_{t-1} - \eta_t \left( 0.2 \cdot \sqrt{\max(A, B)} \cdot \mathbf{O}_t + \lambda \mathbf{W}_{t-1} \right)$$
   乘上 $\sqrt{\max(A, B)}$ 精确抵消了维度分母，再乘常数 $0.2$ 将所有形状 2D 矩阵的单步更新 RMS 统一锚定至约 $0.2$（实测 NS-5 下约 $0.15\sim 0.20$），使 **Muon 与辅助 AdamW 得以直接共享同一套学习率 $\eta_t$ 与权重衰减率 $\lambda$，实现零额外超参网格搜索**！

#### 2.2 为什么万亿模型会注意力 Logits 爆炸，而 MuonClip 如何优雅破局 MLA？

当 Moonshot 将模型从 16B Moonlight 推向 53B 乃至 1T 参数的 **Kimi K2**（`arXiv:2507.20534` §2.1 & Appendix E）时，观测到注意力分数峰值 $S_{\max}^h = \frac{1}{\sqrt{d}}\max_{i,j} (\mathbf{q}_i^h \cdot \mathbf{k}_j^h)$ 迅速飙破 $1000$ 触发梯度尖峰与发散：
- **为什么 Muon 比 AdamW 更容易引爆注意力 Logits？** 一方面，Muon 产出的满有效秩更新与已有权重奇异向量对 $u_i v_i^\top$ 发生正向对齐累加的概率显著高于低秩更新的 AdamW，更容易推高 $\mathbf{W}_q, \mathbf{W}_k$ 的谱范数；另一方面，注意力分数是双线性型 $(\mathbf{x}_i \mathbf{W}_q)(\mathbf{x}_j \mathbf{W}_k)^\top$，**乘积 $\mathbf{W}_q \mathbf{W}_k^\top$ 将单矩阵谱范数增长直接平方级放大**！
- **为什么 Logit Soft-Cap 与 QK-Norm 在 MLA 下双双失灵？** ① Gemma-2 式 `tanh` Soft-Cap 仅在点积之后截断输出，阻挡不了截断前点积本身无界膨胀导致的梯度饱和失真；② 传统 **QK-Norm** 需要在每个时间步对显式投影出的向量 $\mathbf{k}_j^h$ 做 RMSNorm，但在**多头潜在注意力（MLA）**推理阶段，为节省 KV Cache 仅缓存低秩潜向量 $\mathbf{c}_j^{KV}$，参数矩阵 $\mathbf{W}_{kc}^h$ 已通过矩阵吸收提前融合进查询侧，**推理时根本不物化显式 Key 向量，逐 Token 的非线性 QK-Norm 会彻底击穿 MLA 的矩阵吸收加速！**
- **MuonClip 的按头差异化事后裁剪（Per-head Post-update QK-Clip）**：Kimi K2 直接复用了 FlashAttention 前向计算 Softmax 时顺带统计好的各头批内最大分数 $S_{\max}^h$，在 **Muon 权重更新完成之后（不改动当前步前向/反向计算图，零推理算子侵入！）** 对超标头（$S_{\max}^h > \tau$，Kimi K2 取 $\tau = 100$）单独计算缩放因子 $\gamma_h = \tau / S_{\max}^h$：
  1. **标准 MHA / GQA**：对第 $h$ 头的 $\mathbf{W}_q^h, \mathbf{W}_k^h$ 各乘 $\sqrt{\gamma_h}$，使二次型分数 $\mathbf{q}^h \cdot \mathbf{k}^h$ 精确缩小 $\sqrt{\gamma_h} \times \sqrt{\gamma_h} = \gamma_h$ 倍回归 $\tau$；
  2. **MLA 解耦精细手术（Algorithm 1）**：MLA 的单头注意力分数由**头专属压缩内容内积** $\mathbf{q}^{C,h} \cdot \mathbf{k}^{C,h}$ 与**解耦 RoPE 位置内积** $\mathbf{q}^{R,h} \cdot \mathbf{k}^R$ 相加而成，其中旋转键 $\mathbf{k}^R$ 是**跨所有注意力头共享**的！若动了生成 $\mathbf{k}^R$ 的权重，就会误伤同层其余未爆炸的健康头。因此 MuonClip 执行绝妙的不对称缩放：
     $$\mathbf{W}_{qc}^h \leftarrow \sqrt{\gamma_h}\,\mathbf{W}_{qc}^h, \qquad \mathbf{W}_{kc}^h \leftarrow \sqrt{\gamma_h}\,\mathbf{W}_{kc}^h, \qquad \mathbf{W}_{qr}^h \leftarrow \gamma_h\,\mathbf{W}_{qr}^h, \qquad \mathbf{W}_{kr}\text{（共享 }\mathbf{k}^R\text{）保持不变！}$$
     如此一来，内容项 $(\sqrt{\gamma_h}\mathbf{q}^{C,h})\cdot(\sqrt{\gamma_h}\mathbf{k}^{C,h}) = \gamma_h (\mathbf{q}^{C,h}\cdot\mathbf{k}^{C,h})$ 与旋转项 $(\gamma_h \mathbf{q}^{R,h})\cdot \mathbf{k}^R = \gamma_h (\mathbf{q}^{R,h}\cdot \mathbf{k}^R)$ **同步精确缩放 $\gamma_h$ 倍**，既严丝合缝地将第 $h$ 头峰值压回 $\tau$，又对其他头实现 $0$ 串扰！在 Kimi K2 的 15.5T Token 全程零 Loss Spike 预训练中，仅前 $70{,}000$ 步有 $12.7\%$ 的头触发过 QK-Clip，训练进入稳态后所有头 $S_{\max}^h$ 自然回落至 $100$ 以下，QK-Clip **自动静默退场（Self-deactivation）**。

---

### 3. 分布式系统设计：Distributed Muon 如何兼容 ZeRO-1 与多维并行？

在千卡集群中，标准 ZeRO-1 AdamW 将 `FP32` 主权重与一阶、二阶矩沿数据并行（DP）域切分为 $1/\text{DP}$ 分片，因为逐元素除法无需跨卡看邻居。而 Muon 的 `Newton-Schulz` 矩阵乘强依赖完整的 2D 矩阵——若退回无分片优化器，单卡显存将瞬间爆炸。

Moonlight（`arXiv:2502.16982` §2.3 Algorithm 1）设计的 **Distributed Muon** 以极小通信增量解决了这一矛盾：
1. **五步分片-聚合流水线**：① **梯度归约切分**：对完整梯度执行标准 `FP32 Reduce-Scatter`（通信量 $4\text{ B/param}$），每张卡仅拿到属于自己那 $1/\text{DP}$ 参数分片的精确梯度 $\mathbf{g}$；② **本地动量更新**：在本地 $1/\text{DP}$ 分片动量缓冲区 $\mathbf{m}$ 上原地累加 $\mathbf{g}' = \mu \mathbf{m} + \mathbf{g}$；③ **按需 `BF16` 矩阵拼装（DP Gather）**：按整张参数矩阵归属将不同矩阵轮流分配给不同 DP Rank 负责（或仅聚拢当前卡负责更新的那批完整矩阵），将各卡持有的动量分片转成 `BF16` 执行跨 DP 收集拼成完整 2D 矩阵 $\mathbf{G}$（仅需 **$2\text{ B/param}$**）；④ **完整矩阵正交化与分片更新**：在本地 `BF16` Tensor Core 上跑 5 步 `Newton-Schulz` 得到 $\mathbf{U}$，截取（或直接在所属整矩阵上应用）本地主权重分片完成衰减与更新；⑤ **参数广播同步**：执行标准 `FP32/BF16 All-Gather` 同步最新模型权重供下一轮前向使用。
2. **全景优化器状态、通信与适用边界对比表**：

| 对比维度 | ZeRO-1 Distributed AdamW | Distributed Muon / MuonClip（2D 隐藏层） | 核心工程收益与架构权衡 |
| :--- | :--- | :--- | :--- |
| **更新几何本质** | 逐元素对角方差缩放（低有效秩） | 5 步五次 NS 半正交化（谱范数约束，满有效秩） | 唤醒长尾奇异方向，Scaling Law 实测约 $\sim 2\times$ 计算效率（特定规模区间） |
| **每参数优化器状态显存** | `(4 Master + 4 m + 4 v) / DP` = **$12/\text{DP}$ B** | `(4 Master + 4 m) / DP` = **$8/\text{DP}$ B** | 省去二阶矩缓冲区 $\mathbf{v}$，**纯优化器动量状态立减 $50\%$** |
| **DP 通信字节数（上界）** | `4 (RS) + 4 (AG)` = **$8\text{ B/param}$** | `4 (RS) + 2 (BF16 Gather) + 4 (AG)` = **$10\text{ B/param}$** | 通信比值严格落在 **$(1, 1.25]$**（多 DP/PP 重叠下实测端到端延迟开销 $<1\%\sim 3\%$） |
| **TP 张量并行耦合** | 逐元素独立，零额外 TP 通信 | 若权重沿 TP 切分，需额外一次轻量 `BF16 TP-Gather` | 大规模 MoE（如 EP 替代大 TP）或异步通信重叠可隐藏 |
| **注意力数值防爆机制** | 隐式低秩更新较温和，常配 QK-Norm | **MLA 感知按头 QK-Clip**（$\sqrt{\gamma_h}, \sqrt{\gamma_h}, \gamma_h$, 共享 $\mathbf{k}^R$ 免动） | 零前向图改动、兼容 MLA 矩阵吸收，稳态后自动静默退场 |

```
MuonClip 单步混合更新与分布式数据流（以 MLA + ZeRO-1 DP 为例）：

  前向 FlashAttention 顺带记录每头峰值分数 S_max^h ──────────────────────────────┐
                                                                               ▼
  反向梯度 G ──► [2D 隐藏层矩阵] ──► FP32 Reduce-Scatter ──► 本地 1/DP 动量更新 m_t
                 │                                              │
                 │ (Embedding / LM Head / 1D Norm / Bias)       ▼ BF16 DP-Gather (+2B/param)
                 ▼                                       5 步五次 Newton-Schulz (a,b,c)
            辅助 AdamW 分组更新                                  │
                                                                ▼ 乘 0.2*sqrt(max(A,B)) + 解耦 WD
                                                         主权重更新 W_t ──► 若 S_max^h > tau (如 100):
                                                                           W_qc, W_kc *= sqrt(tau/S_max^h)
                                                                           W_qr       *= (tau/S_max^h)
                                                                           共享 k^R 权重保持不变！
```

---

### 4. 可运行 Python 3 标准库仿真：Newton-Schulz 奇异谱拉平、RMS 缩放与 MLA QK-Clip 验证

以下代码仅使用 Python 3 标准库（`math`, `typing`），从零实现 `KellerJordan/Muon` 五次 Newton-Schulz 迭代、验证奇异值熵跃迁、不同长宽比矩阵的 $0.2\sqrt{\max(A,B)}$ 形状无关 RMS 对齐、Kimi K2 在共享 $\mathbf{k}^R$ 下的 MLA 逐头 QK-Clip 精确截断，以及 ZeRO-1 内存与通信账本：

```python
import math
from typing import List, Tuple

Matrix = List[List[float]]


def mat_transpose(m: Matrix) -> Matrix:
    return [[m[r][c] for r in range(len(m))] for c in range(len(m[0]))]


def mat_mul(a: Matrix, b: Matrix) -> Matrix:
    rows, inner, cols = len(a), len(b), len(b[0])
    return [
        [sum(a[i][k] * b[k][j] for k in range(inner)) for j in range(cols)]
        for i in range(rows)
    ]


def mat_add(a: Matrix, b: Matrix, scale_a: float = 1.0, scale_b: float = 1.0) -> Matrix:
    return [
        [scale_a * a[i][j] + scale_b * b[i][j] for j in range(len(a[0]))]
        for i in range(len(a))
    ]


def frobenius_norm(m: Matrix) -> float:
    return math.sqrt(sum(v * v for row in m for v in row))


def matrix_rms(m: Matrix) -> float:
    n_elem = len(m) * len(m[0])
    return math.sqrt(sum(v * v for row in m for v in row) / n_elem)


def zeropower_via_newtonschulz5(g: Matrix, steps: int = 5) -> Matrix:
    """KellerJordan/Muon quintic Newton-Schulz iteration: (a, b, c) = (3.4445, -4.7750, 2.0315)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    tall = len(g) > len(g[0])
    x = mat_transpose(g) if tall else [row[:] for row in g]
    norm = frobenius_norm(x) + 1e-7
    x = [[v / norm for v in row] for row in x]
    for _ in range(steps):
        xt = mat_transpose(x)
        gram = mat_mul(x, xt)  # A = X @ X^T (smaller dimension m x m)
        gram2 = mat_mul(gram, gram)
        b_mat = mat_add(gram, gram2, scale_a=b, scale_b=c)  # B = b*A + c*A^2
        x = mat_add(x, mat_mul(b_mat, x), scale_a=a, scale_b=1.0)  # X = a*X + B @ X
    return mat_transpose(x) if tall else x


def quintic_singular_map(sigma_init: float, steps: int = 5) -> float:
    a, b, c = 3.4445, -4.7750, 2.0315
    s = sigma_init
    for _ in range(steps):
        s = a * s + b * (s ** 3) + c * (s ** 5)
    return s


def svd_entropy_from_singular_values(sigmas: List[float]) -> float:
    """Moonlight Sec 3.4: normalized spectral entropy H(sigma) in [0, 1]."""
    sq = [s * s for s in sigmas if s > 0.0]
    total = sum(sq)
    probs = [v / total for v in sq]
    return -sum(p * math.log(p) for p in probs) / math.log(len(sigmas))


def mla_head_max_logit(
    c_q: List[List[float]],
    c_kv: List[List[float]],
    w_qc: Matrix,
    w_kc: Matrix,
    w_qr: Matrix,
    k_r_shared: List[List[float]],
) -> float:
    """Compute MLA single-head max pre-softmax score S_max^h = max_{i,j} (q_i^C k_j^C + q_i^R k_j^R) / sqrt(d)."""
    q_c = mat_mul(c_q, w_qc)
    k_c = mat_mul(c_kv, w_kc)
    q_r = mat_mul(c_q, w_qr)
    d_head = len(q_c[0]) + len(q_r[0])
    scale = 1.0 / math.sqrt(d_head)
    scores = []
    for i in range(len(c_q)):
        for j in range(len(c_kv)):
            dot_c = sum(q_c[i][d] * k_c[j][d] for d in range(len(q_c[0])))
            dot_r = sum(q_r[i][d] * k_r_shared[j][d] for d in range(len(q_r[0])))
            scores.append((dot_c + dot_r) * scale)
    return max(scores)


def apply_mla_qk_clip(
    w_qc: Matrix, w_kc: Matrix, w_qr: Matrix, s_max_h: float, tau: float
) -> Tuple[Matrix, Matrix, Matrix, float]:
    """Kimi K2 Algorithm 1: clip W_qc, W_kc by sqrt(gamma) and W_qr by gamma; leave shared k^R untouched."""
    if s_max_h <= tau:
        return w_qc, w_kc, w_qr, 1.0
    gamma = tau / s_max_h
    rt_gamma = math.sqrt(gamma)
    w_qc_new = [[v * rt_gamma for v in row] for row in w_qc]
    w_kc_new = [[v * rt_gamma for v in row] for row in w_kc]
    w_qr_new = [[v * gamma for v in row] for row in w_qr]
    return w_qc_new, w_kc_new, w_qr_new, gamma


# 1) Verify 5-step quintic Newton-Schulz pushes tiny & dominant singular values into [0.65, 1.25]
init_sigmas = [0.02, 0.08, 0.25, 0.60, 0.95]
mapped_sigmas = [quintic_singular_map(s, steps=5) for s in init_sigmas]
assert all(0.65 <= s <= 1.25 for s in mapped_sigmas)
h_before = svd_entropy_from_singular_values(init_sigmas)
h_after = svd_entropy_from_singular_values(mapped_sigmas)
assert h_before < 0.55 and h_after > 0.97

# 2) Verify Lemma 1 (exact semi-orthogonal RMS = sqrt(1/max(A,B))) & Moonlight 0.2*sqrt(max(A,B)) RMS alignment
shapes = [(96, 16), (16, 128)]  # Tall matrix (A=96 > B=16) and wide matrix (A=16 < B=128)
unscaled_rms_list = []
scaled_rms_list = []
for idx, (rows, cols) in enumerate(shapes):
    g_mat = [
        [
            (2.0 if (r % 16) == (c % 16) else 0.0) + 0.35 * math.sin((r + 1) * (c + 3) + idx)
            for c in range(cols)
        ]
        for r in range(rows)
    ]
    o_mat = zeropower_via_newtonschulz5(g_mat, steps=5)
    raw_rms = matrix_rms(o_mat)
    ideal_ortho_rms = math.sqrt(1.0 / max(rows, cols))
    scaled_update = [[0.2 * math.sqrt(max(rows, cols)) * v for v in row] for row in o_mat]
    scaled_rms = matrix_rms(scaled_update)
    unscaled_rms_list.append(raw_rms)
    scaled_rms_list.append(scaled_rms)
    # Raw NS5 RMS tracks sqrt(1/max(A,B)) within quintic S'~[0.7,1.2] factor; 0.2*sqrt(max(A,B)) stabilizes RMS ~0.16-0.21
    assert 0.70 * ideal_ortho_rms <= raw_rms <= 1.15 * ideal_ortho_rms
    assert 0.14 <= scaled_rms <= 0.23
assert abs(scaled_rms_list[0] - scaled_rms_list[1]) < 0.025

# 3) Verify Kimi K2 MLA per-head QK-Clip exact rescaling without cross-head interference
c_q_tok = [[1.8, -1.2, 1.5, 0.9], [-1.4, 2.1, 0.8, -1.6]]
c_kv_tok = [[2.0, -1.5, 1.7, 1.1], [1.2, 1.9, -1.3, -1.4]]
k_r_shared_tok = [[3.2, -2.8], [-2.5, 3.6]]  # Shared rotary key across all heads!
# Head 0 explodes (S_max > tau=100), Head 1 is healthy (S_max < tau=100)
w_qc_h0 = [[4.5, -3.2, 2.8, 3.9], [-3.8, 4.1, -2.5, 3.0], [3.6, 2.9, 4.2, -3.1], [2.7, -3.5, 3.3, 4.0]]
w_kc_h0 = [[4.2, -3.0, 3.1, 3.7], [-3.5, 4.4, -2.8, 2.9], [3.8, 2.6, 4.0, -3.3], [2.9, -3.2, 3.5, 3.8]]
w_qr_h0 = [[5.5, -4.8], [-4.2, 5.1], [4.9, 4.6], [-3.8, 5.2]]

w_qc_h1 = [[0.6, -0.4, 0.5, 0.3], [-0.5, 0.7, -0.3, 0.4], [0.4, 0.5, 0.6, -0.4], [0.3, -0.5, 0.4, 0.6]]
w_kc_h1 = [[0.5, -0.3, 0.4, 0.5], [-0.4, 0.6, -0.4, 0.3], [0.5, 0.4, 0.5, -0.5], [0.4, -0.4, 0.5, 0.5]]
w_qr_h1 = [[0.7, -0.5], [-0.4, 0.6], [0.5, 0.4], [-0.3, 0.5]]

tau_thresh = 100.0
s0_before = mla_head_max_logit(c_q_tok, c_kv_tok, w_qc_h0, w_kc_h0, w_qr_h0, k_r_shared_tok)
s1_before = mla_head_max_logit(c_q_tok, c_kv_tok, w_qc_h1, w_kc_h1, w_qr_h1, k_r_shared_tok)
assert s0_before > 180.0 and s1_before < tau_thresh

w_qc_h0_c, w_kc_h0_c, w_qr_h0_c, gamma_0 = apply_mla_qk_clip(w_qc_h0, w_kc_h0, w_qr_h0, s0_before, tau_thresh)
w_qc_h1_c, w_kc_h1_c, w_qr_h1_c, gamma_1 = apply_mla_qk_clip(w_qc_h1, w_kc_h1, w_qr_h1, s1_before, tau_thresh)

s0_after = mla_head_max_logit(c_q_tok, c_kv_tok, w_qc_h0_c, w_kc_h0_c, w_qr_h0_c, k_r_shared_tok)
s1_after = mla_head_max_logit(c_q_tok, c_kv_tok, w_qc_h1_c, w_kc_h1_c, w_qr_h1_c, k_r_shared_tok)
# Head 0 max logit is brought down to exact tau=100.0; Head 1 (sharing k_r_shared!) is 100% untouched!
assert abs(s0_after - tau_thresh) < 1e-9 and abs(s1_after - s1_before) < 1e-12 and gamma_1 == 1.0

# 4) Verify Distributed Muon vs ZeRO-1 AdamW optimizer memory & DP communication bytes per parameter
dp_degree = 8
adamw_opt_bytes_per_param = (4.0 + 4.0 + 4.0) / dp_degree  # fp32 master + fp32 m + fp32 v
muon_opt_bytes_per_param = (4.0 + 4.0) / dp_degree         # fp32 master + single fp32 momentum
comm_adamw = 4.0 + 4.0                                     # fp32 RS(grad) + fp32 AG(param) = 8 B/param
comm_muon = 4.0 + 2.0 + 4.0                                # + bf16 DP-gather(local shard momentum) = 10 B/param
comm_ratio = comm_muon / comm_adamw
assert muon_opt_bytes_per_param < adamw_opt_bytes_per_param and abs(comm_ratio - 1.25) < 1e-9

print(f"NS-5 singular map: {[round(x, 2) for x in init_sigmas]} -> {[round(x, 3) for x in mapped_sigmas]} "
      f"(SVD entropy {h_before:.3f} -> {h_after:.3f})")
print(f"Shape-invariant RMS after 0.2*sqrt(max(A,B)): [96,16]={scaled_rms_list[0]:.4f} (raw {unscaled_rms_list[0]:.4f}), "
      f"[16,128]={scaled_rms_list[1]:.4f} (raw {unscaled_rms_list[1]:.4f})")
print(f"MLA QK-Clip (tau={tau_thresh:.0f}): Head0 {s0_before:.2f} -> {s0_after:.2f} (gamma={gamma_0:.4f}), "
      f"Head1 {s1_before:.2f} -> {s1_after:.2f} (shared k^R intact)")
print(f"ZeRO-1 (DP={dp_degree}) state/param: AdamW={adamw_opt_bytes_per_param:.2f}B vs Muon={muon_opt_bytes_per_param:.2f}B "
      f"(1 buffer vs 2), comm upper-bound={comm_ratio:.2f}x")
print("All Newton-Schulz, RMS scaling, MLA QK-Clip, and Distributed Muon checks passed.")
```

```text
NS-5 singular map: [0.02, 0.08, 0.25, 0.6, 0.95] -> [0.682, 0.952, 0.715, 0.723, 0.753] (SVD entropy 0.490 -> 0.980)
Shape-invariant RMS after 0.2*sqrt(max(A,B)): [96,16]=0.1520 (raw 0.0776), [16,128]=0.1501 (raw 0.0663)
MLA QK-Clip (tau=100): Head0 418.80 -> 100.00 (gamma=0.2388), Head1 10.09 -> 10.09 (shared k^R intact)
ZeRO-1 (DP=8) state/param: AdamW=1.50B vs Muon=1.00B (1 buffer vs 2), comm upper-bound=1.25x
All Newton-Schulz, RMS scaling, MLA QK-Clip, and Distributed Muon checks passed.
```

---

## 延伸 / 追问

**追问 1：如果手头有一个用 AdamW 预训练好的开源 Base 模型（如 Qwen2.5 或 Llama-3），在监督微调（SFT）阶段直接切换成 Muon 优化器能获得像预训练那样的显著收益吗？为什么？**
1. **预训练-微调优化器失配现象（Pretraining-Finetuning Optimizer Mismatch）**：Moonlight 论文（`arXiv:2502.16982` §3.5 Table 6 & Table 7）通过交叉消融实验证实——**只有“Muon 预训练 + Muon SFT”的同源组合能取得全面领先**；若底座由 AdamW 预训练，SFT 强行换用 Muon 不仅没有显著优势，在部分数学推理指标（如 Qwen2.5-7B GSM8K：$89.8 \to 85.8$）上甚至略逊于继续用 AdamW 微调；反之，Muon 预训练底座在 SFT 换回 AdamW 也会损失部分优势。
2. **几何机理与工程选型准则**：AdamW 预训练塑造的权重矩阵处于低有效秩、少数主奇异值占优的局部盆地；SFT 数据量小、学习率低，突然切入满秩等步长的半正交更新会打破原有的奇异谱平衡并扰动次要奇异方向上的预训练记忆。因此工程上：**从头预训练（From-scratch Pretraining）或超大规模持续预训练强烈推荐 MuonClip，而对第三方 AdamW 开源底座做常规轻量 SFT / LoRA 微调时，继续沿用 AdamW 仍是更稳妥的默认基线**。

**追问 2：在小 Batch Size 训练或高梯度噪声场景下，Muon 为什么可能表现退化？Muon 与二阶/全矩阵预处理优化器 Shampoo、SOAP 有什么本质联系？**
1. **小批量噪声放大风险**：Muon 的一阶动量 $\mathbf{M}_t$ 平均的是有限 Batch 内的随机梯度；当全局 Batch Size 过小时，梯度矩阵末尾的微小奇异方向主要由 mini-batch 采样噪声主导而非真实曲率信号——此时 Newton-Schulz 强行把所有奇异值拉平到 $\sim 1$，相当于**把尾部随机噪声方向放大到了与真实主梯度方向同等的幅度**！因此 Muon 依赖足够大的令牌批大小（Large Token Batch Size）与较高动量系数（$\mu = 0.95$）先滤除采样方差。
2. **与 Shampoo / SOAP 的谱系关系**：不带历史累加时的瞬时 Shampoo 更新 $(\mathbf{G}\mathbf{G}^\top)^{-1/4} \mathbf{G} (\mathbf{G}^\top \mathbf{G})^{-1/4}$ 恰好在代数上退化为正交极因子 $\mathbf{U}\mathbf{V}^\top$（即无动量版 Muon）！区别在于 Shampoo 跨步累加左右 Gram 矩阵并求昂贵的 $-1/4$ 次方根，SOAP（`arXiv:2409.11321`）则在 Shampoo 缓慢旋转的特征基下运行对角 Adam；而 Muon 彻底省去二阶统计矩阵存储与特征分解，仅对动量做 5 步 `BF16` 多项式正交化，以 $O(1)$ 单动量状态抓住了全矩阵预处理最核心的谱白化收益。

**追问 3：在 MoE（混合专家）架构（如 Moonlight 16B-A3B、Kimi K2 1T-A32B）中，将 Muon 用于路由门控（Router）与细粒度专家权重时有哪些特殊工程细节？**
1. **专家并行（EP）天然规避 TP 切分通信**：在现代大规模 MoE 训练中，路由专家通常采用 `EP` 整卡驻留而非细粒度 `TP` 切分，每个专家的 `up_proj / gate_proj / down_proj` 在本卡上本就是完整的 2D 矩阵，无需跨卡 `TP-Gather` 即可直接原地运行 Newton-Schulz，与 Muon 的矩阵完整性诉求天然契合。
2. **Router 与小维度矩阵的尺度保护**：Moonlight §3.4 发现 Muon 在 MoE Router 权重上带来的奇异值熵提升幅度居所有模块之首，有助于缓解专家坍缩并探索更均衡的路由子空间；同时必须严格启用 $0.2\sqrt{\max(A, B)}$ 缩放（或将细粒度专家/头参数按正确 2D 线性映射视角组织），防止因局部形状差异导致更新步长失控。

---

## 常见误区

- **误区一：“Muon 可以作为通用优化器直接一把梭替换模型里所有参数的 AdamW，从而彻底省掉整套训练框架里的 AdamW 代码。”**
  事实：**绝对不行！** 对 Embedding 词表（离散行索引而非稠密欧氏线性算子）、LM Output Head 以及 1D 的 RMSNorm 缩放系数与 Bias 强行做半正交化会严重破坏词频分布与通道独立缩放语义导致训练崩溃。所有生产级实现（`KellerJordan/Muon` 的 `MuonWithAuxAdam`、Moonlight 与 Kimi K2）全部采用 **“隐藏层 2D 矩阵走 Muon + 词表/输出头/1D 参数走 AdamW”的双轨混合架构**。
- **误区二：“Muon 里的 5 步五次 Newton-Schulz 迭代是为了高精度逼近精确 SVD 的 $\mathbf{U}\mathbf{V}^\top$（让所有奇异值严格等于 $1.000$），迭代步数开到 10~20 步收敛越准模型效果就越好。”**
  事实：**恰恰相反！** Muon 选用的五次系数 $(3.4445, -4.7750, 2.0315)$ 故意牺牲了渐近精确性（映射不动点甚至不在 $1$ 处单调收敛，奇异值最终散落在约 $[0.65, 1.25]$ 区间），为的是在短短 5 步内最大化零点斜率 $a=3.4445$ 拉起微小奇异值；Moonlight 实测将步数从 $N=5$ 翻倍至 $N=10$ 虽能得到更精确的正交阵，但模型下游性能毫无增益，纯属白白浪费两倍矩阵乘算力。
- **误区三：“Kimi K2 提出的 QK-Clip 就是在注意力层前向计算时，把超过阈值 $\tau$ 的 Logits 截断（或者给 Q、K 向量加一层 RMSNorm），跟 Gemma 的 Soft-Cap 差不多。”**
  事实：**完全混淆了前向激活截断与优化器事后权重缩放！** QK-Clip **丝毫不修改当前训练步的前向 Softmax 输入与反向梯度**，也绝不在推理路径插入类似 QK-Norm 的逐 Token 归一化算子（否则会破坏 MLA 的 Key 矩阵吸收）；它仅借用前向已算出的标量统计量 $S_{\max}^h$，在优化器完成一步权重更新**之后**按比例缩小超标头的投影权重（MLA 下对 $\mathbf{W}_{qc}^h, \mathbf{W}_{kc}^h$ 乘 $\sqrt{\gamma_h}$、对 $\mathbf{W}_{qr}^h$ 乘 $\gamma_h$、不动共享 $\mathbf{k}^R$），在训练进入稳态后便自动零干预退场。

---

## 参考

- 选题线索：[ombharatiya/AI-Engineer-Interview-Questions (`01-ml-and-dl-foundations/questions.md` Q54)](https://github.com/ombharatiya/AI-Engineer-Interview-Questions/blob/701826e26d3ba15d480e7691a9d60d208c79557d/01-ml-and-dl-foundations/questions.md)（固定 commit `701826e`）与 [wanshuiyin/ARIS-in-AI-Offer (`docs/tutorials/optimizer_lr_schedule_tutorial_en.md`)](https://github.com/wanshuiyin/ARIS-in-AI-Offer/blob/cc0fa537e29a02ed6063a0855c62b61d19bcdd55/docs/tutorials/optimizer_lr_schedule_tutorial_en.md)（固定 commit `cc0fa53`），结合原论文与官方优化器源码核实。
- Jordan et al., [Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/)（2024 技术博客）及官方仓库 [KellerJordan/Muon (`muon.py`)](https://github.com/KellerJordan/Muon/blob/f98f1cacc0263b04290753e32be8d498c1efc806/muon.py)（固定 commit `f98f1ca`）：五次 Newton-Schulz 系数 $(3.4445, -4.7750, 2.0315)$、`BF16` 矩阵乘实现与 `MuonWithAuxAdam` 参数分组规范。
- Liu et al. (Moonshot AI), [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)（`arXiv:2502.16982v1` §2.2–§2.3, §3.4–§3.5 & Appendix A）及官方仓库 [MoonshotAI/Moonlight (`examples/toy_train.py`)](https://github.com/MoonshotAI/Moonlight/blob/c2ad5b20c605086526a179d36901bfc41b52b44b/examples/toy_train.py)（固定 commit `c2ad5b2`）：解耦权重衰减、引理 1 更新 RMS 证明、$0.2\sqrt{\max(A,B)}$ 对齐公式、ZeRO-1 `Distributed Muon` 通信分析及预训练-SFT 交叉消融。
- Kimi Team (Moonshot AI), [Kimi K2: Open Agentic Intelligence](https://arxiv.org/abs/2507.20534)（`arXiv:2507.20534v1` §2.1, Algorithm 1 & Appendix D–E）及官方仓库 [MoonshotAI/Kimi-K2](https://github.com/MoonshotAI/Kimi-K2/tree/1b4022bbb7187cf4011a8bdf0b4cd10e2daa26c4)（固定 commit `1b4022b`）：Muon 诱发注意力双线性谱范数爆炸机理、MLA 解耦逐头事后 `QK-Clip`（$\tau=100$）算法与自退场特性。
- Bernstein & Newhouse, [Old Optimizer, New Norm: An Anthology](https://arxiv.org/abs/2409.20325)（`arXiv:2409.20325`）与 Vyas et al., [SOAP: Improving and Stabilizing Shampoo using Adam](https://arxiv.org/abs/2409.11321)（`arXiv:2409.11321`）：算子诱导范数最速下降与全矩阵预处理理论联系。

来源访问与示例核验日期：**2026-11-30**。仅执行标准库下五次 Newton-Schulz 多项式奇异谱映射与奇异值熵计算、不同长宽比矩阵的 $0.2\sqrt{\max(A,B)}$ 更新 RMS 对齐、MLA 共享旋转键下的逐头事后 QK-Clip 数值不变量以及 ZeRO-1 分片内存/通信比值的确定性验证，未在多节点 GPU 集群上运行万亿参数预训练实机压测。
