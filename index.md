# 📚 AI 题典 · 目录

> 按**分类 + 序号**排列，点击题目标题即可跳转到对应题解。

**题目总数：247** ｜ 索引来源：[`index.json`](index.json)

## 按能力路径浏览

> 题目按技术分类归档；能力路径用于 Developer 与 PM 的跨分类学习，不改变既有题目 ID 或链接。

| 层级 | 能力 | 说明 |
| :---: | :--- | :--- |
| **L0** | **AI-native 基础判断** | 判断 AI 适用边界、任务价值与人与系统的责任边界。 |
| **L1** | **模型与知识基础** | 理解模型能力、Prompt/Context、模型选择、推理与成本边界。 |
| **L2** | **AI 应用构建** | 构建 Agent、RAG、Tool Calling/MCP、Memory、Workflow 与人工接管。 |
| **L3** | **生产化与治理** | 覆盖 Evaluation、Observability、Reliability、Security、Privacy 与 Cost。 |
| **L4** | **产品交付与业务闭环** | 完成需求发现、优先级、体验设计、指标、实验、合规与落地。 |

### Developer 路径（入口 → 目标）

| 层级 | 能力 | 入口 | 目标 |
| :---: | :--- | :--- | :--- |
| **L0** | AI-native 基础判断 | [Agent vs workflow](questions/agent-0008-agent-vs-workflow.md) | [为什么不能只调大模型 API](questions/agent-0035-why-not-just-call-llm-api.md) |
| **L1** | 模型与知识基础 | [Prompt vs context engineering](questions/agent-0019-prompt-vs-context-engineering.md) | [工具调用与 JSON 输出](questions/agent-0021-structured-json-output.md) |
| **L2** | AI 应用构建 | [RAG pipeline 全流程](questions/rag-0023-rag-pipeline-full-flow.md) | [Skill / token 优化](questions/agent-0001-skill-token-optimization.md) |
| **L3** | 生产化与治理 | [AI 应用监控](questions/engineering-0006-ai-app-monitoring.md) | [人手动接管与权限边界](questions/agent-0042-human-handoff-when-user-unavailable.md) |

### PM 路径（入口 → 目标）

| 层级 | 能力 | 入口 | 目标 |
| :---: | :--- | :--- | :--- |
| **L0** | AI 场景判断 | [AI 场景优先级](questions/product-0001-ai-scenario-prioritization.md) | [AI 需求拆解](questions/product-0002-ai-prd-requirements.md) |
| **L1** | 模型与知识基础 | [模型选型与能力边界](questions/llm-0002-open-source-vs-closed-source-models.md) | [Prompt / Context engineering](questions/agent-0019-prompt-vs-context-engineering.md) |
| **L2** | AI 应用构建 | [RAG pipeline 全流程](questions/rag-0023-rag-pipeline-full-flow.md) | [Function Calling 工具链](questions/agent-0004-function-calling-design.md) |
| **L3** | 生产化与治理 | [AI 产品指标](questions/product-0003-ai-product-metrics.md) | [失败恢复体验](questions/product-0004-ai-ux-failure-recovery.md) |
| **L4** | 产品交付与业务闭环 | [上线评测闭环](questions/product-0006-ai-product-iteration-loop.md) | [AI 需求拆解](questions/product-0002-ai-prd-requirements.md) |

**共同入口**：[`agent-0008`](questions/agent-0008-agent-vs-workflow.md) / [`agent-0035`](questions/agent-0035-why-not-just-call-llm-api.md) / [`agent-0019`](questions/agent-0019-prompt-vs-context-engineering.md) / [`product-0001`](questions/product-0001-ai-scenario-prioritization.md) / [`product-0003`](questions/product-0003-ai-product-metrics.md)，用来建立 AI 适用边界和业务落地的共同起点。

**Agent 内容映射**：[`agent-0008`](questions/agent-0008-agent-vs-workflow.md)、[`agent-0035`](questions/agent-0035-why-not-just-call-llm-api.md)、[`agent-0019`](questions/agent-0019-prompt-vs-context-engineering.md)、[`agent-0021`](questions/agent-0021-structured-json-output.md) 作为 L0/L1/L2 的串联入口；[`agent-0042`](questions/agent-0042-human-handoff-when-user-unavailable.md)、[`agent-0051`](questions/agent-0051-agent-virtual-identity-vs-user-identity.md)、[`agent-0054`](questions/agent-0054-self-improving-agent-trust-root-boundary.md) 聚焦 L3 与权责边界治理。

## 分类总览

| 分类 | 数量 | 快速跳转 |
| :--- | :---: | :--- |
| 🧠 大模型基础与原理 | 52 | [查看 ↓](#-大模型基础与原理) |
| 🤖 Agent 架构与编排 | 72 | [查看 ↓](#-agent-架构与编排) |
| 🔍 检索增强生成 | 54 | [查看 ↓](#-检索增强生成) |
| ⚙️ 工程化、部署、性能、成本 | 54 | [查看 ↓](#-工程化部署性能成本) |
| 📦 AI 产品与落地 | 15 | [查看 ↓](#-ai-产品与落地) |

---

## 🧠 大模型基础与原理

<sub>分类 ID：`llm` ｜ 共 52 题</sub>

| # | 题目 | 难度 |
| :---: | :--- | :---: |
| 1 | [什么是 LoRA 微调，LoRA 的核心思想是什么](questions/llm-0001-lora-fine-tuning.md) | 🟡 进阶 |
| 2 | [你怎么看开源模型和闭源模型？开源模型有哪些优势？](questions/llm-0002-open-source-vs-closed-source-models.md) | 🟢 入门 |
| 3 | [Chat Template 中 reasoning_content 应该保留、剥离还是压缩？](questions/llm-0003-chat-template-reasoning-content-retention.md) | 🔴 困难 |
| 4 | [多轮 Agent 后训练中，最终成败如何归因到中间工具调用决策？](questions/llm-0004-agent-rl-credit-assignment.md) | 🔴 困难 |
| 5 | [Agent 训练中如何判断 SFT 已经足够，应该切换到 RL？](questions/llm-0005-agent-training-sft-to-rl-switch.md) | 🔴 困难 |
| 6 | [什么是 Speculative Decoding？它如何在不改变输出分布的前提下加速 LLM 推理？](questions/llm-0006-speculative-decoding.md) | 🔴 困难 |
| 7 | [Token、字符与词有什么区别，BPE 如何影响多语言产品的上下文和成本预算？](questions/llm-0007-tokenization-bpe-budget.md) | 🟡 进阶 |
| 8 | [自回归模型怎样逐 Token 生成回答，训练、推理和对话内学习分别改变了什么？](questions/llm-0008-next-token-training-inference.md) | 🟡 进阶 |
| 9 | [Base 模型如何通过 Chat Template 与 SFT 变成对话模型，模板不匹配会怎样？](questions/llm-0009-base-chat-template-sft.md) | 🟡 进阶 |
| 10 | [Self-Attention 如何建立 Token 关系，因果掩码与 encoder、decoder 的用途有什么关系？](questions/llm-0010-causal-attention-architecture.md) | 🟡 进阶 |
| 11 | [模型规模、训练数据和计算预算怎样共同影响能力，如何判断所谓涌现而不迷信参数量？](questions/llm-0011-scaling-data-emergence.md) | 🟡 进阶 |
| 12 | [Greedy、Temperature、Top-k、Top-p 与 Beam Search 怎样改变解码，如何按任务选择？](questions/llm-0012-decoding-sampling-beam.md) | 🟡 进阶 |
| 13 | [Few-shot、Chain-of-Thought、Self-Consistency 与 Think Tool 分别何时有用，怎样验证额外推理值得？](questions/llm-0013-in-context-reasoning-strategies.md) | 🟡 进阶 |
| 14 | [需求应通过 Prompt、RAG、微调还是预训练解决，如何用错误归因选择最小可行方案？](questions/llm-0014-prompt-rag-finetuning-choice.md) | 🟡 进阶 |
| 15 | [知识蒸馏如何把教师模型能力迁移给学生，与量化、普通微调有何不同？](questions/llm-0015-knowledge-distillation-tradeoffs.md) | 🟡 进阶 |
| 16 | [部署量化模型时怎样估算内存与吞吐，为什么 MoE 的激活参数量不能直接当显存需求？](questions/llm-0016-quantization-local-memory-budget.md) | 🟡 进阶 |
| 17 | [多模态模型如何消费图片，怎样按识别任务选择分辨率并控制视觉 Token 成本？](questions/llm-0017-vision-input-resolution-budget.md) | 🟡 进阶 |
| 18 | [KV Cache 缓存的到底是什么，为什么能加速自回归推理，却会带来内存压力？](questions/llm-0018-kv-cache-prefill-decode.md) | 🟡 进阶 |
| 19 | [文生图与参考图生图怎样选择，如何保持角色一致性并决定是否增加 Prompt 改写层？](questions/llm-0019-image-generation-identity-control.md) | 🟡 进阶 |
| 20 | [用强弱模型筛选合成训练题时，如何控制难度并证明数据有效而非筛选器偏好？](questions/llm-0020-synthetic-data-difficulty-verification.md) | 🔴 困难 |
| 21 | [DPO 如何直接学习回答偏好，与 PPO 式 RLHF 的训练流程和适用边界有何不同？](questions/llm-0021-dpo-vs-ppo-preference-optimization.md) | 🟡 进阶 |
| 22 | [约束解码（Constrained Decoding）是如何用有限状态机与下推自动机在解码期实现 100% 语法合法的，XGrammar 与 Outlines 如何消除词表掩码扫描开销？](questions/llm-0031-constrained-decoding-fsm-pda-xgrammar.md) | 🔴 困难 |
| 23 | [掩码扩散语言模型（Masked Diffusion LLM）是如何通过双向迭代去噪并行生成文本的，Block Diffusion 与 Fast-dLLM 如何解决 KV Cache 复用与并行解码联合分布失配？](questions/llm-0032-diffusion-llm-masked-block-kv-cache.md) | 🔴 困难 |
| 24 | [超长上下文序列并行（Sequence Parallelism）中，Ring Attention 与 DeepSpeed-Ulysses 是如何切分注意力计算的，为什么需要 Zigzag 负载均衡与 2D 混合并行（USP）？](questions/llm-0033-ring-attention-ulysses-sequence-parallelism.md) | 🔴 困难 |
| 25 | [多头潜在注意力（MLA, Multi-head Latent Attention）是如何通过低秩联合压缩、解耦 RoPE 与矩阵吸收（Matrix Absorption）大幅削减 KV Cache 并重塑推理算术强度的？](questions/llm-0034-mla-multi-head-latent-attention-rope-absorption.md) | 🔴 困难 |
| 26 | [大模型训练后量化（PTQ）中，GPTQ、AWQ 与 SmoothQuant 是如何分别通过 Hessian 二阶误差补偿、显著激活通道保护与跨层离群值平滑迁移解决精度崩塌的？](questions/llm-0035-ptq-gptq-awq-smoothquant.md) | 🔴 困难 |
| 27 | [选择性状态空间模型（Mamba / Mamba-2）是如何通过输入依赖离散化、硬件感知并行扫描与结构化状态空间对偶（SSD）突破线性时间建模瓶颈的，为什么工业界偏爱 Attention-SSM 混合架构？](questions/llm-0036-mamba-selective-ssm-ssd-hybrid.md) | 🔴 困难 |
| 28 | [多 Token 预测（MTP）、Medusa 与 EAGLE（1/2/3）是如何通过特征层自回归、训练时测试与树状注意力（Tree Attention）突破自投机解码瓶颈的？](questions/llm-0037-mtp-medusa-eagle-tree-speculative.md) | 🔴 困难 |
| 29 | [KV Cache 极低比特量化（KIVI 与 KVQuant）是如何通过键值非对称分组、流式残差窗口、Pre-RoPE 量化与稠密-稀疏离群值隔离实现 2-bit 无损长上下文推理的？](questions/llm-0038-kv-cache-quantization-kivi-kvquant.md) | 🔴 困难 |
| 30 | [KV Cache 稀疏驱逐与结构化预算分配（StreamingLLM、H2O、SnapKV 与 PyramidKV）是如何通过注意力汇聚点保护、重要词元识别与层级金字塔预算突破长上下文内存瓶颈的？](questions/llm-0039-kv-cache-eviction-streamingllm-h2o-snapkv-pyramidkv.md) | 🔴 困难 |
| 31 | [LoRA 进阶演进（DoRA、PiSSA、rsLoRA 与 LoRA+）是如何通过权重幅度-方向解耦、主奇异值分解初始化、秩稳定缩放与非对称学习率突破参数高效微调瓶颈的？](questions/llm-0040-dora-pissa-rslora-loraplus-peft.md) | 🔴 困难 |
| 32 | [偏好对齐进阶演进（SimPO、ORPO、IPO 与 KTO）是如何通过无参考长度归一化、单阶段优势比惩罚、二次有界目标与前景理论非配对损失突破 DPO 瓶颈的？](questions/llm-0041-simpo-orpo-kto-ipo-preference-optimization.md) | 🔴 困难 |
| 33 | [大模型无训练权重合并（Task Arithmetic、TIES-Merging、DARE 与 SLERP）是如何通过任务向量算术、符号冲突消解、随机稀疏重缩放与超球面测地线插值实现多能力融合的？](questions/llm-0042-model-merging-task-arithmetic-ties-dare-slerp.md) | 🔴 困难 |
| 34 | [大模型训练后剪枝与稀疏化（SparseGPT、Wanda、2:4 半结构化稀疏与 ShortGPT）是如何通过逆海森误差补偿、激活感知重要性与层影响力评估突破压缩瓶颈的？](questions/llm-0043-pruning-sparsegpt-wanda-2to4-shortgpt.md) | 🔴 困难 |
| 35 | [差分注意力（Differential Transformer V1/V2）与门控注意力（Gated Attention）是如何通过双 Softmax 噪声相减、同 GQA 组交错配对与 SDPA 输出稀疏门控消除注意力沉没及激活离群值的？](questions/llm-0044-differential-transformer-gated-attention.md) | 🔴 困难 |
| 36 | [原生稀疏注意力（DeepSeek NSA）与块混合注意力（Moonshot MoBA）是如何通过层级块压缩选择、GQA 组内共享路由与 Online Softmax 合并实现可训练长上下文加速的？](questions/llm-0045-native-sparse-attention-nsa-moba.md) | 🔴 困难 |
| 37 | [条件记忆（DeepSeek Engram）与流形约束超连接（mHC）是如何通过确定性多头哈希查表、U 型稀疏容量分配与 Birkhoff 双随机流形投影重塑大模型稀疏与残差拓扑的？](questions/llm-0046-engram-conditional-memory-mhc.md) | 🔴 困难 |
| 38 | [分块预填充（Chunked Prefill / Sarathi-Serve）与自动前缀缓存（vLLM APC vs SGLang RadixAttention）是如何通过统一 Token 预算调度、链式块哈希与基数树前缀复用消除推理停顿并降低首字延迟的？](questions/llm-0047-chunked-prefill-prefix-caching-radix-attention.md) | 🔴 困难 |
| 39 | [超低比特微缩放浮点（FP8、MXFP4 与 NVFP4）是如何通过分块缩放、高精累加、二维权重一致性、随机 Hadamard 旋转与随机舍入打通大模型训练与推理的？](questions/llm-0048-fp8-nvfp4-mxfp4-microscaling-training-inference.md) | 🔴 困难 |
| 40 | [流水线并行进阶演进（GPipe、1F1B、Zero Bubble 与 DualPipe）是如何通过微批次交错、反向输入-权重梯度解耦、原地优化器回滚与双向计算通信全重叠消除训练气泡的？](questions/llm-0049-pipeline-parallelism-1f1b-zero-bubble-dualpipe.md) | 🔴 困难 |
| 41 | [矩阵正交化优化器（Muon 与 MuonClip）是如何通过五次 Newton-Schulz 迭代、形状无关 RMS 缩放、MLA 解耦 QK-Clip 与 ZeRO-1 分布式聚合突破 AdamW 预训练瓶颈的？](questions/llm-0050-muon-newton-schulz-muonclip-optimizer.md) | 🔴 困难 |
| 42 | [门控增量法则（Gated DeltaNet 与 Kimi Delta Attention）是如何通过广义 Householder 状态更新、WY 分块并行变换与 3:1 混合全局注意力突破线性复杂度精确检索瓶颈的？](questions/llm-0051-gated-deltanet-wy-chunkwise-kimi-linear.md) | 🔴 困难 |
| 43 | [过程奖励模型（PRM vs ORM）与测试时扩展（DVTS、Implicit PRM / PRIME 与 PURE 最小形式信用分配）是如何协同突破长链推理验证、多样性坍缩与奖励黑客瓶颈的？](questions/llm-0052-prm-test-time-scaling-dvts-pure-prime.md) | 🔴 困难 |
| 44 | [超大词表融合交叉熵（Liger-Kernel 与 Cut Cross-Entropy）、零填充序列打包（BFD Packing 与 cu_seqlens）与梯度累积损失归一化是如何协同消除大模型训练显存峰值、跨样本泄漏与梯度偏置的？](questions/llm-0053-large-vocab-fused-ce-sequence-packing-ga.md) | 🔴 困难 |
| 45 | [原生多模态视觉语言架构（SigLIP 2、原生动态分辨率、交错式 M-RoPE、DeepStack 与内容自适应路由 ViR）是如何协同突破固定网格形变、频谱失衡与视觉词元爆炸瓶颈的？](questions/llm-0054-vlm-siglip2-interleaved-mrope-deepstack-vir.md) | 🔴 困难 |
| 46 | [大模型在线策略蒸馏（MiniLLM、GKD 与 On-Policy Distillation）是如何通过学生自采样对齐、逆向 KL 寻峰与逐词元稠密优势突破离线蒸馏曝光偏差与稀疏 RL 算力瓶颈的？](questions/llm-0055-on-policy-distillation-minillm-gkd-opd.md) | 🔴 困难 |
| 47 | [大模型强化学习策略优化演进（GSPO、CISPO、SAPO、DPPO 与 KL 正则梯度等价性）是如何消除词元级比率崩塌、反射分叉词元截断与泰勒梯度偏置的？](questions/llm-0056-rl-policy-optimization-gspo-cispo-sapo-kl.md) | 🔴 困难 |
| 48 | [奖励模型过度优化定律与防奖励黑客演进（Goodhart 尺度律、ODIN 长度解耦、WARM 权重平均与生成式奖励模型 GenRM / DeepSeek-GRM）是如何协同突破代理目标坍缩、冗长刷分与推理验证瓶颈的？](questions/llm-0057-reward-modeling-overoptimization-odin-warm-genrm.md) | 🔴 困难 |
| 49 | [大规模预训练数据工程演进（FineWeb / DCLM 抽取去重悖论、DoReMi / Data Mixing Laws 域配比优化与受限数据多轮尺度律）是如何协同突破脏语料稀释、最坏域劫持与独特词元枯竭瓶颈的？](questions/llm-0058-pretraining-data-dedup-dclm-doremi-constrained-scaling.md) | 🔴 困难 |
| 50 | [隐空间连续思维链与循环深度推理模型（Coconut 连续思维叠加、Huginn / Ouro 循环语言模型与 Mixture-of-Recursions 动态递归路由）是如何突破词元空间冗余、参数-深度强绑定与逐圈 KV 膨胀瓶颈的？](questions/llm-0059-latent-reasoning-coconut-looped-mor.md) | 🔴 困难 |
| 51 | [大模型机制可解释性演进（特征叠加与探针选择性、TopK / JumpReLU 稀疏自编码器及跨层转码器 CLT 因果归因图）是如何突破多义神经元纠缠、L1 激活收缩与黑盒行为伪装瓶颈的？](questions/llm-0060-mechanistic-interpretability-sae-clt-attribution.md) | 🔴 困难 |
| 52 | [大模型知识编辑与机器遗忘演进（ROME / MEMIT / AlphaEdit 零空间投影、NPO / SimNPO / RMU 与对抗审计）是如何突破参数漂移、梯度上升坍缩与“伪遗忘”复活瓶颈的？](questions/llm-0061-knowledge-editing-machine-unlearning-alphaedit-npo.md) | 🔴 困难 |

<div align="right"><a href="#-ai-题典--目录">↑ 返回顶部</a></div>

## 🤖 Agent 架构与编排

<sub>分类 ID：`agent` ｜ 共 72 题</sub>

| # | 题目 | 难度 |
| :---: | :--- | :---: |
| 1 | [如何设计 Skill 来降低 Token 消耗](questions/agent-0001-skill-token-optimization.md) | 🟡 进阶 |
| 2 | [一个完整的 Agent 智能体架构一般包括哪些部分](questions/agent-0002-agent-architecture-components.md) | 🟡 进阶 |
| 3 | [你对 Agent 了解多少，如何理解与定义 AI Agent](questions/agent-0003-define-ai-agent.md) | 🟢 入门 |
| 4 | [Function Calling 是怎么设计的](questions/agent-0004-function-calling-design.md) | 🟡 进阶 |
| 5 | [工具调用的安全控制是怎么实现的](questions/agent-0005-tool-calling-security.md) | 🟡 进阶 |
| 6 | [Agent 如何处理 token 限制并把短期/长期记忆注入提示词](questions/agent-0006-memory-token-limit-injection.md) | 🟡 进阶 |
| 7 | [LLM 用 MCP 调用内部系统接口的完整生命周期，大模型能直接调接口吗](questions/agent-0007-mcp-call-lifecycle.md) | 🟡 进阶 |
| 8 | [Agent 与 Workflow automation 的区别是什么](questions/agent-0008-agent-vs-workflow.md) | 🟢 入门 |
| 9 | [Agent 与 RPA 有什么差别](questions/agent-0009-agent-vs-rpa.md) | 🟢 入门 |
| 10 | [为什么 Agent 比普通 chatbot 更复杂](questions/agent-0010-agent-vs-chatbot-complexity.md) | 🟢 入门 |
| 11 | [Agent 的 long-term memory 与 short-term memory 如何设计](questions/agent-0011-long-short-term-memory.md) | 🟡 进阶 |
| 12 | [Agent 为什么容易 hallucination](questions/agent-0012-agent-hallucination-causes.md) | 🟡 进阶 |
| 13 | [如何让 Agent 自动拆分任务](questions/agent-0013-task-decomposition.md) | 🟡 进阶 |
| 14 | [如何设计 Agent 的 tool registry](questions/agent-0014-tool-registry-design.md) | 🟡 进阶 |
| 15 | [Agent 如何避免无限循环调用工具](questions/agent-0015-avoid-infinite-tool-loop.md) | 🟡 进阶 |
| 16 | [Agent 如何实现 checkpoint / resume](questions/agent-0016-checkpoint-resume.md) | 🟡 进阶 |
| 17 | [Prompt 注入攻击如何防御](questions/agent-0017-prompt-injection-defense.md) | 🟡 进阶 |
| 18 | [有哪些 RAG/Agent 评测维度](questions/agent-0018-rag-agent-eval-dimensions.md) | 🟡 进阶 |
| 19 | [Prompt Engineering 和 Context Engineering 有什么区别](questions/agent-0019-prompt-vs-context-engineering.md) | 🟡 进阶 |
| 20 | [Agent 的记忆类型有哪些？上下文超过模型最大长度怎么解决](questions/agent-0020-memory-types-context-overflow.md) | 🟡 进阶 |
| 21 | [如何确保 Agent 返回标准 JSON？如果模型输出多余说明文字，后端如何提取？](questions/agent-0021-structured-json-output.md) | 🟡 进阶 |
| 22 | [Prompt 和 MCP 为什么要抽象？换模型是否需要重调提示词？](questions/agent-0022-prompt-mcp-abstraction.md) | 🟡 进阶 |
| 23 | [超长上下文怎么处理？记忆模块怎么设计](questions/agent-0023-long-context-memory-module.md) | 🟡 进阶 |
| 24 | [MCP 和 Function Calling 的区别与优势是什么](questions/agent-0024-mcp-vs-function-calling.md) | 🟡 进阶 |
| 25 | [ReAct 模式的工作原理是什么](questions/agent-0025-react-pattern-working-principle.md) | 🟡 进阶 |
| 26 | [常见的 Multi-Agent 协作模式有哪些](questions/agent-0026-multi-agent-collaboration-patterns.md) | 🟡 进阶 |
| 27 | [单 Agent 遇瓶颈时，为什么需要 Multi-Agent](questions/agent-0027-why-multi-agent.md) | 🟡 进阶 |
| 28 | [如何设计 Agent 长期记忆的写回策略、衰减策略与冲突消解](questions/agent-0028-long-term-memory-writeback-decay-conflict.md) | 🔴 困难 |
| 29 | [Agent 设计里，你觉得最重要的部分是什么](questions/agent-0029-most-important-part-of-agent-design.md) | 🟡 进阶 |
| 30 | [MCP、A2A、普通 Function Calling 三者有什么本质区别？工程里怎么选？](questions/agent-0030-mcp-a2a-function-calling.md) | 🟡 进阶 |
| 31 | [上下文工程有哪些需要注意的点](questions/agent-0031-context-engineering-key-points.md) | 🟡 进阶 |
| 32 | [怎么做并行 Tool Calling，既提升吞吐又保证一致性和可回放性](questions/agent-0032-parallel-tool-calling.md) | 🔴 困难 |
| 33 | [Agent 工程师需要具备哪些技能和能力](questions/agent-0033-agent-engineer-skills.md) | 🟡 进阶 |
| 34 | [两个 Skill 内容不同但 description 相似导致 Agent 加载错 Skill，怎么解决](questions/agent-0034-skill-description-collision.md) | 🟡 进阶 |
| 35 | [LLM 应用开发为什么不能仅调用大模型 API，会遇到哪些问题](questions/agent-0035-why-not-just-call-llm-api.md) | 🟡 进阶 |
| 36 | [你怎么理解最近比较火的 loop 工程和 graph 工程](questions/agent-0036-loop-vs-graph-engineering.md) | 🟡 进阶 |
| 37 | [如何做一个多人对话的 Agent：识别每个人的发言并编排回复](questions/agent-0037-multi-user-conversation-orchestration.md) | 🟡 进阶 |
| 38 | [Agent 节省 Token 成本，有哪些思路和方法](questions/agent-0038-reduce-agent-token-cost.md) | 🟡 进阶 |
| 39 | [ReAct 轨迹变长后，如何在不丢关键状态的前提下降低上下文成本](questions/agent-0039-react-trajectory-context-cost.md) | 🔴 困难 |
| 40 | [当“模型即 Agent”越来越强，Harness 工程为什么仍然重要](questions/agent-0040-model-as-agent-harness-engineering.md) | 🟡 进阶 |
| 41 | [如何为 Agent 工具调用设计动态风险评估，而不是只按工具名分级](questions/agent-0041-dynamic-tool-risk-assessment.md) | 🔴 困难 |
| 42 | [Agent 需要人工接管但用户不在线或指令模糊时，系统该怎么设计](questions/agent-0042-human-handoff-when-user-unavailable.md) | 🟡 进阶 |
| 43 | [如何设计既不破坏 KV Cache、又能避免重复工具调用的上下文压缩策略](questions/agent-0043-kv-cache-friendly-context-compression.md) | 🔴 困难 |
| 44 | [Agent 状态栏如何设计，才能增强轨迹管理而不引入新的错误来源？](questions/agent-0044-agent-status-bar-design.md) | 🟡 进阶 |
| 45 | [多人长期维护系统提示词时，如何防止 Prompt 熵增？](questions/agent-0045-system-prompt-entropy-control.md) | 🟡 进阶 |
| 46 | [Skills 渐进式披露依赖模型“知道自己不知道”，这个元认知问题怎么解决](questions/agent-0046-skill-progressive-disclosure-metacognition.md) | 🔴 困难 |
| 47 | [频繁变化的工具集如何布局上下文，才能最大化 Prompt Cache 命中率](questions/agent-0047-tool-context-layout-for-prompt-cache.md) | 🔴 困难 |
| 48 | [用户记忆出现冲突时，Agent 应该覆盖、合并还是追问？](questions/agent-0048-user-memory-conflict-resolution.md) | 🟡 进阶 |
| 49 | [MCP 未来要支持流式输出、双向通信和有状态会话，该怎么扩展？](questions/agent-0049-mcp-streaming-bidirectional-stateful-sessions.md) | 🔴 困难 |
| 50 | [MCP 生态里多个工具功能重叠时，Agent 如何选择正确工具？](questions/agent-0050-overlapping-mcp-tool-selection.md) | 🟡 进阶 |
| 51 | [Agent 对外办事时，应使用虚拟身份还是用户本人身份？](questions/agent-0051-agent-virtual-identity-vs-user-identity.md) | 🔴 困难 |
| 52 | [异步事件堆积时，如何把工具结果、用户消息和系统提醒组织给模型？](questions/agent-0052-async-event-presentation-to-model.md) | 🟡 进阶 |
| 53 | [Agent 自举生成新 Agent 时，如何防止能力退化和错误累积？](questions/agent-0053-agent-bootstrapping-degradation-control.md) | 🔴 困难 |
| 54 | [Agent 能自我更新工具和验证器时，如何隔离不能被它修改的信任根？](questions/agent-0054-self-improving-agent-trust-root-boundary.md) | 🔴 困难 |
| 55 | [Agent 运行中收到用户插话时，如何区分续问、转向和信息注入，并决定哪一层继续运行？](questions/agent-0055-turn-loop-input-semantics.md) | 🔴 困难 |
| 56 | [工具返回大量结构化数据时，如何分离程序值、模型文本和 UI 展示，并支持按需读取？](questions/agent-0056-tool-result-value-projections.md) | 🟡 进阶 |
| 57 | [Code Mode 用模型生成的程序编排工具时，何时能减少往返，如何控制执行预算和权限？](questions/agent-0057-code-mode-tool-orchestration.md) | 🔴 困难 |
| 58 | [工具发现与注册动态变化时，怎样保证一次采样看到的工具菜单和实际分发能力一致？](questions/agent-0058-tool-catalog-sampling-snapshot.md) | 🔴 困难 |
| 59 | [上下文压缩后仍溢出时，如何证明重试取得了进展，并区分 UI 占用率与下一次请求预算？](questions/agent-0059-compaction-progress-proof.md) | 🔴 困难 |
| 60 | [MCP 客户端怎样做懒连接、重连和能力刷新，避免旧连接事件破坏新状态？](questions/agent-0060-mcp-connection-recovery.md) | 🟡 进阶 |
| 61 | [父 Agent 如何持久管理子 Agent 的关系、隔离、取消与结果回收，避免孤儿任务？](questions/agent-0061-subagent-supervision-durable-graph.md) | 🔴 困难 |
| 62 | [自动续跑 Agent 能否修改自己的目标与预算，如何用输入来源而非文本声明判断授权？](questions/agent-0062-goal-budget-origin-authorization.md) | 🔴 困难 |
| 63 | [长任务跨多个上下文窗口时，Initializer 与执行 Agent 如何交接并防止过早宣布完成？](questions/agent-0063-long-task-initializer-handoff.md) | 🟡 进阶 |
| 64 | [ACE、MCE 与 Meta-Harness 的优化对象有何不同，怎样设计一个可验证的上下文优化实验？](questions/agent-0064-automated-context-optimization.md) | 🔴 困难 |
| 65 | [如何把 Agent 工作流设计变成搜索问题，ADAS 与 AFlow 的探索、评估和停止条件如何不同？](questions/agent-0065-workflow-search-aflow-adas.md) | 🔴 困难 |
| 66 | [递归改进与进化搜索怎样优化 Harness，为什么保留多样候选可能优于只保留当前最高分？](questions/agent-0066-recursive-harness-evolution.md) | 🔴 困难 |
| 67 | [类操作系统与时序图谱 Agent 记忆架构（MemGPT / Letta、Mem0 与 Zep / Graphiti）是如何通过虚拟上下文分页、双阶段增量巩固与双时态边失效突破被动 RAG 瓶颈的？](questions/agent-0071-agent-memory-os-memgpt-mem0-graphiti.md) | 🔴 困难 |
| 68 | [解耦式与编译型 Agent 规划架构（ReWOO、LLMCompiler 与 Plan-and-Act）是如何通过证据占位符、流式 DAG 指令调度与接地合成计划突破 ReAct 串行冗余与长程失焦瓶颈的？](questions/agent-0072-rewoo-llmcompiler-plan-and-act-dag.md) | 🔴 困难 |
| 69 | [代码智能体架构演进（SWE-agent ACI 防错接口、Aider RepoMap 个性化 PageRank 与 Agentless 分层定位验证管线）是如何协同突破百万行仓库迷航、编辑级联崩塌与多步漂移瓶颈的？](questions/agent-0073-coding-agent-aci-repomap-agentless.md) | 🔴 困难 |
| 70 | [Agent 间接提示注入防御演进（Spotlighting 连续来源标记、Instruction Hierarchy / Meta-SecAlign 权重级层级对齐与 CaMeL 能力控制数据流沙箱）是如何协同突破“指令-数据混淆”、防御微调捷径坍缩与 Dual-LLM 数据流劫持瓶颈的？](questions/agent-0074-indirect-prompt-injection-spotlighting-secalign-camel.md) | 🔴 困难 |
| 71 | [多智能体协作尺度律、失效分类学与自动化轨迹根因归因（Agent Scaling Laws、MAST 14 类失效、Who&When 感受野对偶与 AgentRx 契约化诊断）是如何打破“堆砌 Agent 即提效”迷思并定位首个不可恢复关键故障步的？](questions/agent-0075-multi-agent-scaling-mast-agentrx-attribution.md) | 🔴 困难 |
| 72 | [多轮工具与环境交互 Agentic RL 算法演进（GiGPO 锚点状态双层归因、RAGEN / RAGEN-2 模板坍缩与信噪比过滤及 ToolRL 细粒度奖励整形）是如何协同突破轨迹级信用稀释、高熵伪多样性坍缩与工具过思考瓶颈的？](questions/agent-0076-agentic-rl-gigpo-ragen-collapse-toolrl.md) | 🔴 困难 |

<div align="right"><a href="#-ai-题典--目录">↑ 返回顶部</a></div>

## 🔍 检索增强生成

<sub>分类 ID：`rag` ｜ 共 54 题</sub>

| # | 题目 | 难度 |
| :---: | :--- | :---: |
| 1 | [RAG 里 Chunk 是怎么切的：固定、语义还是自适应](questions/rag-0001-chunking-strategies.md) | 🟡 进阶 |
| 2 | [为什么引入父子索引（Parent-Child Index）](questions/rag-0002-parent-child-index.md) | 🟡 进阶 |
| 3 | [为什么在检索阶段引入 BM25](questions/rag-0003-bm25-in-retrieval.md) | 🟡 进阶 |
| 4 | [Rerank 后的 topK 截断是怎么做的](questions/rag-0004-rerank-topk-truncation.md) | 🟡 进阶 |
| 5 | [RAG 系统如何评测](questions/rag-0005-rag-evaluation.md) | 🟡 进阶 |
| 6 | [评测数据集一般包括哪些内容](questions/rag-0006-eval-dataset-contents.md) | 🟢 入门 |
| 7 | [如果要提升检索相关度，你会怎么做](questions/rag-0007-improve-relevance.md) | 🟡 进阶 |
| 8 | [向量化之前为什么要对长文档切片？不切片会怎样](questions/rag-0008-why-chunk-long-docs.md) | 🟡 进阶 |
| 9 | [切片时设置重叠区域的作用是什么？比例通常怎么确定](questions/rag-0009-chunk-overlap-purpose.md) | 🟡 进阶 |
| 10 | [稠密向量和稀疏向量有什么区别？分别适合哪些搜索需求](questions/rag-0010-dense-vs-sparse-vectors.md) | 🟡 进阶 |
| 11 | [向量库检索的 Top-K 设置过大，会对生成质量产生哪些负面影响](questions/rag-0011-topk-too-large-impact.md) | 🟡 进阶 |
| 12 | [为什么初筛召回后还要加 Rerank 模型？它能解决向量搜索的哪些局限](questions/rag-0012-why-rerank-after-recall.md) | 🟡 进阶 |
| 13 | [文档发生局部更新时，如何通过增量索引避免全量重新向量化](questions/rag-0013-incremental-indexing.md) | 🟡 进阶 |
| 14 | [生成阶段如何在 Prompt 中设定边界条件，防止没检索到内容时模型产生幻觉](questions/rag-0014-prompt-boundary-anti-hallucination.md) | 🟡 进阶 |
| 15 | [HyDE 的原理是什么？处理模糊提问有什么优势](questions/rag-0015-hyde-principle.md) | 🟡 进阶 |
| 16 | [超长上下文模型出现后，传统 RAG 架构的必要性是否降低](questions/rag-0016-long-context-vs-rag.md) | 🟡 进阶 |
| 17 | [RAG 检索到针对同一故障的两份冲突手册，如何识别冲突并优先选时效性更高的信息](questions/rag-0017-conflicting-docs-resolution.md) | 🔴 困难 |
| 18 | [搭建 RAG 系统时，长文本的 chunking 策略如何设计，如何防止上下文截断](questions/rag-0018-chunking-anti-truncation.md) | 🟡 进阶 |
| 19 | [如果遇到简单专有名词匹配问题，知识库多路召回架构如何设计](questions/rag-0019-multi-route-recall.md) | 🟡 进阶 |
| 20 | [有医疗/法律等专业领域知识，要做智能助手，RAG 链路会怎么搭建](questions/rag-0020-domain-rag-pipeline.md) | 🔴 困难 |
| 21 | [Agentic RAG 项目的数据来源与质量保障怎么做](questions/rag-0021-agentic-rag-data-quality.md) | 🟡 进阶 |
| 22 | [搜索触发条件如何设计？如何优化检索质量](questions/rag-0022-search-trigger-and-quality.md) | 🟡 进阶 |
| 23 | [RAG pipeline 的完整流程是什么](questions/rag-0023-rag-pipeline-full-flow.md) | 🟢 入门 |
| 24 | [如何设计一个 100M 文档规模的 RAG 系统](questions/rag-0024-100m-doc-rag-design.md) | 🔴 困难 |
| 25 | [RAG 中 Chunk size 如何选择](questions/rag-0025-chunk-size-selection.md) | 🟡 进阶 |
| 26 | [Embedding model 如何选择](questions/rag-0026-embedding-model-selection.md) | 🟡 进阶 |
| 27 | [如何评估 RAG 检索质量](questions/rag-0027-evaluate-retrieval-quality.md) | 🟡 进阶 |
| 28 | [RAG 中 metadata filtering 的作用是什么](questions/rag-0028-metadata-filtering.md) | 🟡 进阶 |
| 29 | [如何降低 RAG 的端到端延迟](questions/rag-0029-reduce-rag-latency.md) | 🟡 进阶 |
| 30 | [评价指标、测试集、ground truth 如何定义](questions/rag-0030-metrics-testset-groundtruth.md) | 🟡 进阶 |
| 31 | [GraphRAG 系统整体流程是怎样的？从用户提问到最终生成答案，哪些模块是你独立负责的？](questions/rag-0031-graphrag-overall-flow.md) | 🔴 困难 |
| 32 | [GraphRAG 相比传统 RAG 的核心优势是什么？怎么保证召回准确率？](questions/rag-0032-graphrag-advantages.md) | 🟡 进阶 |
| 33 | [RAG 输出错误，怎么判断是检索错了还是生成错了？有做过归因实验吗？](questions/rag-0033-retrieval-vs-generation-attribution.md) | 🟡 进阶 |
| 34 | [Chunk 划分策略对 RAG 效果影响大吗？用过哪些优化方式](questions/rag-0034-chunk-strategy-impact.md) | 🟡 进阶 |
| 35 | [如果不用图数据库，能实现真正的 GraphRAG 吗？为什么？](questions/rag-0035-graphrag-without-graphdb.md) | 🔴 困难 |
| 36 | [RAG 你们怎么优化的：chunk size / overlap 怎么设，要不要加 rerank](questions/rag-0036-rag-optimization-practices.md) | 🟡 进阶 |
| 37 | [Deep Research 是什么？还算不算 RAG](questions/rag-0037-deep-research-vs-rag.md) | 🟡 进阶 |
| 38 | [上下文感知检索会放大原文错误时，如何在检索阶段加入信息质量信号](questions/rag-0038-contextual-retrieval-information-quality.md) | 🔴 困难 |
| 39 | [多模态图表转文字后丢失空间关系，RAG 应如何保留视觉结构](questions/rag-0039-multimodal-rag-spatial-structure.md) | 🟡 进阶 |
| 40 | [RAPTOR 和 GraphRAG 分别适合回答什么类型的问题？](questions/rag-0040-raptor-vs-graphrag-query-types.md) | 🟡 进阶 |
| 41 | [文件系统式知识库相比向量数据库 RAG，有哪些优势和边界？](questions/rag-0041-filesystem-knowledge-base-vs-vector-rag.md) | 🟡 进阶 |
| 42 | [精确缓存与语义答案缓存如何选，怎样避免相似问题误命中和知识更新后的旧答案？](questions/rag-0042-semantic-cache-invalidation.md) | 🟡 进阶 |
| 43 | [向量检索的距离度量和 FLAT、IVF、HNSW 索引怎样选择，如何验证 Recall 与延迟取舍？](questions/rag-0043-ann-index-metric-selection.md) | 🟡 进阶 |
| 44 | [如何让 Milvus 知识库从建表到更新删除都保持可查询、可追溯与幂等？](questions/rag-0044-milvus-data-lifecycle.md) | 🟡 进阶 |
| 45 | [俄罗斯套娃嵌入（Matryoshka Embeddings, MRL）与二值量化（Binary Quantization）是如何协同实现百倍检索内存压缩与两阶段漏斗加速的？](questions/rag-0048-matryoshka-binary-quantization-funnel.md) | 🟡 进阶 |
| 46 | [学习型稀疏检索（SPLADE / SPLADE-v3）与混合检索分数融合（RRF、DBSF 与 TM2C2）是如何通过 MLM 对数饱和扩展、FLOPS 倒排正则与跨路分布对齐突破词法-语义检索边界的？](questions/rag-0049-splade-learned-sparse-hybrid-fusion-rrf-dbsf.md) | 🔴 困难 |
| 47 | [延迟分块（Late Chunking）与上下文增强检索（Contextual Retrieval）是如何分别通过注意力后区间池化与离线语境生成解决切片失语症的，跨窗拼接、Span Pooling 与入库成本该如何权衡？](questions/rag-0050-late-chunking-contextual-retrieval-span-pooling.md) | 🔴 困难 |
| 48 | [视觉文档晚期交互检索（ColPali 与 ColQwen）是如何通过页面图像块投影跳过 OCR 流水线的，层次 Token Pooling 与 MUVERA 定维编码如何解决多向量存储膨胀？](questions/rag-0051-colpali-visual-document-retrieval-muvera-pooling.md) | 🔴 困难 |
| 49 | [纠错与强化学习驱动的 Agentic RAG（CRAG、Search-R1 与 ZeroSearch）是如何通过三态置信路由、检索词元掩码与噪声课程模拟突破静态流水线瓶颈的？](questions/rag-0052-crag-search-r1-zerosearch-agentic-rag.md) | 🔴 困难 |
| 50 | [轻量与神经启发图谱检索（LightRAG、HippoRAG 1/2 与 DRIFT Search）是如何通过双层键值索引、海马体个性化 PageRank 与局全局混合树突破重型 GraphRAG 瓶颈的？](questions/rag-0053-lightrag-hipporag-ppr-drift-graph-rag.md) | 🔴 困难 |
| 51 | [正样本感知难负例挖掘（NV-Retriever 与 Qwen3-Embedding）与大模型重排序架构（Pointwise Yes/No 校准、RankGPT 滑窗与 FIRST 单词元解码）是如何协同突破假负例污染与精排延迟瓶颈的？](questions/rag-0054-hard-negative-mining-llm-rerankers-first.md) | 🔴 困难 |
| 52 | [十亿级向量索引进阶演进（DiskANN / Vamana SSD 图索引、谓词无关过滤搜索 ACORN 与 RaBitQ 无偏旋转量化）是如何协同突破内存墙、负相关断连与无界压缩瓶颈的？](questions/rag-0055-diskann-acorn-rabitq-vector-index.md) | 🔴 困难 |
| 53 | [大模型双向表征改造与语料感知嵌入架构（LLM2Vec、NV-Embed、GritLM 与 CDE）是如何突破单向因果盲区、池化稀释、训存瓶颈与领域 IDF 漂移的？](questions/rag-0056-llm2vec-nv-embed-gritlm-cde-embedding.md) | 🔴 困难 |
| 54 | [RAG 上下文压缩与投机草拟验证架构（LongLLMLingua 对比困惑度、LLMLingua-2 双向词元分类、xRAG 单 Token 模态融合与 Speculative RAG 并行草拟校验）是如何协同突破长提示词预填充延迟、中间迷失与多源证据推理瓶颈的？](questions/rag-0057-context-compression-llmlingua2-xrag-speculative-rag.md) | 🔴 困难 |

<div align="right"><a href="#-ai-题典--目录">↑ 返回顶部</a></div>

## ⚙️ 工程化、部署、性能、成本

<sub>分类 ID：`engineering` ｜ 共 54 题</sub>

| # | 题目 | 难度 |
| :---: | :--- | :---: |
| 1 | [多 Agent 协作并发操作业务实体时，用 Redis 分布式锁如何避免主从切换导致锁丢失](questions/engineering-0001-redis-distributed-lock-failover.md) | 🔴 困难 |
| 2 | [专家级 Agent 主动操作底层命令或行为时，架构上如何保证指令幂等与分布式事务回滚](questions/engineering-0002-idempotency-distributed-transaction.md) | 🔴 困难 |
| 3 | [讲一下分布式令牌桶限流](questions/engineering-0003-distributed-token-bucket.md) | 🟡 进阶 |
| 4 | [滑动窗口算法是怎么实现的？](questions/engineering-0004-sliding-window-rate-limit.md) | 🟡 进阶 |
| 5 | [滑动窗口和令牌桶相比有什么区别？](questions/engineering-0005-sliding-window-vs-token-bucket.md) | 🟡 进阶 |
| 6 | [AI 应用项目里的监控怎么设计](questions/engineering-0006-ai-app-monitoring.md) | 🟡 进阶 |
| 7 | [字段提取任务里如何评估标注数据质量、合格标准与数据混合策略](questions/engineering-0007-annotation-quality-eval.md) | 🟡 进阶 |
| 8 | [双十一/双十二订单查询有上千万 QPS，从系统设计和大促筹备角度怎么支撑峰值流量](questions/engineering-0008-peak-qps-system-design.md) | 🔴 困难 |
| 9 | [异步 Agent 的事件队列优先级，应该由规则还是 LLM 判断？](questions/engineering-0009-async-agent-event-priority.md) | 🟡 进阶 |
| 10 | [“执行后自动验证”除了写代码跑测试，还能应用在哪些 Agent 工具场景？](questions/engineering-0010-execute-verify-feedback-loop.md) | 🟡 进阶 |
| 11 | [Agent 生成代码并执行时，如何在沙盒安全与能力开放之间取平衡？](questions/engineering-0011-agent-code-execution-sandbox-tradeoff.md) | 🔴 困难 |
| 12 | [Artifact 模式下让浏览器或数据库执行 Agent 生成代码，安全边界怎么设计？](questions/engineering-0012-artifact-generated-code-safety.md) | 🔴 困难 |
| 13 | [LLM-as-a-Judge 有系统性偏差时，如何发现和校准？](questions/engineering-0013-llm-as-judge-bias-calibration.md) | 🟡 进阶 |
| 14 | [Benchmark 数据公开后会被训练污染，如何设计抗泄漏的 Agent 评估？](questions/engineering-0014-agent-benchmark-leakage-resistant-evaluation.md) | 🔴 困难 |
| 15 | [用 LLM 模拟用户评估 Agent 时，如何验证模拟用户本身可靠？](questions/engineering-0015-llm-user-simulator-quality.md) | 🟡 进阶 |
| 16 | [多轮 Agent 的真实账单怎样计算和对账，如何处理缓存读写、隐藏调用与阶梯价格？](questions/engineering-0016-llm-billing-reconciliation.md) | 🟡 进阶 |
| 17 | [多模型路由怎样兼顾质量、成本与可用性，主模型超时后如何安全切换？](questions/engineering-0017-model-routing-failover.md) | 🟡 进阶 |
| 18 | [LLM 输出同时要可流式展示和机器可解析时，如何选择格式并处理半截与畸形数据？](questions/engineering-0018-streaming-structured-rendering.md) | 🟡 进阶 |
| 19 | [把生图 API 做成产品时，任务状态、取消、重试、计费和资源交付应怎样约定？](questions/engineering-0019-async-generation-job-contract.md) | 🟡 进阶 |
| 20 | [定时 Agent 应复用会话还是重建上下文，怎样兼顾增量状态、漏跑合并和预算？](questions/engineering-0020-scheduled-agent-state-cost.md) | 🟡 进阶 |
| 21 | [LLM 任务生产速度长期高于消费速度时，如何设计背压而不是无限排队？](questions/engineering-0021-llm-queue-backpressure.md) | 🟡 进阶 |
| 22 | [研究陌生 Agent 仓库时，如何区分源码事实、设计推断与无法证明的产品结论？](questions/engineering-0022-source-evidence-architecture-review.md) | 🟡 进阶 |
| 23 | [Agent 核心越来越大时，怎样选择模块或插件边界并把架构约束变成可检查规则？](questions/engineering-0023-harness-module-boundaries.md) | 🟡 进阶 |
| 24 | [用户取消 Agent 时，各层怎样收尾，如何避免上一轮回调影响下一轮？](questions/engineering-0024-cancellation-stale-callbacks.md) | 🔴 困难 |
| 25 | [为什么模型可见上下文与持久事件日志应能对应，如何设计日志真源和 UI、索引投影？](questions/engineering-0025-event-log-model-projection.md) | 🔴 困难 |
| 26 | [模型流尚未结束就执行工具时，如何在断流或取消后保持 tool call/result 记录完整？](questions/engineering-0026-streaming-tool-transcript-closure.md) | 🔴 困难 |
| 27 | [多层 Agent 配置如何确定有效值，整项替换、字段合并和强制策略分别应如何设计？](questions/engineering-0027-layered-config-resolution.md) | 🟡 进阶 |
| 28 | [Agent Hook 与 Guard 的拒绝、异常、超时语义怎样定义，怎样防止后续插件撤销拒绝？](questions/engineering-0028-hook-guard-failure-contract.md) | 🔴 困难 |
| 29 | [命令策略、沙箱与人工审批各管什么，如何避免组合命令和授权范围扩大绕过检查？](questions/engineering-0029-command-policy-sandbox-approval.md) | 🔴 困难 |
| 30 | [如何让 Agent 使用外部服务却拿不到原始凭据，并在轮换与网络重定向时维持边界？](questions/engineering-0030-credential-proxy-egress.md) | 🟡 进阶 |
| 31 | [Agent 插件从发现到执行经过哪些信任状态，如何防范路径穿越、同名抢占和更新投毒？](questions/engineering-0031-plugin-marketplace-trust.md) | 🟡 进阶 |
| 32 | [同一 Agent 内核接不同 provider、CLI 和 Web 时，怎样设计协议投影并安全迁移历史？](questions/engineering-0032-provider-protocol-session-migration.md) | 🔴 困难 |
| 33 | [Coding Agent 如何在用户或其他 Agent 同时改文件时安全编辑，何时用 patch、精确替换或 AST？](questions/engineering-0033-agent-editing-version-guards.md) | 🟡 进阶 |
| 34 | [工具命令超出一次调用时限后，exec、wait 与宿主进程应怎样管理输出、超时和清理责任？](questions/engineering-0034-exec-wait-process-ownership.md) | 🔴 困难 |
| 35 | [如何测试非确定性的 Agent 运行时，让回放、故障注入与性质测试各自覆盖真实风险？](questions/engineering-0035-nondeterministic-agent-testing.md) | 🔴 困难 |
| 36 | [团队如何把 AI 编程经验写成适用且可检查的规则，避免照搬他人环境与阻碍合理 MVP？](questions/engineering-0036-agent-rules-executable-contracts.md) | 🟡 进阶 |
| 37 | [AI 同时写实现和测试时，怎样独立验收一次变更，并防止发布混入未完成或未声明的内容？](questions/engineering-0037-ai-change-independent-review.md) | 🟡 进阶 |
| 38 | [AI 协助排查故障时，如何从猜测修复转成可证伪假设，并避免吞错掩盖问题？](questions/engineering-0038-evidence-driven-ai-debugging.md) | 🟡 进阶 |
| 39 | [AI 协作跨会话后，如何保留决策理由、被否决方案和用户可读的发布记录？](questions/engineering-0039-durable-agent-decision-records.md) | 🟡 进阶 |
| 40 | [如何用 Prompt Playground 做可复现的对照实验，再判断改动是否能安全接入真实业务？](questions/engineering-0040-prompt-playground-reproducibility.md) | 🟡 进阶 |
| 41 | [让 AI 生成界面时，如何把审美与交互目标变成可验证规格，并覆盖真实输入和边界状态？](questions/engineering-0041-ai-ui-specification-verification.md) | 🟡 进阶 |
| 42 | [AI 生成的代码功能正确但数据量一大就变慢，如何验收复杂度并选择更合适的数据结构？](questions/engineering-0042-ai-code-complexity-validation.md) | 🟡 进阶 |
| 43 | [AI 产品承诺删除用户数据时，怎样覆盖原文、日志、缓存、向量、备份及训练用途？](questions/engineering-0043-ai-data-deletion-lineage.md) | 🟡 进阶 |
| 44 | [AI 文本检测器的分数能否证明作者身份，如何评估误报并设计合理使用边界？](questions/engineering-0044-ai-text-detector-reliability.md) | 🟡 进阶 |
| 45 | [大模型 RL 后训练基础设施（veRL / HybridFlow、训推不一致校正与异步 Agentic RL）是如何协同实现训推共卡重分片、三策略重要性采样与流式部分采样的？](questions/engineering-0046-rl-post-training-infra-hybridflow-mismatch-async.md) | 🔴 困难 |
| 46 | [大规模 MoE 专家并行基础设施（Expert Parallelism、DeepEP 与 EPLB）是如何协同解决跨机 All-to-All 通信瓶颈、计算通信重叠与动态热点专家倾斜的？](questions/engineering-0047-moe-expert-parallelism-deepep-eplb.md) | 🔴 困难 |
| 47 | [分布式训练状态分片与张量并行演进（ZeRO-1/2/3、PyTorch FSDP2、Megatron TP+SP 与选择性激活重计算）是如何协同消除显存冗余、分配器跨流膨胀与通信瓶颈的？](questions/engineering-0048-zero-fsdp2-megatron-tp-sp-selective-recomp.md) | 🔴 困难 |
| 48 | [高性能 LLM 推理执行引擎（FlashInfer 可组合注意力、双模式 CUDA Graph 调度与免排序拒绝采样）是如何协同消除分页长尾气泡、CPU 发射间隙与大词表排序瓶颈的？](questions/engineering-0049-flashinfer-cudagraph-sorting-free-sampling.md) | 🔴 困难 |
| 49 | [面向非对称硬件演进的精确注意力内核协同设计（FlashAttention-3 线程束特化异步流水线与 FlashAttention-4 张量内存、软件指数仿真及 2-CTA 反向）是如何突破超越函数、片上存储与寄存器瓶颈的？](questions/engineering-0050-flashattention-3-4-asymmetric-scaling-pipelining.md) | 🔴 困难 |
| 50 | [大模型与智能体评测统计协议（pass@k vs pass^k 无偏估计、簇级置信区间与风格解耦 Bradley-Terry 榜单）是如何消除估计偏差、伪显著性与长度刷榜瓶颈的？](questions/engineering-0051-eval-passk-passhatk-cluster-ci-style-bt.md) | 🔴 困难 |
| 51 | [批大小不变性（Batch Invariance）与确定性推理/零失配 RL（固定归约序算子、Fixed Split-Size 注意力与 TII 训练-推理不变性）是如何根治 Temperature=0 输出漂移与重要性采样爆炸的？](questions/engineering-0052-batch-invariance-deterministic-serving-zero-mismatch-rl.md) | 🔴 困难 |
| 52 | [跨实例分层 KV Cache 存储与非前缀融合引擎（LMCache 分块卸载流水线、CacheGen 锚点差分算术编码与 CacheBlend 稀疏跨块重算）是如何协同突破分页小 I/O 带宽塌缩、网络传输盈亏倒挂与 RAG 非前缀失效瓶颈的？](questions/engineering-0053-lmcache-cachegen-cacheblend-kv-storage.md) | 🔴 困难 |
| 53 | [大规模多租户 LoRA 并发服务系统（Punica SGMV/BGMV、S-LoRA 统一分页与全分片 TP、dLoRA 动态合并切换与 CaraServe CPU 辅助冷启动）是如何协同突破合批失效、异构秩显存碎片、张量并行通信与冷启动尾延迟瓶颈的？](questions/engineering-0054-multi-lora-serving-punica-slora-dlora-caraserve.md) | 🔴 困难 |
| 54 | [万卡大模型训练容错与拓扑无关分布式检查点（Young-Daly 最优周期、DCP / ByteCheckpoint 异构重分片、MegaScale 可观测自愈与 TorchFT 步级容错）是如何协同突破小时级故障中断、存储带宽墙与停机重启级联损耗的？](questions/engineering-0055-distributed-checkpointing-resharding-fault-tolerance.md) | 🔴 困难 |

<div align="right"><a href="#-ai-题典--目录">↑ 返回顶部</a></div>

## 📦 AI 产品与落地

<sub>分类 ID：`product` ｜ 共 15 题</sub>

| # | 题目 | 难度 |
| :---: | :--- | :---: |
| 1 | [如何判断一个业务场景是否适合引入 AI？](questions/product-0001-ai-scenario-prioritization.md) | 🟡 进阶 |
| 2 | [AI 产品的 PRD 需求应该如何拆解？](questions/product-0002-ai-prd-requirements.md) | 🟡 进阶 |
| 3 | [AI 产品如何设计质量、成本和业务指标？](questions/product-0003-ai-product-metrics.md) | 🟡 进阶 |
| 4 | [AI 产品如何设计不确定性与失败体验？](questions/product-0004-ai-ux-failure-recovery.md) | 🟡 进阶 |
| 5 | [AI 产品如何设计人工介入和风险分级？](questions/product-0005-human-in-the-loop-risk.md) | 🔴 困难 |
| 6 | [AI 产品上线后如何建立评测与迭代闭环？](questions/product-0006-ai-product-iteration-loop.md) | 🔴 困难 |
| 7 | [面对重度用户和不确定推理成本，AI 产品应如何设计订阅、按量与分层套餐？](questions/product-0007-ai-pricing-unit-economics.md) | 🟡 进阶 |
| 8 | [AI 产品的感知等待与真实延迟如何区分，怎样验证进度反馈有效且不制造虚假努力？](questions/product-0008-perceived-latency-experiments.md) | 🟡 进阶 |
| 9 | [怎样让用户对 AI 的信任与真实能力匹配，答案旁的置信度和引用应如何设计？](questions/product-0009-trust-calibration-confidence.md) | 🟡 进阶 |
| 10 | [AI 产品点踩很少能否说明用户满意，如何校准复制、重生成、编辑等隐式反馈？](questions/product-0010-implicit-feedback-selection-bias.md) | 🟡 进阶 |
| 11 | [AI 质量未下降却在初次犯错或蜜月期后流失，如何区分算法厌恶、期望落差和真实价值不足？](questions/product-0011-algorithm-aversion-retention.md) | 🟡 进阶 |
| 12 | [AI 产品应怎样决定拟人化程度，并在模型升级时处理人格变化、依恋与用户控制权？](questions/product-0012-ai-persona-emotional-boundaries.md) | 🟡 进阶 |
| 13 | [AI 生成标签使内容评价下降时，如何同时做到透明披露、质量证明和可验证的产品实验？](questions/product-0013-ai-disclosure-value-perception.md) | 🟡 进阶 |
| 14 | [AI 学习产品什么时候应直接给答案，什么时候应先追问或提示，如何验证用户真的学会了？](questions/product-0014-ai-learning-cognitive-offloading.md) | 🟡 进阶 |
| 15 | [GEO 与 SEO 的目标有什么不同，怎样评估内容被 AI 引用而不把抓取量当成业务收益？](questions/product-0015-geo-citation-measurement.md) | 🟡 进阶 |

<div align="right"><a href="#-ai-题典--目录">↑ 返回顶部</a></div>

---

<sub>本目录由 `scripts/gen_index.py` 从 `index.json` 自动生成；新增题目后请重跑该脚本以保持同步。</sub>
