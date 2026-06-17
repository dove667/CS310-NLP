# Labs 导览

本目录包含 CS310 自然语言处理课程的 12 个课堂实验，涵盖从基础文本处理到大模型推理训练的完整流程。

---

## Lab 1 — 基础文本处理

[lab1/lab1_text_processing.ipynb](lab1/lab1_text_processing.ipynb)

使用 Python 和正则表达式对中文原始文本（《三体3·死神永生》）进行清洗与预处理，包括去除特殊字符、规范化空白符等操作。

---

## Lab 2 — 神经网络文本分类

[lab2/lab2_nn.ipynb](lab2/lab2_nn.ipynb)

基于 PyTorch 和 `torchtext` 构建神经网络文本分类模型，使用 SST-2 情感分类数据集，实践词表构建、数据加载与模型训练全流程。

---

## Lab 3 — Word2Vec 词向量

[lab3/lab3_w2v.ipynb](lab3/lab3_w2v.ipynb)

从零实现 Skip-gram 架构的 Word2Vec 模型，掌握负采样训练技巧，在《论语》中文语料上训练并分析词向量语义关系。

---

## Lab 4 — Transformer 基础

[lab4/lab4_trm.ipynb](lab4/lab4_trm.ipynb)

手动实现 Transformer 的核心组件：单头自注意力、多头注意力，以及用于因果语言建模的 Future Mask。

---

## Lab 5 — BPE 分词 & 语言模型预训练

- [lab5/lab5_bpe.ipynb](lab5/lab5_bpe.ipynb)：实现 Byte-Pair Encoding（BPE）分词算法，理解其训练与推理过程。
- [lab5/lab5_pretrain.ipynb](lab5/lab5_pretrain.ipynb)：在小型文本语料上预训练 GPT 风格语言模型，观察 loss 下降过程。

---

## Lab 6 — KV Cache

[lab6/lab6_kv-cache.ipynb](lab6/lab6_kv-cache.ipynb)

在 Transformer 中实现 Key-Value Cache 机制，理解其在自回归生成中加速推理的原理，对比有无 KV Cache 的速度差异。

---

## Lab 7 — LLM 解码策略

[lab7/lab7_decode.ipynb](lab7/lab7_decode.ipynb)

使用 Qwen3-0.6B 模型，实践贪心解码、Top-k 采样、Top-p（nucleus）采样等解码策略，分析不同策略对生成质量的影响。

---

## Lab 8 — 监督微调（SFT）数据准备

[lab8/lab8_sft.ipynb](lab8/lab8_sft.ipynb)

为指令跟随任务准备 SFT 数据集和 DataLoader，基于 Alpaca 格式数据构建训练管线，为 LLM 指令微调打基础。

---

## Lab 9 — 奖励模型与人类对齐

[lab9/lab9_human_align.ipynb](lab9/lab9_human_align.ipynb)

基于 Qwen3 构建奖励模型（Reward Model），加载 HH-RLHF 人类偏好数据，训练模型对回答对进行打分，为 RLHF 流程奠定基础。

---

## Lab 10 — 直接偏好优化（DPO）

[lab10/lab10_dpo.ipynb](lab10/lab10_dpo.ipynb)

实现 DPO（Direct Preference Optimization）训练流程的关键步骤，使用带偏好标注的指令数据集，在 GPT 模型上进行对齐训练。

---

## Lab 11 — In-Context Learning 与提示工程

[lab11/lab11_prompt.ipynb](lab11/lab11_prompt.ipynb)

使用本地运行的 Qwen3-1.7B（llama.cpp / GGUF 格式），实践零样本、少样本提示和思维链（Chain-of-Thought）提示，在 MMLU 问答任务上评估效果。

---

## Lab 12 — 强化学习训练推理模型

[lab12/lab12_reasoning.ipynb](lab12/lab12_reasoning.ipynb)

使用 GRPO 强化学习算法训练 Qwen3-0.6B-Base，在 MATH-500 数学推理数据集上提升模型的推理能力，复现"推理模型"的核心训练范式。
