<div align="center">

<img src="assets/logo_sii.png" height="56">

# Nex N3-266B-Base

*Scaling Human Supervision to the Full Pre-training Corpus*

*Shanghai Innovation Institute (SII)*

[![GitHub](https://img.shields.io/badge/GitHub-Nex--N3--266B--Base-181717?logo=github)](https://github.com/sii-nex/Nex-N3-266B-Base)
[![Tech Report](https://img.shields.io/badge/Tech%20Report-PDF-B31B1B?logo=readthedocs&logoColor=white)](https://github.com/sii-nex/Nex-N3-266B-Base/tree/main/report.pdf)
[![Base Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Nex%20N3--266B--Base-FFD21E?labelColor=1F2937)](https://huggingface.co/nex-agi/Nex-N3-266B-Base)
[![Phase3 Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Nex%20N3--266B--Phase3-FFD21E?labelColor=1F2937)](https://huggingface.co/nex-agi/Nex-N3-266B-Phase3)
<br>
[![Pretrain Data](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-500B%2B%20Pretrain%20Data-059669?labelColor=1F2937)](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-PretrainData)
[![Interactive Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-L0%E2%86%92L5%20Evolution%20Explorer-2563EB?labelColor=1F2937)](https://huggingface.co/spaces/nex-agi/Nex-N3-266B-Base-PretrainData)
[![Tiny-SFT](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Tiny--SFT%20Eval-7C3AED?labelColor=1F2937)](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-Tiny-SFT)

</div>

<p align="center">
  <img src="assets/teaser_nex_n3.png" width="96%">
</p>

## 🎉 News

- **[2026-12-11]** 🚀 The technical report for **[DModel](https://arxiv.org/pdf/2612.15224)** (*Scheduling Communication-Computation Overlap for Hybrid-Parallel Foundation Model Training*), the distributed training framework that powered the pre-training of **Nex N3-266B-Base**, is now live!
- **[2026-12-08]** 🎉 We officially open-source the **Nex N3-266B-Base** release suite (266B total / 13B active MoE, native 1M context):
  - **Two Base Checkpoints**: Post-annealing [**Nex N3-266B-Base**](https://huggingface.co/nex-agi/Nex-N3-266B-Base) (15.8T tokens) for direct post-training & evaluation, and pre-annealing constant-LR [**Nex N3-266B-Phase3**](https://huggingface.co/nex-agi/Nex-N3-266B-Phase3) (15.4T tokens) for large-scale continued pre-training;
  - **500B+ Verified Pre-training Data**: [**Nex N3-266B-Base Pretrain Data**](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-PretrainData) (~513.9B tokens across 12 verified Parquet subsets + 46.25M-file GitHub Code Repo List), accompanied by end-to-end L0 → L5 processing traces from raw corpus to training-ready data ([**L0 → L5 Data Evolution Explorer**](https://huggingface.co/spaces/nex-agi/Nex-N3-266B-Base-PretrainData));
  - **Tiny-SFT Potential Evaluation Suite**: [**Nex N3-266B-Base Tiny-SFT**](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-Tiny-SFT) (7-domain recipe, hyperparameters, assistant-level loss masks, and open-license subset);
  - **Technical Report & Adaptation Guide**: [**Nex N3-266B-Base Technical Report**](https://github.com/sii-nex/Nex-N3-266B-Base/tree/main/report.pdf).

---

## Overview

**Nex N3-266B-Base** is a Mixture-of-Experts (MoE) base model with **265.4B total parameters** and **13.8B activated parameters per token**, trained from scratch on **15.8T tokens** up to a **1M-token context length** in **two months**.

<blockquote style="border: 1px solid rgba(217, 119, 6, 0.45); border-left: 5px solid #d97706; background-color: rgba(245, 158, 11, 0.10); border-radius: 6px; padding: 12px 16px; margin: 16px 0; color: inherit;">
  <div style="font-weight: 700; color: #b45309; margin-bottom: 6px;">
    ⚠️ Usage &amp; Safety Notice — Unaligned Base Model
  </div>
  <div style="line-height: 1.6;">
    The released checkpoints are raw pretrained base models without instruction tuning, safety alignment, or content moderation mechanisms. They are <b>not</b> suitable for direct conversational use or end-user deployment without downstream alignment (e.g., SFT / RL) and external safety guardrails.
  </div>
</blockquote>

- **Scaling Human Supervision via Meta-Loops**: Rather than restricting human judgment to ad hoc spot checks, we embed expert-defined quality standards into **Meta-Loops** across processing levels **L0–L7**. Agents test every data pipeline against these standards, trace failures to their root cause, and rebuild the pipeline—covering all **4,000+ datasets** in our pre-training corpus via **264 verification experiments** and **2,675 evaluations**.
- **Frontier Base Performance & Post-Training Potential**:
  - **Prompted Base Evaluation**: Averages **80.63** across **17 contamination-screened benchmarks** (with the lowest mean L3 recitation rate at **0.35%** and **0** benchmarks above 5%), matching Hy4-Flash-Base (80.47) and outperforming DeepSeek-V4-Flash-Base (80.05) and MiMo-V2.5-Base (79.17).
  - **Tiny-SFT General Capabilities**: Under an identical one-epoch **Tiny-SFT** (~10B tokens, no RL), ranks **#1** across **18 general benchmarks** (**76.30** vs. 74.11 runner-up Hy4-Flash-Base and 72.27 for the ~4× larger-activation 550B-A55B Nemotron-3-Ultra-Base), winning 12 of 18 tasks.
  - **Tiny-SFT Agentic & Formal Math**: Leads **5 of 6 agentic benchmarks** (JobBench **43.91**, NL2Repo **45.01**, CyberGym **68.94**, Automation Bench **49.33**, KernelBench **73.6% Fast@1.2 / 2.60×** geomean speedup) and outperforms all comparable-scale **fully post-trained** models on Lean 4 formal theorem proving (FATE-H **93%/91%**, FATE-X **47%/42%**, full Putnam **93.6%/91.6%**).
- **End-to-End Inspectable Open Release**: We release **two base checkpoints** (pre-annealing and post-annealing), **~513.9B tokens** of verified pre-training data accompanied by stage-by-stage **L0 → L5 processing traces** showing how raw documents are refined into training-ready data, the **Tiny-SFT evaluation recipe, assistant-level loss masks, and open-license data subset**, and our complete technical report.

---

## Open Release

| Artifact | Description | Intended Use | Link |
| :--- | :--- | :--- | :--- |
| **Nex N3-266B-Base** | Post-annealing checkpoint (15.8T tokens, 1M context) | Direct post-training (SFT / RL) & evaluation | [🤗 Hugging Face](https://huggingface.co/nex-agi/Nex-N3-266B-Base) |
| **Nex N3-266B-Phase3** | Pre-annealing checkpoint at end of Phase 3 (15.4T tokens, 1M context, constant LR) | Continued pre-training (CPT) & custom annealing on domain data | [🤗 Hugging Face](https://huggingface.co/nex-agi/Nex-N3-266B-Phase3) |
| **Nex N3-266B-Base Pretrain Data** | ~513.9B tokens across 12 verified Parquet subsets + 46.25M-file GitHub Code Repo List + L0 → L5 raw-to-trainable processing traces | Pre-training, continual pre-training & data research | [🤗 Dataset](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-PretrainData) · [🔬 L0→L5 Space](https://huggingface.co/spaces/nex-agi/Nex-N3-266B-Base-PretrainData) |
| **Nex N3-266B-Base Tiny-SFT** | Open-license subset of the 7-domain (~10B-token) Tiny-SFT corpus, training recipe & assistant-level loss masks | Controlled base-model potential evaluation | [🤗 Dataset](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-Tiny-SFT) |
| **Technical Report** | Architecture, Meta-Loop data pipelines, training recipe, contamination audit & evaluations | Full documentation & reproduction | [📄 report.pdf](https://github.com/sii-nex/Nex-N3-266B-Base/tree/main/report.pdf) |

> **Why two base checkpoints?** Frontier open-weight releases typically publish only the final annealed weights. Organizations with abundant domain data benefit from starting **before annealing** (Nex N3-266B-Phase3, constant LR 5e-4) so domain corpora enter the final decay stage with maximum weight, whereas organizations with limited domain data can directly post-train the annealed checkpoint (Nex N3-266B-Base).

---

## Key Technical Highlights

<p align="center">
  <img src="assets/speed_teaser.png" width="95%">
</p>

<p align="center">
  <img src="assets/meta_loops.png" width="95%">
</p>

- **Data value is learner- and configuration-dependent**: The same competitive-programming CoT rewrite shifts LiveCodeBench v5 by **−6.63** on Qwen3-30B-A3B-Base vs. **+6.55** on DeepSeek-V4-Flash-Base; restricting Muon to FFN layers costs **~10%** extra tokens at 40B but **>30%** at 266B; concentrating 164M SimpleQA tokens into 20B vs. 200B tokens raises accuracy by **+2.9** points (74.6% vs. 71.7%).
- **Verified pipelines move the data wall**: Continuing pre-training for 300B tokens on the exact same Nemotron-CC source, L4-rewritten web text gains **+2.30** on MMLU-Pro where raw web text plateaus (−0.82). Across six pipeline revisions using a fixed 35.6% generator (DeepSeek-V4-Flash), a Qwen3-235B-A22B student improves from 56.1% to **84.0%** on SimpleQA (**+48.4** points above the generator's closed-book score).
- **Direct 64K → 1M sparse-attention training**: Trains learned-indexer sparse attention directly from scratch at 64K (7.5T → 256K 4.9T → 1M 3.0T → 400B annealing) with selected-module Muon, a 1/50× indexer learning rate (1e-5), and separate gradient clipping (1.0), reaching **73.58%** on 128K NIAH-P phase-attack retrieval (vs. 60.84% for DeepSeek-V4-Flash-Base) with a smaller phase gap (28.91 pp vs. 33.20 pp).

---

## Model Architecture & Training Recipe

Built on the DeepSeek-V4-Flash sparse-attention family, **Nex N3-266B-Base** replaces the first three hash-routed MoE layers with dense SwiGLU layers, replaces Sinkhorn mHC with **Identity HC** (expansion rate = 4), and omits the MTP module.

| Specification | Value |
| :--- | :--- |
| **Architecture (`architectures`)** | `NexN3ForCausalLM` |
| **Model Type (`model_type`)** | `nex_n3` |
| **Total / Activated Parameters** | 265.4B / 13.8B per token |
| **Transformer Layers** | 43 (3 dense + 40 MoE) |
| **Hidden Size** | 4,096 |
| **FFN Intermediate Size (Dense / Expert)** | 14,336 / 2,048 |
| **Experts per MoE Layer** | 256 routed (6 active) + 1 shared |
| **Attention Pattern** | 2 SWA (window 128), then alternating 21 CSA / 20 HCA |
| **Attention Heads / Head Dim** | 64 / 512 (Q LoRA rank = 1,024, 8 output groups / LoRA rank = 1,024) |
| **Learned Indexer** | 64 heads, head dim 128, top-512 |
| **Residual Connection** | Identity HC (expansion rate 4) |
| **Activation / Normalization** | SwiGLU / RMSNorm |
| **Vocabulary Size** | 129,280 |
| **Max Context Length** | 1,048,576 (1M) |
| **Weight Dtype** | BF16 |

### Multi-Stage Training Schedule (15.8T Tokens)

| Stage | Tokens | Context Length | Main-Model LR | Indexer LR | LR Schedule | Warmup | LB / z-Loss | Packing Window |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Phase 1** | 7.5T | 64K | 5e-4 | 1e-5 | Constant | 1,500 | 1e-4 / 1e-3 | Off |
| **Phase 2** | 4.9T | 256K | 5e-4 | 1e-5 | Constant | 1,000 | 1e-4 / 1e-3 | 8 |
| **Phase 3** *(Pre-anneal release)* | 3.0T | 1M | 5e-4 | 1e-5 | Constant | 1,000 | 1e-4 / 1e-3 | 32 |
| **Annealing** *(Final release)* | 400B | 1M | 5e-4 → 5e-5 | 1e-5 → 1e-6 | Cosine | 500 | 0 / 0 | 32 |

---

## Evaluation Results

We evaluate **Nex N3-266B-Base** through three complementary lenses after screening all candidate models and benchmarks for verbatim test-set recitation (L3 continuation probe; **Nex N3-266B-Base** achieves the lowest mean recitation rate at **0.35%** with **0** benchmarks above 5%).

### 1. Base Model Prompted Evaluation

All base models are re-evaluated under a unified `lm-evaluation-harness` plain-text completion protocol (`temperature=0`, answer extracted from generated text). All four models activate 12B–15B parameters per token, with **Nex N3-266B-Base** (N3-base in tables) achieving the highest overall average (80.63), on par with Hy4-Flash-Base (80.47).

<p align="center">
  <img src="assets/eval_base.png" width="74%">
</p>

### 2. Base Model + Tiny-SFT: General Capabilities

Every base checkpoint receives the identical one-epoch **Tiny-SFT** recipe (~10B tokens across 7 domains, fixed hyperparameters, no RL), isolating base-model potential. Nemotron-3-Ultra-Base (550B-A55B) activates ~4× as many parameters per token and serves as a larger-scale reference.

<p align="center">
  <img src="assets/eval_tinysft_general.png" width="96%">
</p>

### 3. Base Model + Tiny-SFT: Agentic Capabilities

Under the exact same one-epoch Tiny-SFT setup (no RL or agent-specific tuning), **Nex N3-266B-Base** ranks **#1 on 5 of 6** agentic benchmarks and surpasses Nemotron-3-Ultra-Base (550B-A55B) across every task.

<p align="center">
  <img src="assets/eval_tinysft_agentic.png" width="96%">
</p>

### 4. Math Formal Theorem Proving: Tiny-SFT vs. Fully Post-Trained Models

<p align="center">
  <img src="assets/eval_lean4_math.png" width="96%">
</p>

<sub>Evaluated in Lean 4.35 with Lean Comparator (2h wall-clock budget per problem; Putnam uses the full problem set) under both DeepSeek Harness and Codex. Across the comparable-scale tier (220B–320B), **Nex N3-266B-Base + Tiny-SFT** outperforms every fully post-trained baseline: **93% / 91%** on FATE-H, **47% / 42%** on FATE-X, and **93.6% / 91.6%** on Putnam.</sub>

### 5. Log-Perplexity Evaluation (UncheatableEval-2026-10 BPB & AgenticPPL)

<p align="center">
  <img src="assets/eval_ppl_uncheatable.png" width="96%">
</p>

<sub>**UncheatableEval-2026-10** component of the Pre-training Index (7,500 documents across 15 sources in 5 domains; bits per byte, BPB ↓, lower is better). Starred models (*) use scores published by the Pre-training Index; all other models are measured under our aligned setup (<0.06% max source-level deviation on DeepSeek).</sub>

<p align="center">
  <img src="assets/eval_ppl_agentic.png" width="96%">
</p>

<sub>**AgenticPPL** (obsgain-easy teacher-forced capped bit-loss ↓, lower is better) on fixed terminal-agent trajectories (✓ = base model, × = post-trained model). Our training recipe emphasizes reasoning, coding, and agentic domains rather than news or fiction; see Section 5.3 of the report for a discussion of log-perplexity caveats across tokenizers and mixtures.</sub>

---

## Recommended Adaptation Settings

Both continued pre-training (CPT) and supervised fine-tuning (SFT) initialize from the base checkpoint with fresh optimizer state and BF16 mixed precision:

- **Continued Pre-Training (CPT — recommended from [Nex N3-266B-Phase3](https://huggingface.co/nex-agi/Nex-N3-266B-Phase3))**:
  - 64 packed 1M-token sequences per update (~64M tokens/step) with inter-document attention masking and length-aware packing.
  - **Optimizer**: Muon (5 Newton–Schulz iterations, Nesterov momentum 0.95) on feed-forward/expert weights and selected attention projections (`wq_a`, `wq_b`, `wkv`, `compressor.wkv`, `wo_a`); AdamW (β1=0.9, β2=0.95) elsewhere.
  - **Schedule & Regularization**: Main-model peak LR 5e-5, indexer peak LR 1e-5, 10% warmup, cosine decay to 10% of both peak rates, weight decay 0.1, separate gradient clipping at 1.0 for main model and indexer, indexer loss coef 1.0, load-balancing loss and router z-loss coefs 0.
- **Supervised Fine-Tuning (SFT — recommended from [Nex N3-266B-Base](https://huggingface.co/nex-agi/Nex-N3-266B-Base))**:
  - 32 packed 256K-token sequences per update (~8.4M tokens/step), AdamW (β1=0.9, β2=0.95), peak LR 5e-5 with 10% warmup and cosine decay to 5e-6, weight decay 0.1, global gradient clipping at 0.1.
  - Freeze MoE router gates and disable load-balancing loss, router z-loss, and indexer losses (keep the fixed indexer active for top-512 sparse token selection).
  - Format conversations with the native DeepSeek-V4 template in thinking mode at maximum reasoning effort, computing LM loss only on assistant responses (including reasoning tokens).

---

## License

This repository and its released model checkpoints are licensed under the **[Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0)**. The released pre-training dataset ([**Nex N3-266B-Base Pretrain Data**](https://huggingface.co/datasets/nex-agi/Nex-N3-266B-Base-PretrainData)) is licensed under **[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)** (subject to respective upstream corpus and repository licenses).

## Citation

```bibtex
@misc{nex_n3_2026,
  title        = {{Nex N3-266B-Base} Technical Report: Scaling Human Supervision to the Full Pre-training Corpus},
  author       = {Bao, Kangjie and Cai, Xiaojie and Cai, Xintong and Chen, Jiayi and Chen, Junwei and Chen, Yu and Cheng, Sikai and Cheng, Yuhao and Dai, Jinquan and Feng, Siyuan and Fu, Bin and Fu, Dayuan and Guo, Qipeng and Hu, Zhulin and Huang, Yaxing and Jia, Shuomeng and Jiang, Mohan and Jiang, Yiming and Lei, Keyang and Li, Hongliang and Li, Xuefeng and Li, Zhaocheng and Liang, Yaling and Liu, Dingyi and Liu, Pengfei and Liu, Xinghan and Liu, Yixiu and Lu, Pengrui and Mi, Tiantian and Qiao, Yu and Qin, Yiwei and Shi, Junhao and Shi, Runzhou and Su, Jiadi and Sun, Ning and Sun, Xiangchen and Tang, Bohao and Wang, Hanning and Wang, Keqi and Wang, Pan and Wang, Shaojing and Wang, Yishuo and Wang, Zhixin and Wu, Shenyu and Xie, Muhang and Xu, Tianze and Ye, Lyumanshan and Ye, Shun and Yu, Hongche and Yu, Junjie and Yuan, Ruisong and Zhang, Jiashuo and Zhang, Lantian and Zhang, Ruihang and Zhao, Bin and Zhou, Chenyang and Zhu, Wenhong and Zhu, Zemu and Zhuang, Yumin},
  year         = {2026},
  month        = dec,
  howpublished = {Technical Report, Shanghai Innovation Institute},
  url          = {https://github.com/sii-nex/Nex-N3-266B-Base}
}
```
