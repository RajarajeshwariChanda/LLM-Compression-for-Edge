# LLM Compression for Edge Deployment

Code and experiments for my M.Tech thesis at **NIT Hamirpur** and my first-author paper
**"Evaluating LLM Pruning Techniques for Efficient Edge Deployment"**, presented at the
**5th IEEE International Conference on Computer Vision and Machine Intelligence (IEEE CVMI 2026)**, COEP Tech, Pune
(proceedings to appear in IEEE Xplore).

**Goal:** make large language models small and fast enough for resource-constrained edge hardware while keeping their accuracy,
by comparing weight pruning, activation sparsity and Mixture-of-Experts conversion side by side.

## What's inside

| Track | Methods | Models |
|---|---|---|
| Weight pruning | Magnitude, Wanda, SparseGPT at 10-90% unstructured sparsity | OPT, GPT-Neo, BLOOM |
| Activation sparsity | ReLUfication, Top-K activation sparsification | OPT |
| Mixture-of-Experts | MoEfication (dense to MoE), MoE + SparseGPT hybrid | OPT |
| Evaluation | Perplexity (WikiText-2, C4), zero-shot accuracy with lm-evaluation-harness | all |

## Repository structure

```
.
├── notebooks/        # Experiment notebooks exported from Kaggle (long outputs trimmed)
├── Moefication/      # Dense-to-MoE conversion (MoEfication) notes
├── RELU/             # ReLUfication: exploiting ReLU activation sparsity
├── Sparse_GPT/       # SparseGPT pruning pipeline notes
├── Top_K/            # Top-K activation sparsification
└── Other/            # OPT utilities: FLOPs, sparsity measurement, dataset merging, testing
```

### Notebooks

| Notebook | What it does |
|---|---|
| `notebooks/pruning_benchmark_all_methods.ipynb` | Magnitude / Wanda / SparseGPT sweep across sparsity levels with perplexity, zero-shot evaluation and heatmaps |
| `notebooks/bloom_pruning_all_methods.ipynb` | Pruning pipeline for the BLOOM family |
| `notebooks/gpt_neo_pruning.ipynb` | Pruning GPT-Neo and measuring perplexity on WikiText-2 and C4 |
| `notebooks/moefication_sparsegpt.ipynb` | MoEfication of OPT combined with SparseGPT pruning |
| `notebooks/lm_eval_opt.ipynb` | Zero-shot evaluation of pruned OPT models with lm-evaluation-harness |
| `notebooks/qwen2_5_experiments.ipynb` | Experiments with Qwen2.5-0.5B-Instruct |

## Pruned models on Hugging Face

160 pruned checkpoints (OPT, GPT-Neo and BLOOM x magnitude / Wanda / SparseGPT x sparsity level) and the WikiText / C4 calibration
datasets are published at **[huggingface.co/Rajeshwari-Chanda](https://huggingface.co/Rajeshwari-Chanda)**.

## Running

The notebooks were run on Kaggle GPUs. Main dependencies: `torch`, `transformers`, `datasets`, `accelerate`, `lm-eval`.
If you push models to the Hugging Face Hub, read your token from the `HF_TOKEN` environment variable - never hard-code it.

## Acknowledgements

The SparseGPT code is adapted from [IST-DASLab/sparsegpt](https://github.com/IST-DASLab/sparsegpt).
Wanda and MoEfication follow the original papers (Sun et al., 2023; Zhang et al., 2022).

## Citation

```
R. Chanda et al., "Evaluating LLM Pruning Techniques for Efficient Edge Deployment,"
5th IEEE International Conference on Computer Vision and Machine Intelligence (CVMI), 2026.
```

---
**RajaRajeshwari Chanda** - [LinkedIn](https://www.linkedin.com/in/rajarajeshwari-chanda/) - [Hugging Face](https://huggingface.co/Rajeshwari-Chanda)
