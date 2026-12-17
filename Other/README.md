# OPT Common Utilities

This repository contains a set of commonly used utility scripts for working with **OPT models**. These scripts help evaluate model behavior, analyze sparsity, compute FLOPs, and generate a merged dataset for retraining.

---

## Repository Structure

```
.
├── test.py             # Script to test model output
├── sparsity.py         # Checks and reports layer-wise sparsity
├── merged_dataset.py   # Samples & merges streaming datasets for OPT retraining
├── flops.py            # Computes FLOPs for OPT model
└── README.md           # Project documentation
```

---

## Overview

This repository includes **core reusable functions** frequently needed when experimenting with OPT models, including:

* Model loading helpers
* Text generation/inference wrappers
* Utilities for traversing transformer layers
* Metrics for sparsity and FLOPs computation
* Dataset merging utilities using 4 large-scale streaming datasets

The goal is to make experimentation with OPT models easier, modular, and reproducible.

---

## 1. `test.py` — Model Output Checker

This script loads an OPT model and runs a simple inference test.

### **Features:**

* Load pretrained or custom checkpoints
* Tokenize input text
* Generate output or compute logits
* Print formatted results for debugging

### **Usage:**

```bash
python test.py --model facebook/opt-1.3b
```

---

## 2. `sparsity.py` — Layer-wise Sparsity Calculator

This script computes sparsity across different layers of an OPT model.

### **Features:**

* Calculate sparsity for Linear, MLP, or attention layers
* Show per-layer and overall sparsity
* Useful for pruning experiments (SparseGPT, magnitude pruning, etc.)

### **Usage:**

```bash
python sparsity.py --model facebook/opt-1.3b
```

### **Output Example:**

```
Layer 0: 72.5% sparse
Layer 1: 71.9% sparse
...
Total sparsity: 70.2%
```

---

## 3. `merged_dataset.py` — Merged Training Dataset Generator

This script creates a **combined training dataset** by sampling from four large HuggingFace datasets using **streaming mode**.

### **Datasets Used:**

* `andersonbcdefg/cc-stories-parquet`
* `EleutherAI/the_pile_deduplicated`
* `fddemarco/pushshift-reddit-comments`
* `vblagoje/cc_news`

### **Features:**

* Loads all datasets using `streaming=True`
* Random sampling from each dataset
* Tokenizes using an OPT tokenizer
* Combines everything into a unified dataset
* Saves output as JSONL or HuggingFace dataset

### **Usage:**

```bash
python merged_dataset.py 
```

---

## 4. `flops.py` — FLOPs Computation Script

This script estimates the total number of floating-point operations required by the OPT model.

### **Features:**

* Computes FLOPs per forward pass

### **Usage:**

```bash
python flops.py --model facebook/opt-1.3b
```

---

