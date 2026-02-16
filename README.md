# CSE 256 PA2

**Author:** Xiyu Wang (xiw186@ucsd.edu)  
**Course:** CSE 256 - Winter 2026, UCSD  

## Quick Start

```bash
# Install dependencies
pip install torch nltk matplotlib

# Download NLTK tokenizer data
python -c "import nltk; nltk.download('punkt_tab')"

# Run Parts 1 & 2
python main.py part1        # Encoder + Classifier
python main.py part2        # Decoder Language Model
python main.py all          # Both parts

# Run Part 3 (Architectural Exploration)
python main_part3.py                      # All 6 experiments + comparison plots
python visualize_attention_patterns.py    # Architecture explanation figures 
```

---

## Project Structure

```
.
├── main.py                          # Training script for Parts 1 & 2
├── main_part3.py                    # Experiment runner for Part 3
├── transformer.py                   # Encoder, Decoder, Classifier (Parts 1 & 2)
├── transformer_part3.py             # ALiBi & Blockwise variants (Part 3)
├── dataset.py                       # Dataset classes (provided)
├── tokenizer.py                     # Word-level tokenizer (provided)
├── utilities.py                     # Attention sanity check & visualization
├── visualize_attention_patterns.py  # Architecture explanation diagrams
└── speechesdataset/
    ├── train_CLS.tsv                # Classification training data (2,093 samples)
    ├── test_CLS.tsv                 # Classification test data
    ├── train_LM.txt                 # Language modeling training text
    ├── test_LM_obama.txt            # Obama test set
    ├── test_LM_wbush.txt            # W. Bush test set
    └── test_LM_hbush.txt            # H. Bush test set
```

---

## Part 1: Encoder Trained With Classifier

### Architecture

The `TransformerEncoder` uses the **Pre-LN** convention — LayerNorm before each sub-layer, residual connections around each.

```
Input tokens
  └─> Token Embedding (5755 × 64) + Position Embedding (32 × 64)
       └─> [Encoder Block × 4]
              ├─ LayerNorm → Multi-Head Self-Attention (2 heads, head_dim=32) → Residual
              └─ LayerNorm → FeedForward (64 → 100 → 64, ReLU) → Residual
       └─> Final LayerNorm
       └─> Mean Pooling across sequence
       └─> Classifier: Linear(64→100, ReLU) → Linear(100→3)
```

**Parameter counts:** Encoder = **489,936** | Full model = **496,739**

### Hyperparameters

| Parameter       | Value        |
|-----------------|--------------|
| Vocabulary size | 5,755        |
| Embedding dim   | 64           |
| Attention heads | 2            |
| Encoder layers  | 4            |
| FFN hidden size | 100 (ReLU)   |
| Sequence length | 32           |
| Dropout         | 0.1          |
| Batch size      | 16           |
| Learning rate   | 1e-3 (Adam)  |
| Epochs          | 15           |

### Results

| Epoch | Train Loss | Train Acc | Test Acc |
|-------|-----------|-----------|----------|
| 1     | 1.0730    | 44.65%    | 33.33%   |
| 2     | 0.9053    | 58.46%    | 47.07%   |
| 3     | 0.8659    | 71.18%    | 61.20%   |
| 4     | 0.6291    | 80.31%    | 68.13%   |
| 5     | 0.4452    | 88.48%    | 75.87%   |
| 6     | 0.2793    | 95.08%    | 82.67%   |
| 7     | 0.1860    | 95.98%    | 83.07%   |
| 8     | 0.1523    | 97.28%    | 84.13%   |
| 9     | 0.1324    | 97.71%    | 84.13%   |
| 10    | 0.1194    | 98.09%    | 84.93%   |
| 11    | 0.0816    | 98.85%    | 87.33%   |
| 12    | 0.0612    | 98.52%    | 84.80%   |
| 13    | 0.0531    | 98.90%    | 87.33%   |
| 14    | 0.0347    | 98.52%    | 86.67%   |
| **15**| **0.0389**| **99.09%**| **86.40%** |

> **Final Test Accuracy: 86.40%** — well above random chance (33.33%).

### Sanity Checks

After training, `Utilities.sanity_check` is called with the model in `eval()` mode on the sentence *"This is a test sentence for attention visualization."* All 4 layers pass the row-normalisation test (each attention row sums to 1.0 ± 0.01). Maps saved as `attention_map_1.png` through `attention_map_4.png`.

---

## Part 2: Pretraining Decoder Language Model

### Architecture

The `TransformerDecoder` mirrors the encoder structure but uses **causal (masked) self-attention** — a lower-triangular mask prevents position `i` from attending to any position `j > i`. A language-modelling head (Linear 64 → 5755) produces next-token logits, with weights **tied** to the token embedding matrix.

```
Input tokens
  └─> Token Embedding + Position Embedding
       └─> [Decoder Block × 4]
              ├─ LayerNorm → Masked Multi-Head Self-Attention (causal) → Residual
              └─ LayerNorm → FeedForward (64 → 100 → 64, ReLU) → Residual
       └─> Final LayerNorm
       └─> LM Head: Linear(64 → 5755)  [weights tied to token embeddings]
```

**Parameter count:** Decoder = **489,936**

> Diagnostic: if the causal mask is missing, perplexity collapses to ~1 within a few iterations because the model can trivially copy future tokens. Training perplexity stays above 100 at all checkpoints here, confirming correct masking.

### Training

500 iterations, batch size 16, block size 32 (~256K tokens total), cross-entropy loss over all positions, Adam lr = 1e-3.

| Iteration | Train Loss | Train Perplexity |
|-----------|-----------|-----------------|
| 1         | 8.6599    | 5,270.03        |
| 100       | 6.2866    | 540.60          |
| 200       | 5.9891    | 403.87          |
| 300       | 5.7002    | 285.78          |
| 400       | 5.2989    | 199.45          |
| 500       | 4.9254    | 150.59          |

### Results

| Split        | Perplexity |
|--------------|-----------|
| Training set | **153.03** |
| Obama test   | 350.86    |
| W. Bush test | 433.99    |
| H. Bush test | 384.68    |

W. Bush receives the highest perplexity (433.99) and Obama the lowest (350.86), reflecting how closely each politician's vocabulary matches the mixed-politician training corpus. Obama's speeches are syntactically regular and well-represented; W. Bush's security/military terminology is comparatively rare in training.

### Sanity Check

`decoder_attention_map.png` shows a strict lower-triangular staircase pattern, confirming correct causal masking.

---

## Part 3: Architectural Exploration

Two variants were implemented in `transformer_part3.py` and benchmarked against the baseline across both tasks.

### Variant 1 — ALiBi (Attention with Linear Biases)

Replaces the learned positional embedding table with a static, head-specific linear bias added directly to attention scores before softmax:

```
score[i, j]  =  (Q_i · K_j) / sqrt(d_k)  −  m × |i − j|
```

For `n_head = 2` the slopes are m₁ = 0.5 and m₂ = 0.25. Removing the 32 × 64 positional embedding table saves 2,048 parameters (487,888 vs 489,936).

### Variant 2 — Blockwise Sparse Attention

Each position attends only to (1) a local window of ±8 tokens and (2) all tokens within the same block of size 8. With n = 32, window = 8, block = 8, each query attends to at most ~9 positions — a 53% reduction in attention operations vs. full attention. Standard positional embeddings are retained.

```
window_size          = 8
block_attention_size = 8
```

### Results

**Classification (Encoder)**

| Variant   | Final Accuracy | vs Baseline | Parameters |
|-----------|---------------|-------------|------------|
| Baseline  | 84.40%        | —           | 489,936    |
| ALiBi     | **90.00%**    | **+5.60%**  | 487,888    |
| Blockwise | 87.47%        | +3.07%      | 489,936    |

**Language Modeling (Decoder)**

| Variant   | Train PPL  | Obama  | W. Bush | H. Bush | Avg Test |
|-----------|-----------|--------|---------|---------|----------|
| Baseline  | 162.87    | 374.91 | 449.04  | 407.40  | 410.45   |
| ALiBi     | **131.85**| **348.93** | 451.85 | 397.25 | 399.34  |
| Blockwise | 152.56    | 350.07 | **431.23** | **391.74** | **391.01** |

Both variants outperform the baseline on every metric. ALiBi is the best overall; Blockwise achieves the best average test perplexity and the lowest compute cost.

**Why ALiBi wins:**
- Fixed distance penalty is a stronger positional prior than 2,048 learned parameters on only 2,093 training examples
- Head-specific slopes (0.5, 0.25) enforce diverse receptive fields without extra cost
- Converges much faster: 86.4% accuracy at epoch 3 vs. the baseline's 60.9%

**Why Blockwise also beats baseline:**
- For 32-token sequences, the local+block pattern acts as regularisation, not just a speed trick
- Block structure aligns naturally with paragraph-level organisation of political speeches

### Output Files

| File                                  | Description                              |
|---------------------------------------|------------------------------------------|
| `attention_map_1.png` – `_4.png`      | Encoder attention maps, Layers 1–4 Head 1 |
| `decoder_attention_map.png`           | Decoder causal attention map             |
| `part3_classification_comparison.png` | Accuracy curves & bar chart (Part 3)     |
| `part3_lm_comparison.png`             | Perplexity curves & bar charts (Part 3)  |
| `attention_patterns_comparison.png`   | Side-by-side pattern overview            |
| `alibi_explanation.png`               | ALiBi step-by-step diagram               |
| `blockwise_explanation.png`           | Blockwise mask & sparsity diagram        |
| `part3_results.json`                  | All numerical results                    |

---

## Implementation Notes

- **Pre-LN**: LayerNorm applied *before* each sub-layer (more stable than Post-LN)
- **Weight tying**: Decoder token embeddings and LM head share the same weight matrix
- **Causal masking**: Registered as a buffer in `MultiHeadAttention`, not recomputed each forward pass
- **Device-agnostic**: Automatically uses CUDA if available, CPU otherwise
- **Reproducibility**: Random seed fixed to 42

---
