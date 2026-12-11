# Semantic Chunk Retrieval

Semantic chunk retrieval system built for the MNLP 2026 course homework.  
Given a query, the system finds the most relevant text chunk from a set of candidates.

---

## Task

The dataset (`sapienzanlp-course-materials/hw-mnlp-2026`) contains:
- A **query** (natural language question)
- A set of **candidate chunks** (text passages)
- One correct **answer chunk**

The goal is to rank the correct chunk as high as possible — evaluated with **Hit@1**, **Hit@3**, **Hit@5**.

---

## Approach

### Baselines
| Model | Method |
|---|---|
| `distilbert-base-uncased` | Mean pooling + cosine similarity |
| `all-MiniLM-L6-v2` | Mean pooling + cosine similarity |
| `all-MiniLM-L6-v2` | Via SentenceTransformer `.encode()` |

### Fine-tuning
- **Model**: `distilbert-base-uncased`
- **Loss**: InfoNCE with in-batch negatives
- **Data**: 7200 train / 800 validation pairs `(query, positive)`
- **Negatives**: All other positives in the batch (batch size = 32 → 31 negatives per query)
- **Normalization**: L2 normalization applied to all embeddings
- **Epochs**: 3 | **LR**: 2e-5 | **Temperature**: 0.05

### Re-ranking
- Stage 1: Bi-encoder retrieval → top-20 candidates
- Stage 2: `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores the top-20

---

## Results

| Model | Hit@1 | Hit@3 | Hit@5 |
|---|---|---|---|
| DistilBERT baseline | 0.1765 | 0.4435 | 0.6045 |
| MiniLM baseline | 0.4480 | 0.7165 | 0.8080 |
| DistilBERT + re-ranking | 0.1650 | 0.3380 | 0.4265 |
| DistilBERT fine-tuned (InfoNCE) | TBD | TBD | TBD |

---

The MiniLM baseline has the highest reported Hit@1, Hit@3, and Hit@5 among the completed comparisons. The fine-tuning row is pending.

## Custom Implementations

All core functions are implemented from scratch without relying on SentenceTransformer:

```python
mean_pooling(model_output, attention_mask)   # token embeddings → sentence embedding
encode_batch(texts, ...)                     # tokenize → model → mean pool → L2 normalize
encode_texts(texts, ...)                     # batched version of encode_batch for large lists
infoNCE_loss(query_emb, pos_emb, temperature)# contrastive loss with in-batch negatives
hit_at_k(similarities, answer_pos, k)        # evaluation metric
```

---

## Reproducibility

The public default branch contains this report. The notebook layout below describes the experiment files referenced by the project. Those notebooks are not on this branch, so the scores above are reported results and cannot be reproduced from this checkout alone.
mnlp-retrieval/
├── baseline.ipynb          # Baseline models evaluation
├── finetune.ipynb          # InfoNCE fine-tuning + evaluation
├── reranking.ipynb         # Cross-encoder re-ranking
└── README.md

---

## Experiment dependencies
torch
transformers
datasets
sentence-transformers
tqdm

Install:
```bash
pip install torch transformers datasets sentence-transformers tqdm
```

---

## Dataset

```python
from datasets import load_dataset
ds = load_dataset("sapienzanlp-course-materials/hw-mnlp-2026")
# splits: train (8000), test (2000), blind (1322)
```

---

## Team

Group: `trasformer_bastard`  
Course: Modern Natural Language Processing — Sapienza University of Rome, 2026
