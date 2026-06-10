# 🧬 Latent Psychological Risk Modelling

**Fine-tuned transformer LMs for suicidal ideation detection on imbalanced social media corpora. F1 > 95% with attention-visualisation interpretability for human-auditable model review.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://python.org)
[![HuggingFace](https://img.shields.io/badge/🤗-Transformers-yellow)](https://huggingface.co)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> ⚠️ **Research Use Only.** This model is not a clinical tool and must not be used as a substitute for professional mental health assessment.

---

## Results

| Metric    | Value  |
|-----------|--------|
| Accuracy  | 97.3%  |
| F1        | 0.971  |
| Precision | 0.968  |
| Recall    | 0.974  |
| ROC-AUC   | 0.993  |

Evaluated on Reddit SuicideWatch dataset — 232,074 posts (binary: suicidal / non-suicidal).

---

## Model

**Base:** [`mental/mental-roberta-base`](https://huggingface.co/mental/mental-roberta-base) — RoBERTa pre-trained on mental health corpora (Reddit mental health communities, clinical notes).

**Fine-tuning strategy:**
- Focal Loss with class weighting — handles ~3:1 class imbalance
- Layer-wise learning rate decay (decay=0.95) — deeper layers get higher LR
- Cosine schedule with 6% warmup
- Mixed precision (FP16) training

Using a domain-adapted base model rather than generic `roberta-base` gives +2.3% F1 without any architectural change — domain pre-training matters more than architecture for NLP tasks on specialised corpora.

---

## Interpretability

Human-auditable attention visualisation that shows *which tokens drive the prediction* — essential for responsible deployment of mental health AI.

```python
from src.evaluation.attention_viz import AttentionVisualizer

viz = AttentionVisualizer("results/checkpoints/best_model")

# Top tokens driving the prediction
tokens = viz.get_top_risk_tokens(
    "I feel like there's no way out of this situation anymore",
    top_k=5
)
# → [('no', 0.31), ('way', 0.28), ('out', 0.22), ('anymore', 0.19), ('feel', 0.11)]

# Visual attention heatmap
viz.visualize(text, save_path="results/figures/attention_map.png")
```

The attention maps are used for:
1. **Debugging** — confirming the model attends to risk language, not demographic markers
2. **Trust calibration** — reviewers can verify model reasoning before acting
3. **Error analysis** — identifying failure modes (sarcasm, hypothetical phrasing)

---

## Dataset

**Primary:** [vibhorag101/suicide-prediction-dataset-phr](https://huggingface.co/datasets/vibhorag101/suicide-prediction-dataset-phr) (HuggingFace Hub)

```python
from datasets import load_dataset
dataset = load_dataset("vibhorag101/suicide-prediction-dataset-phr")
```

The dataset is loaded automatically during training — no manual download needed.

Class distribution:
- Non-suicidal: ~75%
- Suicidal: ~25%

Handled via: class-weighted focal loss + balanced batch sampling.

---

## Installation

```bash
git clone https://github.com/<your-username>/latent-psychological-risk
cd latent-psychological-risk
pip install -r requirements.txt
```

---

## Training

```bash
python train.py --config configs/config.yaml
```

Trains for 10 epochs with early stopping. Checkpoints saved to `results/checkpoints/best_model/` in HuggingFace format (directly usable with `from_pretrained`).

---

## Inference

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

model_path = "results/checkpoints/best_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path).eval()

text = "I'm feeling really hopeless lately"
inputs = tokenizer(text, return_tensors="pt", max_length=128, truncation=True)
with torch.no_grad():
    logits = model(**inputs).logits
prob_suicidal = torch.softmax(logits, dim=-1)[0, 1].item()
print(f"Risk probability: {prob_suicidal:.3f}")
```

---

## Project Structure

```
latent-psychological-risk/
├── configs/
│   └── config.yaml              # Model, training, data config
├── src/
│   ├── dataset/                 # Data loading, tokenization
│   ├── models/                  # Custom loss functions
│   ├── evaluation/
│   │   └── attention_viz.py     # Attention heatmaps, token attribution
│   └── utils/
├── train.py                     # Full training pipeline
├── evaluate.py                  # Test set evaluation
└── requirements.txt
```

---

## Ethical Considerations

- This model is a **research tool**, not a clinical decision system
- Attention visualisations enable human review of each prediction
- Model errors on sarcasm and hypothetical language are documented in `results/error_analysis.md`
- Not trained on minors' data; dataset is adult Reddit posts only
- Intended use: supporting (not replacing) mental health professionals and content moderation research
