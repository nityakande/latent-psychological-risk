"""
Attention Visualisation — Latent Psychological Risk Modelling
Extracts and visualises transformer attention weights for human-auditable review.
Highlights which tokens the model attends to when predicting suicide risk.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from typing import List, Optional
import warnings
warnings.filterwarnings("ignore")


class AttentionVisualizer:
    """
    Visualises multi-head attention for suicide risk predictions.

    Provides:
      1. Token-level attention heatmap (what the model focuses on)
      2. Aggregated attention scores per token (mean over heads/layers)
      3. Risk word highlighting overlay
    """

    def __init__(self, model_path: str, device: str = "cpu"):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_path, output_attentions=True
        ).to(device).eval()

    @torch.no_grad()
    def get_attention_weights(self, text: str):
        """
        Returns:
            tokens        : list of token strings
            attentions    : list of (num_heads, seq_len, seq_len) tensors per layer
            prediction    : predicted class (0=Non-Suicidal, 1=Suicidal)
            confidence    : softmax probability of predicted class
        """
        encoding = self.tokenizer(
            text, return_tensors="pt", max_length=128,
            truncation=True, padding=True,
        ).to(self.device)

        outputs = self.model(**encoding)
        attentions = [a.squeeze(0).cpu() for a in outputs.attentions]  # per layer

        tokens = self.tokenizer.convert_ids_to_tokens(encoding["input_ids"].squeeze())
        probs = torch.softmax(outputs.logits, dim=-1).cpu().numpy()[0]
        pred = int(probs.argmax())
        return tokens, attentions, pred, float(probs[pred])

    def aggregate_attention(self, attentions: list, method: str = "mean_last4") -> np.ndarray:
        """
        Aggregate attention across heads and layers.

        Args:
            method: 'mean_last4' | 'mean_all' | 'last_layer_cls'
        """
        if method == "mean_last4":
            layers = attentions[-4:]
        elif method == "mean_all":
            layers = attentions
        else:
            layers = [attentions[-1]]

        # Average over layers and heads, take CLS token attention row
        agg = torch.stack([a.mean(dim=0) for a in layers]).mean(dim=0)
        cls_attn = agg[0].numpy()  # CLS → all tokens
        return cls_attn

    def visualize(
        self,
        text: str,
        save_path: Optional[str] = None,
        method: str = "mean_last4",
    ):
        """Visualise token attention for a single text input."""
        tokens, attentions, pred, conf = self.get_attention_weights(text)
        cls_attn = self.aggregate_attention(attentions, method)

        # Remove [CLS] and [SEP] for display
        display_tokens = tokens[1:-1]
        display_attn = cls_attn[1:-1]

        # Normalize
        display_attn = display_attn / (display_attn.max() + 1e-9)

        label_map = {0: "Non-Suicidal", 1: "Suicidal"}
        colour_map = {0: "#2ecc71", 1: "#e74c3c"}

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 6), gridspec_kw={"height_ratios": [3, 1]})

        # ── Heatmap ──
        ax1.imshow(
            display_attn.reshape(1, -1),
            cmap="Reds" if pred == 1 else "Greens",
            aspect="auto",
            vmin=0, vmax=1,
        )
        ax1.set_xticks(range(len(display_tokens)))
        ax1.set_xticklabels(display_tokens, rotation=45, ha="right", fontsize=9)
        ax1.set_yticks([])
        ax1.set_title(
            f"Attention Map — Prediction: {label_map[pred]} (conf={conf:.3f})",
            fontsize=13, fontweight="bold",
            color=colour_map[pred],
        )
        ax1.set_xlabel("Tokens", fontsize=10)

        # ── Bar chart ──
        colors = [plt.cm.Reds(v) if pred == 1 else plt.cm.Greens(v) for v in display_attn]
        ax2.bar(range(len(display_tokens)), display_attn, color=colors, edgecolor="white", linewidth=0.5)
        ax2.set_xticks(range(len(display_tokens)))
        ax2.set_xticklabels(display_tokens, rotation=45, ha="right", fontsize=9)
        ax2.set_ylabel("Attention Weight", fontsize=10)
        ax2.set_ylim(0, 1.1)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Attention visualization saved → {save_path}")
        plt.show()
        plt.close()

    def batch_visualize(self, texts: List[str], save_dir: str = "results/figures/"):
        """Visualise attention for multiple texts, save each."""
        from pathlib import Path
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        for i, text in enumerate(texts):
            save_path = f"{save_dir}/attention_{i:03d}.png"
            self.visualize(text, save_path=save_path)

    def get_top_risk_tokens(self, text: str, top_k: int = 10) -> List[tuple]:
        """
        Returns the top-k highest-attention tokens with their scores.
        Useful for human-auditable risk factor identification.
        """
        tokens, attentions, pred, conf = self.get_attention_weights(text)
        cls_attn = self.aggregate_attention(attentions)

        display_tokens = tokens[1:-1]
        display_attn = cls_attn[1:-1]

        pairs = sorted(zip(display_tokens, display_attn), key=lambda x: x[1], reverse=True)
        return [(t, float(a)) for t, a in pairs[:top_k]]


# ── Example usage ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    model_path = "results/checkpoints/best_model"
    viz = AttentionVisualizer(model_path)

    sample_texts = [
        "I don't think I can go on like this anymore. Everything is pointless.",
        "Had a great day today, met some friends and feeling hopeful about tomorrow.",
    ]

    for text in sample_texts:
        tokens = viz.get_top_risk_tokens(text, top_k=5)
        print(f"\nText: {text[:60]}...")
        print(f"Top attending tokens: {tokens}")

    viz.batch_visualize(sample_texts, save_dir="results/figures/attention/")
