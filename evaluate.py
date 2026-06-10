"""
Evaluation script — Latent Psychological Risk Modelling
Run: python evaluate.py --config configs/config.yaml
"""
import argparse
import yaml
import json
import numpy as np
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import classification_report, roc_auc_score
from train import load_data, evaluate, FocalLoss

def main(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_path = cfg["paths"]["checkpoint_dir"] + "best_model"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).to(device).eval()
    _, _, test_loader, class_counts = load_data(
        tokenizer, cfg["data"]["max_length"], cfg["training"]["batch_size"]
    )
    criterion = FocalLoss()
    metrics, y_true, y_pred, y_prob = evaluate(model, test_loader, criterion, device, return_probs=True)

    print("\n=== TEST RESULTS ===")
    for k, v in metrics.items():
        print(f"  {k:12s}: {v:.4f}")
    print("\n" + classification_report(y_true, y_pred, target_names=["Non-Suicidal","Suicidal"]))

    out = cfg["paths"]["metrics_dir"] + "test_metrics.json"
    with open(out, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved → {out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    main(cfg)
