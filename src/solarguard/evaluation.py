import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve

from .data import ELPVDataset, build_manifest, split_manifest
from .metrics import evaluate_predictions
from .model import build_model, predict_tta


def save_evaluation_plots(y_true, y_pred, metrics, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    confusion = np.asarray(metrics["confusion_matrix"], dtype=int)
    figure, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["Healthy (< threshold)", "Defect (>= threshold)"],
        yticklabels=["Healthy (< threshold)", "Defect (>= threshold)"],
        ax=axis,
    )
    axis.set_xlabel("Predicted")
    axis.set_ylabel("ELPV annotation")
    axis.set_title("Test-set confusion matrix")
    figure.tight_layout()
    figure.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(figure)

    truth = (np.asarray(y_true, dtype=float) >= metrics["label_threshold"]).astype(int)
    if np.unique(truth).size == 2:
        false_positive_rate, true_positive_rate, _ = roc_curve(
            truth, np.asarray(y_pred, dtype=float)
        )
        figure, axis = plt.subplots(figsize=(5, 4))
        axis.plot(false_positive_rate, true_positive_rate, label=f"AUC = {metrics['roc_auc']:.3f}")
        axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
        axis.set(xlabel="False positive rate", ylabel="True positive rate", title="Test-set ROC curve")
        axis.legend(loc="lower right")
        figure.tight_layout()
        figure.savefig(output_dir / "roc_curve.png", dpi=160)
        plt.close(figure)


def evaluate_checkpoint(
    data_root="data/raw",
    checkpoint_path="models/solarguard_efficientnet_b0.pth",
    metrics_path="reports/metrics.json",
    seed=42,
    threshold=0.5,
    top_fraction=0.2,
    batch_size=16,
):
    if batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    manifest = build_manifest(data_root)
    _, _, test_frame = split_manifest(manifest, seed)
    loader = DataLoader(
        ELPVDataset(test_frame, int(checkpoint.get("image_size", 224))),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = build_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    truth, predictions = [], []
    with torch.no_grad():
        for images, targets in loader:
            mean_probability, _ = predict_tta(model, images.to(device))
            truth.extend(targets.numpy().tolist())
            predictions.extend(mean_probability.cpu().numpy().tolist())

    metrics = evaluate_predictions(truth, predictions, threshold, top_fraction)
    metrics.update(
        {
            "device": str(device),
            "architecture": "EfficientNet-B0",
            "test_samples": len(test_frame),
            "split_note": (
                "Deterministic image-level split; module IDs are absent from ELPV labels."
            ),
        }
    )
    metrics_path = Path(metrics_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(
        {"true_probability": truth, "predicted_probability": predictions}
    ).to_csv(metrics_path.parent / "test_predictions.csv", index=False)
    save_evaluation_plots(truth, predictions, metrics, metrics_path.parent)
    return metrics
