import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import ELPVDataset, build_manifest, split_manifest
from .evaluation import save_evaluation_plots
from .metrics import evaluate_predictions
from .model import build_model, predict_tta


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _make_loader(dataset, batch_size, shuffle, num_workers, device):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )


def run_training(args):
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise ValueError("epochs, patience and batch-size must be positive integers.")
    if args.image_size < 32 or args.num_workers < 0:
        raise ValueError("image-size must be >= 32 and num-workers must be non-negative.")
    if args.lr <= 0 or args.weight_decay < 0:
        raise ValueError("lr must be positive and weight-decay must be non-negative.")
    if not 0 <= args.threshold <= 1 or not 0 < args.top_fraction <= 1:
        raise ValueError("threshold must be in [0, 1] and top-fraction in (0, 1].")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = build_manifest(args.data_root)
    train_frame, validation_frame, test_frame = split_manifest(manifest, args.seed)

    train_loader = _make_loader(
        ELPVDataset(train_frame, args.image_size, train=True),
        args.batch_size,
        True,
        args.num_workers,
        device,
    )
    validation_loader = _make_loader(
        ELPVDataset(validation_frame, args.image_size),
        args.batch_size,
        False,
        args.num_workers,
        device,
    )
    test_loader = _make_loader(
        ELPVDataset(test_frame, args.image_size),
        args.batch_size,
        False,
        args.num_workers,
        device,
    )

    model = build_model(pretrained=not args.no_pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    checkpoint_path = Path(args.checkpoint)
    metrics_path = Path(args.metrics_output)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    best_validation_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    for epoch in range(args.epochs):
        model.train()
        train_losses = []
        for images, targets in tqdm(
            train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}"
        ):
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            logits = model(images).reshape(-1)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        validation_losses = []
        with torch.no_grad():
            for images, targets in validation_loader:
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True).float()
                logits = model(images).reshape(-1)
                validation_losses.append(float(criterion(logits, targets).item()))
        validation_loss = float(np.mean(validation_losses))
        print(
            f"Epoch {epoch + 1}: train_loss={np.mean(train_losses):.4f} "
            f"validation_loss={validation_loss:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_epoch = epoch + 1
            epochs_without_improvement = 0
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "image_size": args.image_size,
                    "architecture": "efficientnet_b0",
                    "best_validation_loss": best_validation_loss,
                    "best_epoch": best_epoch,
                    "seed": args.seed,
                    "label_type": "continuous_defect_probability",
                },
                checkpoint_path,
            )
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= args.patience:
                print(f"Early stopping after {epoch + 1} epochs.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    test_truth, test_predictions = [], []
    with torch.no_grad():
        for images, targets in test_loader:
            images = images.to(device, non_blocking=True)
            mean_probability, _ = predict_tta(model, images)
            test_truth.extend(targets.numpy().tolist())
            test_predictions.extend(mean_probability.cpu().numpy().tolist())

    metrics = evaluate_predictions(
        test_truth,
        test_predictions,
        args.threshold,
        args.top_fraction,
    )
    metrics.update(
        {
            "device": str(device),
            "architecture": "EfficientNet-B0",
            "train_samples": len(train_frame),
            "validation_samples": len(validation_frame),
            "test_samples": len(test_frame),
            "best_epoch": best_epoch,
            "best_validation_loss": best_validation_loss,
            "split_note": (
                "Deterministic stratified image-level split. Dataset does not expose "
                "module IDs, so module-level independence cannot be guaranteed."
            ),
        }
    )
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    predictions_path = metrics_path.parent / "test_predictions.csv"
    import pandas as pd

    pd.DataFrame(
        {"true_probability": test_truth, "predicted_probability": test_predictions}
    ).to_csv(predictions_path, index=False)
    save_evaluation_plots(test_truth, test_predictions, metrics, metrics_path.parent)
    print("\nMeasured test metrics:")
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved checkpoint: {checkpoint_path.resolve()}")
    print(f"Saved metrics: {metrics_path.resolve()}")
    return metrics


def build_parser(add_help=True):
    parser = argparse.ArgumentParser(
        description="Train an EfficientNet-B0 ELPV model.", add_help=add_help
    )
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--top-fraction", type=float, default=0.20)
    parser.add_argument("--checkpoint", default="models/solarguard_efficientnet_b0.pth")
    parser.add_argument("--metrics-output", default="reports/metrics.json")
    parser.add_argument("--no-pretrained", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
