import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from PIL import Image

from .data import build_manifest
from .evaluation import evaluate_checkpoint
from .train import build_parser as build_training_parser
from .train import run_training


def _inspect(data_root, summary_output):
    manifest = build_manifest(data_root)
    summary = manifest.attrs["summary"]
    output = Path(summary_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Dataset root: {summary['data_root']}")
    print(f"Image directory: {summary['image_dir']}")
    print(f"Annotation file: {summary['label_file']}")
    print(f"Images in selected image folder: {summary['total_images_in_selected_tree']}")
    print(f"Annotation rows: {summary['annotation_rows']}")
    print(f"Valid labeled images: {summary['valid_labeled_images']}")
    print(f"Missing image annotations: {summary['missing_image_annotations']}")
    print(f"Corrupt labeled images: {summary['corrupt_images']}")
    print("\nELPV defect-probability distribution:")
    for score, count in summary["defect_probability_counts"].items():
        print(f"  {score}: {count}")
    print("\nModule type distribution:")
    for module_type, count in summary["module_type_counts"].items():
        print(f"  {module_type}: {count}")
    print(f"\nNamed defect categories provided: {summary['available_defect_categories']}")
    print(summary["note"])
    print(f"\nDataset summary written to: {output.resolve()}")


def _visualize(data_root, output_path):
    manifest = build_manifest(data_root)
    sample = manifest.sample(min(9, len(manifest)), random_state=42)
    figure, axes = plt.subplots(3, 3, figsize=(9, 9))
    for axis in axes.flat:
        axis.axis("off")
    for axis, (_, row) in zip(axes.flat, sample.iterrows()):
        with Image.open(row.filename) as image:
            axis.imshow(image.convert("L"), cmap="gray")
        axis.set_title(f"ELPV defect probability = {row.probability:.2f}")
        axis.axis("off")
    figure.suptitle("ELPV sample images and soft annotation scores")
    figure.tight_layout()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)
    plt.close(figure)
    print(f"Visualization written to: {output.resolve()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="SolarGuard AI dataset and model utilities.")
    commands = parser.add_subparsers(dest="command", required=True)

    inspect_parser = commands.add_parser("inspect", help="Inspect images and ELPV annotations.")
    inspect_parser.add_argument("--data-root", default="data/raw")
    inspect_parser.add_argument("--summary-output", default="reports/dataset_summary.json")

    visualize_parser = commands.add_parser("visualize", help="Create a labeled image montage.")
    visualize_parser.add_argument("--data-root", default="data/raw")
    visualize_parser.add_argument("--output", default="reports/figures/samples.png")

    commands.add_parser(
        "train",
        help="Train EfficientNet-B0.",
        parents=[build_training_parser(add_help=False)],
    )

    evaluate_parser = commands.add_parser("evaluate", help="Evaluate a saved checkpoint.")
    evaluate_parser.add_argument("--data-root", default="data/raw")
    evaluate_parser.add_argument(
        "--checkpoint", default="models/solarguard_efficientnet_b0.pth"
    )
    evaluate_parser.add_argument("--metrics-output", default="reports/metrics.json")
    evaluate_parser.add_argument("--seed", type=int, default=42)
    evaluate_parser.add_argument("--threshold", type=float, default=0.5)
    evaluate_parser.add_argument("--top-fraction", type=float, default=0.20)
    evaluate_parser.add_argument("--batch-size", type=int, default=16)

    args = parser.parse_args(argv)
    if args.command == "inspect":
        _inspect(args.data_root, args.summary_output)
    elif args.command == "visualize":
        _visualize(args.data_root, args.output)
    elif args.command == "train":
        run_training(args)
    elif args.command == "evaluate":
        metrics = evaluate_checkpoint(
            data_root=args.data_root,
            checkpoint_path=args.checkpoint,
            metrics_path=args.metrics_output,
            seed=args.seed,
            threshold=args.threshold,
            top_fraction=args.top_fraction,
            batch_size=args.batch_size,
        )
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
