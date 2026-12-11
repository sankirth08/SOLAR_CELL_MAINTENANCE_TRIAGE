import math
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
LABEL_EXTS = {".csv", ".txt", ".dat"}


def _parse_annotation_file(path):
    first_line = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    if not first_line:
        return None

    if "," in first_line[0]:
        try:
            frame = pd.read_csv(path)
            frame.columns = [
                re.sub(r"\W+", "_", str(column).strip().lower()).strip("_")
                for column in frame.columns
            ]
            filename_col = next(
                (name for name in frame if any(key in name for key in ("image", "file", "path", "name"))),
                None,
            )
            probability_col = next(
                (name for name in frame if any(key in name for key in ("prob", "label", "defect", "target"))),
                None,
            )
            type_col = next((name for name in frame if "type" in name), None)
            if filename_col and probability_col:
                return pd.DataFrame(
                    {
                        "filename": frame[filename_col].astype(str),
                        "probability": pd.to_numeric(frame[probability_col], errors="coerce"),
                        "module_type": frame[type_col].astype(str) if type_col else "unknown",
                    }
                ).dropna(subset=["probability"])
        except (pd.errors.ParserError, UnicodeDecodeError):
            pass

    try:
        frame = pd.read_csv(path, sep=r"\s+", header=None, comment="#", engine="python")
    except (pd.errors.ParserError, UnicodeDecodeError):
        return None
    if frame.shape[1] < 2:
        return None

    parsed = pd.DataFrame(
        {
            "filename": frame.iloc[:, 0].astype(str),
            "probability": pd.to_numeric(frame.iloc[:, 1], errors="coerce"),
            "module_type": frame.iloc[:, 2].astype(str) if frame.shape[1] >= 3 else "unknown",
        }
    ).dropna(subset=["probability"])
    if parsed.empty or not parsed["probability"].between(0, 1).all():
        return None
    return parsed


def _annotation_candidates(root):
    candidates = []
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in LABEL_EXTS:
            candidates.append(path)
    return sorted(
        candidates,
        key=lambda path: (
            0 if path.name.lower() in {"labels.csv", "labels.txt"} else 1,
            len(path.parts),
            str(path).lower(),
        ),
    )


def load_annotations(data_root):
    """Load ELPV's continuous defect-probability annotations and module type."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root.resolve()}")

    for path in _annotation_candidates(root):
        annotations = _parse_annotation_file(path)
        if annotations is not None and not annotations.empty:
            annotations["filename"] = annotations["filename"].str.strip()
            annotations["module_type"] = annotations["module_type"].str.strip().str.lower()
            annotations = annotations[
                annotations["probability"].between(0, 1)
            ].reset_index(drop=True)
            if not annotations.empty:
                return annotations, path
    raise FileNotFoundError(
        f"No readable label file with image paths and probabilities was found under {root.resolve()}."
    )


def _resolve_image(raw_name, label_path, images_by_name):
    normalized = raw_name.strip().replace("\\", "/").lstrip("./")
    direct_path = (label_path.parent / Path(normalized)).resolve()
    if direct_path.is_file() and direct_path.suffix.lower() in IMAGE_EXTS:
        return direct_path
    return images_by_name.get(Path(normalized).name)


def build_manifest(data_root):
    """Pair labels with one matching image tree; report unmatched and unreadable files."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root.resolve()}")

    all_images = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    ]

    images_by_name = {}
    for path in all_images:
        images_by_name.setdefault(path.name.lower(), path.resolve())

    best = None
    for label_path in _annotation_candidates(root):
        annotations = _parse_annotation_file(label_path)
        if annotations is None or annotations.empty:
            continue
        annotations["filename"] = annotations["filename"].str.strip()
        annotations["module_type"] = annotations["module_type"].str.strip().str.lower()
        annotations = annotations[annotations["probability"].between(0, 1)].copy()
        matched = []
        unmatched = []
        direct_matches = 0
        for row in annotations.itertuples(index=False):
            image_path = _resolve_image(row.filename, label_path, images_by_name)
            if image_path is None:
                unmatched.append(row.filename)
                continue
            if image_path.parent == (label_path.parent / "images").resolve():
                direct_matches += 1
            matched.append(
                {
                    "filename": str(image_path),
                    "image_name": image_path.name,
                    "probability": float(row.probability),
                    "module_type": str(row.module_type),
                }
            )
        rank = (len(matched), direct_matches, -len(label_path.parts))
        if best is None or rank > best[0]:
            best = (rank, label_path, matched, unmatched)

    if best is None:
        raise FileNotFoundError(
            f"No readable label file with image paths and probabilities was found under {root.resolve()}."
        )

    _, label_path, rows, unmatched = best
    columns = ["filename", "image_name", "probability", "module_type"]
    manifest = (
        pd.DataFrame(rows, columns=columns)
        .drop_duplicates(subset=["filename"])
        .reset_index(drop=True)
    )
    corrupt = []
    valid_rows = []
    for row in manifest.to_dict("records"):
        try:
            encoded = np.fromfile(row["filename"], dtype=np.uint8)
            if encoded.size == 0 or cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED) is None:
                raise ValueError("OpenCV could not decode the image.")
            valid_rows.append(row)
        except (OSError, cv2.error, ValueError):
            corrupt.append(row["filename"])
    manifest = pd.DataFrame(valid_rows, columns=manifest.columns)

    image_dir = label_path.parent / "images"
    if not image_dir.is_dir() and not manifest.empty:
        image_dir = Path(manifest.iloc[0]["filename"]).parent

    score_counts = {
        str(float(score)): int(count)
        for score, count in manifest["probability"].value_counts().sort_index().items()
    }
    type_counts = {
        str(module_type): int(count)
        for module_type, count in manifest["module_type"].value_counts(dropna=False).sort_index().items()
    }
    summary = {
        "data_root": str(root.resolve()),
        "image_dir": str(image_dir.resolve()),
        "label_file": str(label_path.resolve()),
        "total_images_in_selected_tree": int(
            sum(1 for path in image_dir.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTS)
        ),
        "annotation_rows": int(len(rows) + len(unmatched)),
        "matched_images": int(len(rows)),
        "valid_labeled_images": int(len(manifest)),
        "missing_image_annotations": int(len(unmatched)),
        "corrupt_images": int(len(corrupt)),
        "unmatched_labels": unmatched,
        "corrupt_image_paths": corrupt,
        "defect_probability_counts": score_counts,
        "module_type_counts": type_counts,
        "available_defect_categories": [],
        "note": (
            "ELPV provides continuous defect-probability scores and mono/poly module type; "
            "it does not provide named defect categories or severity ground truth."
        ),
    }
    manifest.attrs["image_dir"] = str(image_dir.resolve())
    manifest.attrs["label_file"] = str(label_path.resolve())
    manifest.attrs["summary"] = summary
    manifest.attrs["unmatched_labels"] = unmatched
    manifest.attrs["corrupt_images"] = corrupt
    return manifest


def split_manifest(manifest, seed=42):
    if len(manifest) < 10:
        raise ValueError(f"At least 10 labeled images are required; found {len(manifest)}.")

    strata = (
        manifest["module_type"].astype(str)
        + "_"
        + manifest["probability"].round(6).astype(str)
    )
    stratify = strata if _supports_stratification(strata, 0.30) else None
    train_frame, remainder = train_test_split(
        manifest,
        test_size=0.30,
        random_state=seed,
        stratify=stratify,
    )
    remainder_strata = (
        remainder["module_type"].astype(str)
        + "_"
        + remainder["probability"].round(6).astype(str)
    )
    remainder_stratify = (
        remainder_strata
        if _supports_stratification(remainder_strata, 0.50)
        else None
    )
    validation_frame, test_frame = train_test_split(
        remainder,
        test_size=0.50,
        random_state=seed,
        stratify=remainder_stratify,
    )
    return train_frame, validation_frame, test_frame


def _supports_stratification(labels, test_size):
    counts = labels.value_counts()
    test_count = math.ceil(len(labels) * test_size)
    train_count = len(labels) - test_count
    return (
        counts.min() >= 2
        and len(counts) <= test_count
        and len(counts) <= train_count
    )


def make_transform(image_size=224, train=False):
    operations = [
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((image_size, image_size)),
    ]
    if train:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.RandomRotation(8),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    return transforms.Compose(operations)


class ELPVDataset(Dataset):
    def __init__(self, frame, image_size=224, train=False):
        self.frame = frame.reset_index(drop=True)
        self.transform = make_transform(image_size, train)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.filename) as image:
            tensor = self.transform(image.convert("L"))
        return tensor, np.float32(row.probability)
