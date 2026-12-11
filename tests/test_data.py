from PIL import Image

from src.solarguard.data import build_manifest, split_manifest


def test_build_manifest_reads_elpv_whitespace_labels_and_reports_corruption(tmp_path):
    data_dir = tmp_path / "source" / "elpv_dataset" / "data"
    image_dir = data_dir / "images"
    image_dir.mkdir(parents=True)
    Image.new("L", (16, 16), color=90).save(image_dir / "cell0001.png")
    (image_dir / "cell0002.png").write_text("not an image", encoding="utf-8")
    (data_dir / "labels.csv").write_text(
        "images/cell0001.png 0.333333333333333 mono\n"
        "images/cell0002.png 1.0 poly\n"
        "images/missing.png 0.0 mono\n",
        encoding="utf-8",
    )

    manifest = build_manifest(tmp_path)
    summary = manifest.attrs["summary"]

    assert len(manifest) == 1
    assert manifest.iloc[0]["probability"] == 0.333333333333333
    assert summary["annotation_rows"] == 3
    assert summary["missing_image_annotations"] == 1
    assert summary["corrupt_images"] == 1
    assert summary["module_type_counts"] == {"mono": 1}
    assert summary["available_defect_categories"] == []


def test_split_manifest_keeps_images_in_exactly_one_split():
    import pandas as pd

    rows = [
        {
            "filename": str(index),
            "probability": [0.0, 1 / 3, 2 / 3, 1.0][index % 4],
            "module_type": ["mono", "poly"][index % 2],
        }
        for index in range(40)
    ]
    train, validation, test = split_manifest(pd.DataFrame(rows), seed=12)
    identifiers = [set(frame["filename"]) for frame in (train, validation, test)]

    assert not identifiers[0] & identifiers[1]
    assert not identifiers[0] & identifiers[2]
    assert not identifiers[1] & identifiers[2]
    assert sum(map(len, identifiers)) == len(rows)


def test_build_manifest_reports_missing_images_even_when_image_folder_is_empty(tmp_path):
    data_dir = tmp_path / "source" / "data"
    data_dir.mkdir(parents=True)
    (data_dir / "labels.csv").write_text(
        "images/missing.png 1.0 mono\n",
        encoding="utf-8",
    )

    manifest = build_manifest(tmp_path)

    assert manifest.empty
    assert manifest.attrs["summary"]["missing_image_annotations"] == 1
    assert manifest.attrs["summary"]["valid_labeled_images"] == 0
