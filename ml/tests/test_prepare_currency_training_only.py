import csv
import hashlib
from pathlib import Path

import pytest
from PIL import Image

from ml.scripts.prepare_currency_training_only import CLASSES, REVIEW_FIELDS, prepare


def write_review(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def reviewed(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    for index, label in enumerate(CLASSES):
        extension = "jpg" if index == 7 else "png"
        path = raw / f"fixture-{index}.{extension}"
        with Image.new("RGB", (12, 12), (index, 80, 120)) as image:
            image.save(path)
        rows.append(dict(path=path.name, label=label, decision="include", source="synthetic",
                         category="example", sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         physical_id="observed-note" if index == 0 else "", session_id=""))
    return raw, rows


def test_training_only_is_reproducible_and_keeps_reviewed_ids(tmp_path, reviewed):
    raw, rows = reviewed
    duplicate = raw / "z-duplicate.png"
    duplicate.write_bytes((raw / rows[0]["path"]).read_bytes())
    rows += [{**rows[0], "path": duplicate.name},
             {**rows[1], "path": "unreviewed.png", "decision": "awaiting_visual_review"}]
    metadata = tmp_path / "review.csv"
    write_review(metadata, rows)
    report = prepare(raw, metadata, tmp_path / "first")
    write_review(metadata, reversed(rows))
    assert prepare(raw, metadata, tmp_path / "second") == report
    assert report["review_decisions"]["redundant_exact_copy"] == 1
    assert report["known_physical_groups"] == 1
    assert report["unknown_session_images"] == 8
    assert {f.name for f in (tmp_path / "first").iterdir()} == {"train.csv", "dataset.json"}
    with (tmp_path / "first/train.csv").open(newline="") as stream:
        manifest = list(csv.DictReader(stream))
    assert all(row["split"] == "train" and not Path(row["path"]).is_absolute() for row in manifest)
    assert manifest[0]["physical_id"] == "observed-note"
    assert manifest[1]["physical_id"] == ""


def test_rejects_changed_image_and_conflicting_bytes(tmp_path, reviewed):
    raw, rows = reviewed
    metadata = tmp_path / "review.csv"
    path = raw / "z-conflict.png"
    path.write_bytes((raw / rows[0]["path"]).read_bytes())
    write_review(metadata, rows + [{**rows[0], "path": path.name, "label": "20", "physical_id": ""}])
    with pytest.raises(ValueError, match="Conflicting labels"):
        prepare(raw, metadata, tmp_path / "out")
    path.write_bytes(b"modified")
    with pytest.raises(ValueError, match="hash does not match"):
        prepare(raw, metadata, tmp_path / "out")
    assert not (tmp_path / "out").exists()
