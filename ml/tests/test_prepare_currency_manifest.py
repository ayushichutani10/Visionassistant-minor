import csv
import random
from pathlib import Path

import pytest
from PIL import Image

from ml.scripts.prepare_currency_manifest import CLASSES, normalize_label, prepare


def write_metadata(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("path", "label", "physical_id", "source", "session_id"))
        writer.writerows(rows)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def make_image(path, seed):
    rng = random.Random(seed)
    Image.frombytes("L", (48, 32), rng.randbytes(48 * 32)).save(path)


@pytest.mark.parametrize(("source", "label"), [(" ₹ २० ", "20"), ("INR 500 NEW", "500"),
                                                   ("non-currency", "background"),
                                                   ("foreign currency", "background")])
def test_label_normalization(source, label):
    assert normalize_label(source) == label
    with pytest.raises(ValueError, match="Unsupported label"):
        normalize_label("maybe 200")


def test_prepare_with_reviewed_groups_and_duplicates(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    rows = []
    for label in CLASSES:
        for index in range(5):
            name = f"{label}-{index}.png"
            make_image(raw / name, len(rows))
            rows.append((name, label, f"note-{label}-{index}", "camera", ""))

    (raw / "exact.png").write_bytes((raw / "10-0.png").read_bytes())
    with Image.open(raw / "10-0.png") as original:
        original.transpose(Image.Transpose.ROTATE_180).save(raw / "rotated.png")
    make_image(raw / "back.png", 321)
    make_image(raw / "session.png", 322)
    (raw / "broken.png").write_bytes(b"invalid")
    (raw / "conflict.png").write_bytes((raw / "200-0.png").read_bytes())
    rows += [
        ("exact.png", "10", "unrelated-id", "public", ""),
        ("rotated.png", "10", "variant-id", "public", ""),
        ("back.png", "10", "note-10-0", "camera", "burst"),
        ("session.png", "negative", "background-frame", "camera", "burst"),
        ("broken.png", "10", "broken-id", "camera", ""),
        ("conflict.png", "20", "conflict-id", "public", ""),
    ]
    metadata = tmp_path / "metadata.csv"
    write_metadata(metadata, rows)
    output = tmp_path / "first"
    report = prepare(raw, metadata, output)
    assert report["exact_duplicate_files"] == 2
    assert report["near_duplicate_pairs"] >= 1
    assert report["dispositions"]["unreadable_image"] == 1
    assert report["dispositions"]["label_conflict"] == 2
    assert report["dispositions"]["exact_duplicate"] == 1
    inventory = {row["path"]: row for row in read_rows(output / "inventory.csv")}
    family = [inventory[name] for name in ("10-0.png", "rotated.png", "back.png", "session.png")]
    assert len({(row["group"], row["split"]) for row in family}) == 1
    splits = [read_rows(output / f"{split}.csv") for split in ("train", "validation", "test")]
    for rows_in_split in splits:
        assert {row["label"] for row in rows_in_split} == set(CLASSES)
        assert all(not Path(row["path"]).is_absolute() for row in rows_in_split)
    for key in ("group", "sha256", "physical_id", "session_id", "duplicate_group"):
        assert sum(len({row[key] for row in split if row[key]}) for split in splits) == len({
            row[key] for split in splits for row in split if row[key]
        })
    repeat = tmp_path / "repeat"
    write_metadata(metadata, reversed(rows))
    assert report == prepare(raw, metadata, repeat)
    assert all(path.read_bytes() == (repeat / path.name).read_bytes() for path in output.iterdir())


def test_audit_only_and_reject_unreviewed_or_escaping_paths(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    make_image(raw / "note.png", 35)
    metadata = tmp_path / "metadata.csv"
    write_metadata(metadata, [("note.png", "10", "", "camera", "")])
    with pytest.raises(ValueError, match="Missing reviewed"):
        prepare(raw, metadata, tmp_path / "out", audit_only=True)
    link = raw / "link.csv"
    link.symlink_to(metadata)
    write_metadata(metadata, [("link.csv", "10", "n1", "camera", "")])
    with pytest.raises(ValueError, match="inside the image root"):
        prepare(raw, metadata, tmp_path / "out", audit_only=True)

    write_metadata(metadata, [("note.png", "10", "n1", "camera", "")])
    assert prepare(raw, metadata, tmp_path / "out", audit_only=True)["classes"]["10"]["eligible"] == 1
    assert not (tmp_path / "out" / "train.csv").exists()
    with pytest.raises(ValueError, match="too few independent groups"):
        prepare(raw, metadata, tmp_path / "split")
    assert not (tmp_path / "split").exists()
