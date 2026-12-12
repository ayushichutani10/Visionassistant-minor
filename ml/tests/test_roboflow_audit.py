from zipfile import ZipFile

import pytest

from ml.tools.roboflow_audit import compare, extract, parse_annotations


def test_polygons_and_boxes_are_hints_and_none_is_not_background():
    labels, flags = parse_annotations("2 .1 .2 .7 .2 .4 1.01\n8 .2 .3 .4 .5\ninvalid")
    assert labels == ["20", "None"]
    assert set(flags) == {"polygon", "box", "coordinates_out_of_range", "multiple_annotations",
                          "malformed_annotation"}
    assert parse_annotations("") == ([], ["no_supported_annotation"])


def test_zip_rejects_traversal_before_creating_output(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with ZipFile(archive, "w") as bundle:
        bundle.writestr("train/images/../../escaped.jpg", b"bad")
    target = tmp_path / "extracted"
    with pytest.raises(ValueError, match="Unexpected ZIP member"):
        extract(archive, target)
    assert not target.exists()


def test_reference_and_internal_hash_matches_are_distinguished():
    original = ((0, 0),) * 8
    rotated = (((1 << 64) - 1, (1 << 64) - 1),) + ((0, 0),) * 7
    candidates = [("train/a", "same", original)]
    result = compare(candidates, candidates + [
        ("valid/duplicate", "same", original), ("prior/candidate", "different", rotated)
    ])
    assert result == {"train/a": (["valid/duplicate"], ["prior/candidate"])}
