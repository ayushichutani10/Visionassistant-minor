from ml.tools.roboflow_screen import build


def test_reviewed_images_still_link_unscreened_duplicate_candidates():
    def row(name, labels, near):
        return {"path": name, "labels": labels, "near": near, "exact": [], "flags": []}

    inventory = [
        row("old", ["20"], ["a", "b"]),
        row("a", ["500", "20"], ["old", "prior/outside.jpg"]),
        row("b", ["500"], ["old"]),
        row("c", [], []),
    ]
    buckets, sizes = build(inventory, {"old"})
    assert set(buckets) == {"20", "500", "unlabelled"}
    a = buckets["20"][0]
    b = buckets["500"][0]
    assert a["cluster"] == b["cluster"]
    assert a["cluster_size"] == sizes[a["cluster"]] == 3
    assert a["prior_matches"] == 1
    assert buckets["unlabelled"][0]["path"] == "c"
