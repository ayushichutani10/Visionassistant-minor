"""Generate a complete, prioritized visual-review pack from the saved audit."""
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps
from ml.tools.currency_review import BASE

PRIORITY = ("20", "200", "500", "10", "50", "100", "2000", "5", "None")


def build(inventory, reviewed):
    lookup = {row["path"]: row for row in inventory}
    unseen = set(lookup) - set(reviewed)
    assigned = {}
    sizes = {}
    for path in sorted(lookup):
        if path in assigned:
            continue
        cluster = f"C{len(sizes)+1:04d}"
        pending = [path]
        assigned[path] = cluster
        members = []
        while pending:
            current = pending.pop()
            members.append(current)
            for neighbor in lookup[current]["near"] + lookup[current]["exact"]:
                if neighbor in lookup and neighbor not in assigned:
                    assigned[neighbor] = cluster
                    pending.append(neighbor)
        sizes[cluster] = len(members)
    buckets = defaultdict(list)
    for path in unseen:
        row = lookup[path]
        labels = set(row["labels"])
        bucket = next((label for label in PRIORITY if label in labels), "unlabelled")
        cluster = assigned[path]
        external = sum(n not in lookup for n in row["near"] + row["exact"])
        buckets[bucket].append({"path": path, "label_hints": "|".join(sorted(labels)),
                                "cluster": cluster, "cluster_size": sizes[cluster],
                                "prior_matches": external, "flags": "|".join(row["flags"])})
    for bucket in buckets.values():
        bucket.sort(key=lambda row: (row["cluster"], row["path"]))
    return buckets, sizes


def main():
    audit = BASE / "roboflow-audit-local"
    inventory = json.loads((audit / "inventory.json").read_text())
    reviewed = json.loads((audit / "visual-intake.json").read_text())
    buckets, sizes = build(inventory, reviewed)
    out = audit / "remaining-review"
    out.mkdir()
    manifest = []
    for label in (*PRIORITY, "unlabelled"):
        rows = buckets[label]
        for start in range(0, len(rows), 36):
            sheet = f"{label}-{start // 36 + 1:02d}"
            page = Image.new("RGB", (1080, 930), "white")
            draw = ImageDraw.Draw(page)
            draw.text((8, 2), f"Roboflow | annotation bucket {label} | sheet {sheet} | cluster IDs are hash leads", fill="black")
            for slot, row in enumerate(rows[start:start+36], 1):
                x = (slot-1)%6*180
                y = 22+(slot-1)//6*150
                with Image.open(BASE / "raw" / row["path"]) as img:
                    thumb = ImageOps.contain(ImageOps.exif_transpose(img).convert("RGB"), (174, 123))
                    page.paste(thumb, (x+(180-thumb.width)//2, y))
                caption = f'{slot:02d} [{row["label_hints"] or "?"}] {row["cluster"]} x{row["cluster_size"]}'
                draw.text((x+4,y+125),caption,fill="black")
                manifest.append({"sheet":sheet,"slot":slot,"bucket":label,**row})
            page.save(out / f"{sheet}.jpg", quality=90)
    with (out / "index.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    stats = {"rows": len(manifest), "sheets": len({row["sheet"] for row in manifest}),
             "buckets": Counter(row["bucket"] for row in manifest),
             "multi_image_clusters": sum(size > 1 for size in sizes.values()),
             "clustered_images": sum(size for size in sizes.values() if size > 1),
             "largest_cluster": max(sizes.values())}
    (out / "summary.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
