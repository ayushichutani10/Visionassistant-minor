# Phase A1 · Indian banknote datasets

## Existing project

Phase 3.8 already contains a provisional MobileNetV3-Small service with seven denomination labels and a background class. The FastAPI configuration disables it by default. The service loads a compatible local checkpoint lazily and returns the existing recognized or rejected result. Low score, a small lead over the second class, and background are separate rejection reasons. Existing currency tests exercise the flag, scoring, checkpoint handling, routing and API compatibility. The handover documents isolated smoke testing. No service, tests, API, or frontend files were altered. [API contract](API_CONTRACT.md)

The original Kaggle workflow already validates and hashes images, groups likely duplicates and bursts, and emits split manifests and reports. The new manifest-based workflow reuses its fingerprints and split allocator and adds reviewed note IDs for multiple sources. `ml/datasets/`, `ml/models/`, and `ml/notebooks/` have tracked placeholders. Dataset contents, ZIP archives and common checkpoint extensions are ignored. Preparation uses the existing Pillow, NumPy and OpenCV pins, with pytest for fixtures. No notebook or model is needed. [Historical dataset audit](../ml/reports/currency_dataset_report.md)

## Candidate sources

Counts for newly researched sources come from publisher listings or accompanying papers. Archives were not downloaded in A1, so independent note counts, file-level duplicates and image quality remain unverified for those sources.

| Source and access | Coverage and constraints | Camera suitability |
| --- | --- | --- |
| **Meshram et al., Mendeley v1**, published download, CC BY 4.0 | 2,000 INR and 1,000 Thai photos. All seven INR denominations, 10 Indian design categories. The paper reports 200 images per design category, so denominations with multiple categories are overrepresented after collapsing labels. Paper and repository differ on some category names. Verify the actual annotation map and series before labeling. Both sides and rotated views are documented. | Phone images, folded or occluded notes, varied lighting and clutter, with 1,024 × 1,024 images reported in the paper. YOLO annotations can help audit visibility. Multiple views can share a physical note. Neither the published 80:20 partition nor Thai photos alone establish a realistic holdout. Thai images may be reviewed as unknown-currency negatives. [Deposit](https://data.mendeley.com/datasets/2kfz5yc7pt/1) · [Paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC8907680/) |
| **Mendeley Indian Currency Dataset v1**, published download, CC BY 4.0 | 1,786 images, counts in order ₹10/20/50/100/200/500/2000 are 215/331/272/301/205/223/239. Publisher lists old and new for ₹10–₹100, newer designs for the other three. Front/back balance, dimensions, blur, and duplicate rates are unspecified. | Mobile camera, varied backgrounds, light and angles, no reported augmentation. Useful supplement after overlap and series audit. [Deposit](https://data.mendeley.com/datasets/8ckhkssyn3/1) |
| **Vishal Mane, Kaggle 2020**, listing accessible, archive availability and listing license not independently rechecked | Historical repo audit found 4,002 files with all seven target labels plus background. It records a CC0 listing but also visible third-party watermarks and no per-image rights record. It found uneven class counts, 570 extra exact copies, and that all 91 original test images were byte-identical to labeled images. Design and side coverage were not exhaustively labeled. | Historical audit found mixed sources and sizes, repeated crops, and mislabeled negatives. Retain as a legacy comparator only after rights review. Lighting and capture independence are insufficiently characterized for field validation. [Listing](https://www.kaggle.com/datasets/vishalmane109/indian-currency-note-images-dataset-2020) · [Historical audit](../ml/reports/currency_dataset_report.md) |

Start with **Meshram et al.** for annotated, varied images and documented views. Use the 1,786-image Mendeley source selectively if the audit confirms distinct samples and fills side or design gaps. Record citation, version, source URL, license, any changes and access date in a local provenance ledger. Review underlying image rights before sharing assets. A source license is not a proof of third-party rights. Treat ₹2000 as a visual class. Do not infer validity, exchangeability, or authenticity from an image. [RBI withdrawal circular](https://www.rbi.org.in/Scripts/NotificationUser.aspx?Id=13476)

## Manual acquisition and preparation

1. Open the publisher pages and verify the license on the selected version. Estimate compressed and extracted space before selecting **Download All**. Start with one source. Keep raw files unchanged under ignored `ml/datasets/indian_currency_a1/raw/` in separate source folders. Record archive SHA-256 (macOS `shasum -a 256`). Check archive integrity and file names before extracting. Do not import the existing project's reserved split.
2. Review source class maps and labels. Group original and derived frames, flips, both sides, and repeated shots of the same physical note. Use global pseudonymous IDs across sources. When identity cannot be established, use a single conservative ID for a suspected same-denomination family, or hold its rows out of the manifest. An independent holdout should use newly collected notes, devices and sessions with known IDs. Preserve source design, side and lighting in a separate local review ledger for slice metrics.
3. Write UTF-8 `ml/datasets/indian_currency_a1/metadata.csv`. Paths resolve relative to the raw root. Use one row per selected image with `path,label,physical_id,source,session_id`. The last column is optional. Give negatives a reviewed scene/object ID, and use the same ID across repeated shots. Give session IDs a global namespace. Avoid serial numbers, names, identifying EXIF exports and absolute locations in the ledger. Explicitly label foreign banknotes, unsupported denominations, coins, receipts, screens and empty scenes as `background`, `unknown` or `non-currency` after review. Never treat an unreadable or unlabeled file as a negative.

```csv
path,label,physical_id,source,session_id
camera/front.jpg,INR 20 new,note-021,camera,session-a
camera/reverse.jpg,20,note-021,camera,session-a
camera/receipt.jpg,non-currency,scene-015,camera,session-a
```

Run from the repository root using the existing backend environment. Use a new output directory each time.

```sh
data=ml/datasets/indian_currency_a1
.venv/bin/python -m ml.scripts.prepare_currency_manifest --raw "$data/raw" \
  --metadata "$data/metadata.csv" --output "$data/audit-v1" --audit-only
.venv/bin/python -m ml.scripts.prepare_currency_manifest --raw "$data/raw" \
  --metadata "$data/metadata.csv" --output "$data/splits-v1" --seed 42
.venv/bin/python -m pytest ml/tests -q
```

The tool reads one image at a time, verifies and decodes JPEG/PNG/WebP, hashes bytes and finds perceptual candidates using the existing DCT/difference hash pair. It withholds corrupt or unsupported images and duplicate components with conflicting labels, and keeps one copy of same-label exact duplicates. Physical IDs, session IDs, and visual matches form transitive split groups. The seeded allocator targets 70/15/15 by class and refuses unsupported three-way allocations. The tool writes inventory and counts plus training-compatible split CSVs without copying images. It neither writes nor applies augmentation. A fixed seed gives repeatable outputs for unchanged reviewed sources.

Review the inventory and group sizes, including negative and series coverage, before freezing manifests. Visual matching can join different physical notes and miss new perspectives, front/back pairs or shared captures. It compares candidate image hashes pairwise, so keep the first CPU run small. A1 verifies the pipeline with synthetic fixtures. Public archives and real capture IDs still need review before A2 model comparison.
