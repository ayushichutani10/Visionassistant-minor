# Indian currency dataset preparation

## Archive and original dataset

The downloaded ZIP passed its CRC check. All 4,002 archived files already existed under `ml/datasets/indian_currency/raw/Indian currency dataset v1/` and matched the archived sizes and CRCs. No files needed extraction or repair, and there were no extra files. The uncompressed archive occupies 2,548,214,580 bytes (2.37 GiB). Approximately 22.2 GiB was available on the destination volume. The archive and raw images were preserved.

The source has 3,566 training images, 345 validation images and 91 test images without class directories. Pillow verified and decoded all 4,002 images. It identified 3,980 JPEGs and 22 PNGs, all with a `.jpg` extension. One malformed EXIF data warning occurred during the audit, with zero failed pixel decodes. EXIF-oriented widths ranged from 117 to 6,000 pixels (median 1,200) and heights from 89 to 4,608 (median 1,280). The most common dimensions were 3,000 × 4,000 (1,030 images).

## Class distribution

| Class | Original train | Original validation | Original labeled total | New train | New validation | New test | Retained |
|---|---:|---:|---:|---:|---:|---:|---:|
| ₹10 | 448 | 45 | 493 | 323 | 69 | 69 | 461 |
| ₹20 | 450 | 45 | 495 | 322 | 69 | 69 | 460 |
| ₹50 | 450 | 45 | 495 | 319 | 68 | 68 | 455 |
| ₹100 | 450 | 45 | 495 | 290 | 62 | 62 | 414 |
| ₹200 | 500 | 45 | 545 | 223 | 48 | 48 | 319 |
| ₹500 | 437 | 45 | 482 | 280 | 70 | 56 | 406 |
| ₹2000 | 438 | 45 | 483 | 290 | 88 | 53 | 431 |
| Background | 393 | 30 | 423 | 281 | 60 | 60 | 401 |
| **Total** | **3,566** | **345** | **3,911** | **2,328** | **534** | **485** | **3,347** |

The largest-to-smallest class ratio went from 1.29:1 among original labeled files to 1.45:1 after cleaning. The final split is **69.55% / 15.95% / 14.49%**. Capture grouping takes priority over matching class ratios exactly, especially for ₹500 and ₹2000.

![Original and prepared class distributions](currency_class_distribution.png)

The [aggregate statistics JSON](currency_aggregate_statistics.json) contains the machine-readable counts. Running the preparation script generates two local sample grids, `currency_class_grid.jpg` and `currency_original_test_grid.jpg`. Git ignores both grids.

## Labels, sides and augmentation

- A thumbnail audit of all 423 labeled background files confirmed nine visible ₹50 banknote images. They are recorded in `ml/scripts/currency_label_review.csv` and excluded. The background set includes stock tabletop images, textures, scenery, screenshots and camera captures. There was no exhaustive manual denomination audit.
- The original test folder has no class labels. All 91 test images match a labeled file by SHA-256, with one unique folder class per image. Only 84 share an identical basename with a labeled file. Their original folder classes can be recovered by exact matching, subject to source label quality. The original test folder provides zero independent evaluation images. All 91 files were withheld and the matching evidence is in `original_test_audit.csv`.
- Both faces appear in the reviewed source samples for all seven denominations. Examples below are evidence of coverage in the source only. Complete side counts and split-level side balance remain unknown.

| Class | Front example | Reverse example |
|---|---|---|
| ₹10 | `10__175.jpg` | `10__247.jpg` |
| ₹20 | `20__39.jpg` | `20__319.jpg` |
| ₹50 | `50__175.jpg` | `50__130.jpg` |
| ₹100 | `100__39.jpg` | `100__319.jpg` |
| ₹200 | `200.__39.jpg` | `200.__319.jpg` |
| ₹500 | `500__93.jpg` | `500__39.jpg` |
| ₹2000 | `2000__205.jpg` | `2000__39.jpg` |

The source includes repeated crops, watermarked or framed variants, and visually similar capture sequences. Nine perceptual pairs matched through a right-angle rotation or mirror transform. These observations cannot establish which files came from an augmentation pipeline. The preparation workflow creates no augmented training images.

## Duplicate handling and remaining leakage risk

| Finding | Count |
|---|---:|
| Exact SHA-256 groups with multiple files | 457 |
| Exact duplicate files beyond the first copy | 570 |
| Exact groups spanning original splits | 230 |
| Exact groups shared by original training and validation | 145 |
| Exact groups with conflicting labels | 11 |
| Perceptual candidate pairs, among distinct SHA-256 values | 978 |
| Perceptual components with multiple SHA-256 values | 225 |
| Perceptual components spanning original splits | 91 |
| Duplicate components with conflicting labels | 25 |

The exact label conflicts comprised nine ₹50/background groups, one ₹20/₹200 group and one ₹20/₹2000 group. The perceptual detector uses a 63-bit DCT hash and 64-bit difference hash. Both Hamming distances must meet their respective thresholds of 8 and 10 under the same rotation or mirror comparison. Connected components can join visually distinct images through a chain of matches. The candidates are heuristic and include possible false positives.

The workflow withheld 655 rows from the manifests. This includes 91 unlabeled source-test files, 435 redundant copies among eligible labeled files, 120 rows in conflicting components and nine manually flagged background rows. These are disjoint disposition counts. Same-label perceptual variants remain together in the prepared splits. Raw images were retained.

Usable capture timestamps and camera make/model were available for 2,204 files. Within each normalized make/model, adjacent timestamps at most 30 seconds apart linked likely bursts. This merged 1,381 visual components into broader split groups. The largest retained group contains 189 images. The final train, validation and test sets contain 974, 251 and 306 groups respectively. Verification found zero shared groups or SHA-256 values between new splits and zero cross-split edges among 833 retained perceptual candidate pairs.

The prepared test split is an internal holdout. Camera make/model and time are proxies for capture sessions. The archive lacks verified camera-instance, collector, and physical-note IDs. The same note may appear on both faces, in different bursts, or in heavily cropped versions and still cross splits. Unrecognized edits, shared scenes and stock-photo source overlap remain possible.

## Provenance and training use

The source is Vishal Mane’s *Indian Currency Note images dataset 2020* on Kaggle, listed as CC0 in the project’s dataset information. The sampled images include apparent third-party stock watermarks and published graphics. The archive provides no per-image origin or rights record. Confirm provenance before redistributing images or using the dataset beyond internal experimentation. [Kaggle dataset](https://www.kaggle.com/datasets/vishalmane109/indian-currency-note-images-dataset-2020)

The manifests are ready for an internal MobileNetV3-Small baseline. Resolve each `path` relative to the dataset root passed as `--raw`. Decode by content, apply EXIF orientation, and convert to RGB. Use a consistent evaluation transform and apply label-preserving augmentation only to training. Inspect per-class precision, recall and the confusion matrix, especially background false positives and ₹200 recall. Build a separate real-camera holdout with independently captured notes and backgrounds, explicit front/reverse and session labels, and stronger negative examples before drawing deployment conclusions.

## Reproduction

Run from the repository root. The extraction receipt, manifests, image inventory, exact-hash references, near-match table and machine-readable summary are under `ml/datasets/indian_currency/processed/`. The preparation step uses the existing Pillow, NumPy, OpenCV and Matplotlib installations.

```sh
.venv/bin/python ml/scripts/extract_currency.py
.venv/bin/python ml/scripts/prepare_currency.py --seed 42
.venv/bin/python -m pytest backend/tests -q
```

An independent preparation run at seed 42 produced byte-identical manifests, inventory, audit tables, summary, chart and grids. The backend regression suite passed all 70 tests.
