# Phase A1.2 · Indian currency dataset acquisition and audit

## Checkout and scope

Verified `feat/currency-recognition` at `083be87` in the relocated checkout. The existing `.venv/bin/python` runs Python 3.11.18. The A1 manifest utility already checks image decodes, exact and perceptual duplicates, class counts, conflicting labels, and reviewed note and session groups. The trainer enables augmentation only for training, and the API's currency switch defaults to disabled. This phase does not change the trainer, service, API, or legacy manifests. [Dataset research](CURRENCY_DATASET_RESEARCH.md) · [Model plan](CURRENCY_MODEL_PLAN.md)

## Source verification

**Primary.** Vidula Meshram, Kailas Patil, Pornpat Thamkrongart and Prawit Chumchu, *Dataset of Indian (Rupees) and Thai (Baht) Banknotes with Annotations*, Mendeley Data v1, published 16 July 2021, DOI `10.17632/2kfz5yc7pt.1`, CC BY 4.0. The deposit reports 2,000 INR and 1,000 Thai images, with training and validation folders and YOLO-format annotations. The authors describe rear-facing mobile camera captures with variations in backgrounds, lighting and folds. The paper describes both sides and rotated views. Local verification of the file contents follows below. Keep attribution, the DOI, a license link, and a description of changes for any sharing. [Deposit](https://data.mendeley.com/datasets/2kfz5yc7pt/1) · [Paper](https://doi.org/10.1016/j.dib.2022.108007) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

| Publisher file metadata | Verified value |
| --- | --- |
| Archive | `Indian_Thai_BankNotes_Dataset.zip` |
| Compressed size | 540,048,820 bytes (about 515 MiB) |
| Publisher SHA-256 | `9bebd989e1af3b9ffb3e2c0bb302601e22579c0e4dbd2bddfdd990f294283919` |
| Official links | [Versioned file metadata](https://data.mendeley.com/public-api/datasets/2kfz5yc7pt/files?folder_id=root&version=1) · [Archive endpoint](https://data.mendeley.com/public-files/datasets/2kfz5yc7pt/files/e8463ff2-e55b-4d48-a985-ddaefbc23595/file_downloaded) |

The portal lists ₹10, ₹20, ₹50, ₹100, ₹200, ₹500 and ₹2000. It lists old and new ₹10, ₹50 and ₹100 and a single ₹20 category. The paper's summary uses a different design breakdown. The inspected archive folder names match the deposit's category list. Counts and annotation findings are reported below.

**Supplement.** Kadam et al.'s January 2023 CC BY 4.0 Mendeley v1 deposit reports 1,786 Indian notes and both ₹20 designs. Revisit it only if the primary audit shows a genuine design or capture gap. Check provenance and overlap before combining sources. No supplementary archive was acquired. [Supplementary deposit](https://data.mendeley.com/datasets/8ckhkssyn3/1)

## Verified acquisition and extraction

The manually downloaded archive matched the publisher exactly at **540,048,820 bytes** and SHA-256 `9bebd989e1af3b9ffb3e2c0bb302601e22579c0e4dbd2bddfdd990f294283919`. All **6,037** ZIP entries passed CRC. Member checks rejected absolute and traversal paths, symlinks, unexpected types and case-insensitive collisions before extraction. The archive contained 37 directories and 6,000 files, totaling 539,867,711 expanded bytes. The local copy was extracted under `ml/datasets/indian_currency_a1/raw/meshram-v1/`, preserving the archive and publisher folders. The `IndianBankNotes/` and `ThaiBankNotes/` trees are distinct. The Thai validation folder is spelled `Vaidation`. Git ignores the archive, extracted data and audit output.

## Measured image distribution

All **3,000 JPEGs decoded at 1024 × 1024**. None were corrupt. Every JPEG had a same-stem annotation and there were no orphan text files. Counts below are folder labels. They are not an exhaustive visual label verification.

| INR | Publisher design folders | Training | Validation | Total |
| --- | --- | ---: | ---: | ---: |
| 10 | Old and new | 320 | 80 | 400 |
| 20 | One folder, older red design in the reviewed sample | 160 | 40 | 200 |
| 50 | Old and new | 320 | 80 | 400 |
| 100 | Old and new | 320 | 80 | 400 |
| 200 | One folder | 160 | 40 | 200 |
| 500 | One folder, newer ₹500 in the reviewed sample | 160 | 40 | 200 |
| 2000 | One folder | 160 | 40 | 200 |
| **Total INR** | **10 folders** | **1,600** | **400** | **2,000** |

THB 20, 50, 100, 500 and 1000 each have 200 images (160 training and 40 validation). There are no missing required INR denominations by folder count. ₹20, ₹200, ₹500 and ₹2000 have half the images of each of ₹10, ₹50 and ₹100. That is a 2:1 image imbalance, with independent physical-note counts still unknown.

## Annotation and visual quality

- All 9,340 nonempty YOLO rows had five fields and normalized box coordinates within image bounds at a `1e-5` edge tolerance. There were **31 empty annotation files** (2 INR, 29 THB). **2,968 files** (1,997 INR, 971 THB) contain at least one `-1` class ID, outside the standard nonnegative YOLO class range. The only nonnegative ID, `2`, occurs 728 times across all ten INR folders. No separate class-map file is present. Neither ID is a reliable denomination label. The `multiple_boxes_review` flag covers 2,496 files and does not establish how many notes are in the frame.
- Sampled contact sheets show both sides, several orientations, folded notes, hands, tight crops, and occasionally multiple notes. Sampled ₹10, ₹50 and ₹100 folders show distinct old and new designs. The 20-image ₹20 sequence sample showed the older red design, with no newer design observed. Exact side counts, old/new proportions and image-level label errors require further visual review. No systematic label corrections were made.
- Reviewed backgrounds include grass, wood, dark surfaces, colorful clutter and hands. Individual captures vary in illumination, but repeated layouts and capture sequences limit independence. Whole-frame mean grayscale was below 64 for 0 INR / 13 THB images, and at least 192 for 34 INR / 16 THB images, on a 0–255 scale. This coarse statistic does not measure low light on the note itself.
- Reviewed Thai samples show real note-like distractors, making them useful hard negatives after visual review and grouping. Only include frames without a supported INR note, hold out uncertain or multi-currency frames, and do not use source-specific backgrounds as a shortcut. Add camera negatives from other sources and settings.

## Duplicate and leakage findings

SHA-256 found **zero byte-identical images**, within or across regions. The existing rotation/mirror-aware DCT and difference hashes flagged **196 candidate pairs** (132 within INR, 63 within THB, one cross-region), spanning **119 non-singleton components**. Four edges cross the publisher split, and 66 components contain more than one region/denomination label. The hash results are heuristic. Similar designs or backgrounds can cause false positives.

Visual comparison independently found matching visible serials for a newer ₹100 pair and a ₹500 pair across training/validation (each category's `_1` and `_161` images). Neither pair appeared in the perceptual match list. These two observed links demonstrate physical-note leakage even when exact hashes differ. Serial values were not exported. No image had EXIF DateTimeOriginal, a complete camera/time capture tuple, or a camera serial. Repeated backgrounds suggest structured acquisition, but they do not identify capture sessions. Other physical-note or session links remain unknown.

No train/validation/test manifests were generated. Grouping the known matches is insufficient to establish independence for the rest of the archive.

## Local review queue

The ignored directory `ml/datasets/indian_currency_a1/audit-meshram-v1-local/` contains `summary.json`, `review_queue.csv`, `near_duplicate_edges.csv` and contact sheets. The queue records paths, source folders, raw annotation IDs and flags. It leaves reviewed side, series, note ID and session ID blank. The two visually verified note links are recorded separately in `observed_note_overlap.csv` without serial values.

Prioritize empty and negative-ID annotations, the cross-region and cross-split pairs, conflicting visual components, and suspected multi-note frames. Verify visible value and side, series, lighting, usability, and evidence-backed note/session groups. Keep uncertain rows out of the candidate split, or conservatively group a suspected same-denomination family when evidence supports it. Use the [A1 preparation utility](../ml/scripts/prepare_currency_manifest.py) on reviewed metadata with `--audit-only` first. Before creating manifests, verify no shared SHA-256, reviewed visual group, note or session keys across splits or with the new independent holdout. Use seed 42 and keep augmentation training-only. The legacy reserved test split was untouched.

## New photographs for Ayushi

Use the following **pilot collection targets**, which do not set deployment acceptance thresholds.

| Collect | Specific target |
| --- | --- |
| Indian notes | **5 distinct development notes and 3 different holdout notes per design.** Cover old and new ₹10, ₹20, ₹50, ₹100, plus newer ₹200, ₹500 and ₹2000. That is 88 physical notes if all 11 designs are obtainable. Prioritize the newer ₹20 first, then ₹200, ₹500 and ₹2000, and cover the reverse of each. Mark unavailable designs explicitly. |
| Six views per note | Front and back in even light, front and back under dim or warm light, and front and back at an oblique angle or with a small, non-obscuring occlusion. This gives 528 positive photos for the full pilot. Rotate between plain and cluttered surfaces. Include worn and creased notes where available. |
| Negatives | **20 photos each** of blank surfaces, fabricated receipts, non-identifying printed documents, blank/dummy cards, everyday objects, foreign banknotes (ideally multiple currencies and not just Thai), and deliberately unusable motion-blurred or badly occluded captures. Target 140 negatives, including at least five per category captured independently for holdout. Tag blur/occlusion as an image-quality rejection slice. |
| Independence | Use distinct physical notes and separate capture sessions for the holdout. Use a second phone or contributor where practical. Keep all views of a note or negative object together and record opaque note and session IDs at capture. Avoid real receipts, IDs, faces, personal documents and exported serials. |

## Verification and training readiness

The existing `.venv/bin/python` passed 6 ML and 218 backend tests (224 total). `pip check` found no broken requirements and `git diff --check` passed. Currency remains disabled. **A2 training is blocked** on reviewed labels and group evidence, representative negatives, reproducible leakage-checked manifests and a separate camera holdout. The current audit demonstrates leakage in the publisher split and cannot quantify its full extent.
