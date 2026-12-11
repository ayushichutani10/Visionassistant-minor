# Phase A1.4 · Currency training readiness

The dataset is prepared for a CPU-only development smoke batch. The existing trainer requires a separate `validation.csv` even in smoke mode. A validation-backed training run remains blocked. [Model plan](CURRENCY_MODEL_PLAN.md) · [Acquisition audit](CURRENCY_DATASET_AUDIT.md) · [Recovery evidence](CURRENCY_DATASET_RECOVERY.md)

## Primary review and measured counts

Screened all 2,000 INR and 1,000 THB inventory rows using the prior decode, exact-hash, perceptual and ORB audit records. Used seed 42 to choose 160 additional INR and 40 THB frames from low-risk rows for direct visual triage. Accepted images had a readable denomination or clear denomination/design cues and a usable single-note view. Also retained seven previously confirmed images in their three verified physical-note groups. The publisher's YOLO annotations were not used. This is a conservative reviewed subset. No claim is made that frames awaiting review are invalid or valid.

| INR denomination | 10 | 20 | 50 | 100 | 200 | 500 | 2000 | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Usable development images | 21 | 9 | 26 | 27 | 9 | 12 | 10 | **114** |

Of the remaining 1,886 INR images, 31 were withheld for visible multi-note content, 22 for heavy occlusion, 169 for unresolved group risk, and 1,664 await visual review. The last bucket includes visibly inconclusive samples and images that were not sampled. The retained ₹20 examples are the older design. None of the reviewed folders establishes session independence.

### Development negatives

| Category | Images |
| --- | ---: |
| Reviewed Thai currency | 29 |
| Household objects from Commons | 2 |
| Blank surfaces | 4 |
| Dummy cards | 4 |
| Fictional receipts | 4 |
| Printed text | 7 |
| Geometric smoke fixture | 1 |
| **Total** | **51** |

The Commons images are CC0 originals, resized and re-encoded without metadata. The printed-text count includes three existing generated English, Hindi and Tamil fixtures, and there are 16 new generated scenes across four categories. No real receipts, card numbers or identifying documents were used. These negatives are development data. Thai images and generated layouts do not substitute for independently captured negatives. [Blank book on a table, Trey Jones](https://commons.wikimedia.org/wiki/File:Blank_book_on_a_table.jpg) · [Light bulb and keys on table, Aphiwat chuangchoem](https://commons.wikimedia.org/wiki/File:Light_bulb_and_keys_on_table.jpg)

## Newer ₹20 acquisition

The official Kadam v1 ₹20 folder lists 331 files totaling 1,617,526,871 individual bytes. Its filenames identify captures rather than designs. Two bounded per-file HTTP attempts returned 403, so no supplementary image was acquired or visually audited. No bulk download was attempted.

Open the deposit, select **Files → 20**, and preview individual images. Pick newer greenish-yellow ₹20 views with the Ellora Caves reverse or the corresponding front design. Start with both sides and varied backgrounds, selecting different apparent notes and avoiding consecutive shots with the same burst name. Save the chosen files under ignored `ml/datasets/indian_currency_a1/raw/kadam-v1/20/`. Keep each original filename and use its published SHA-256 in the local ledger. Compare the downloaded hashes against primary and supplementary hashes, compare perceptual candidates, then validate denomination, design and review note overlap. A filename sequence does not establish a capture session. Add only reviewed images to a fresh training manifest. [RBI design reference](https://www.rbi.org.in/cw/rupees-twenty.aspx) · [Official deposit](https://data.mendeley.com/datasets/8ckhkssyn3/1) · [₹20 file metadata](https://data.mendeley.com/public-api/datasets/8ckhkssyn3/files?folder_id=f9d6c88d-2bcb-4465-80eb-13b47215d4b9&version=1)

## Reproduce the training-only dataset

The ignored `a14-local/` directory contains the review ledger, contact sheets, negative provenance, supplementary probe log and `manifests/`. The curated set contains **165 rows** with unique content hashes and compatible eight-class indices. All seven members of the three verified note groups belong to training. Other physical IDs and all session IDs remain blank. No validation or test files were created. No camera holdout or legacy test data was used.

```sh
data=ml/datasets/indian_currency_a1
.venv/bin/python -m ml.scripts.prepare_currency_training_only \
  --raw "$data/raw" --review "$data/a14-local/review.csv" \
  --output "$data/a14-local/reproduction"
cmp "$data/a14-local/manifests/train.csv" "$data/a14-local/reproduction/train.csv"
cmp "$data/a14-local/manifests/dataset.json" "$data/a14-local/reproduction/dataset.json"
```

The command rechecks labels, decodes accepted photos, verifies content hashes and emits the same manifest and configuration from the same reviewed inputs. `dataset.json` stores counts, class mapping and manifest hash. Preparation creates no augmented images. Use training augmentation only in the trainer, seed 42 for experiments, and pin the CPU device. The existing ImageNet MobileNetV3-Small checkpoint was present and its SHA-256 matched the upstream filename prefix. Use that local checkpoint, separate future output names, and start with a frozen backbone, small batch and zero loader workers. Verify the training-compatible 224 × 224 transforms. Supply a reviewed `validation.csv` in a separate experiment manifest directory before invoking the existing trainer. Do not substitute the independent holdout for it.

## Camera collection guide

The **99-photo priority pilot** is 64 positives and 35 independent negatives. For each of newer ₹20, ₹200, ₹500 and ₹2000, use two different notes for development validation and two different notes for holdout. For each note take front and reverse in even light, then front and reverse in dim light or at a mild oblique angle. Include a plain surface and a cluttered setting across captures without fully hiding denomination cues. To cover all seven denominations at the same sparse pilot level, add ₹10, ₹50 and ₹100 with the same four-note protocol (48 more positive photos). Expand to both older and newer designs and more genuinely distinct notes before making broad reliability claims.

Capture five independent examples each of blank surfaces, fictional receipts, printed pages, dummy cards, household objects, foreign notes and badly blurred or occluded images. Keep negatives from the same physical object and session together. Disable location tagging and avoid faces and sensitive paperwork.

Place development-validation photos under `ml/datasets/indian_currency_a1/development-camera/images/` and independent holdout photos under `ml/datasets/currency_camera/images/`, with a separate `metadata.csv` in each collection. Use opaque names such as `h02_n014_front_dim_01.jpg`. Keep one pseudonymous note ID across every view of that physical note, record a different session ID for an actual separate capture session, and optionally use a second phone or contributor for holdout. The note IDs and capture sessions must be distinct across development and holdout. Use the existing metadata template for label, side, orientation, lighting and clutter. Freeze the model, preprocessing and rejection policy before evaluating the holdout. [Camera evaluation guide](CURRENCY_CAMERA_EVALUATION.md) · [Metadata template](currency_camera_metadata_template.csv)

## Readiness gates

| Gate | Status |
| --- | --- |
| Experimental training | Training-only inputs are ready for CPU data-loading and future training-loop smoke work. The existing validation-dependent command is blocked until it has separate reviewed validation data. |
| Experimental validation | Blocked by unknown archive session relationships, demonstrated note overlap and the newer ₹20 gap. Collect known-distinct development-validation notes. Report weaknesses by class and quality slice. |
| Independent evaluation | Holdout capture pending. The priority pilot supports limited slice testing. Expand note and session diversity to estimate real-world reliability and report uncertainty. |
| Production | Not ready. Independent coverage, wrong-denomination and false-accept results, and calibrated rejection still need verification. Currency remains disabled. |
