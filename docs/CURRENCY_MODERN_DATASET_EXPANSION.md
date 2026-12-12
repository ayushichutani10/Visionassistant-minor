# Phase A2.2 · Modern Indian banknote dataset expansion

The phase added eight licensed development candidates, upgraded the local review tool, and reproduced a training-only export. **Full training remains blocked** on design verification, newer ₹20 coverage, and leakage-checked development validation and independent holdout data.

## Coverage before and after

The primary inventory is Meshram INR v1. Its folder counts are source labels, not per-image design or side confirmations. Earlier spot checks showed both sides in the primary collection, but an exhaustive front/back count is unavailable. `INDIA20` has no series suffix and sampled images showed the older red design. The modern ₹20 gap is zero confirmed images, not a claim about every unseen image in that folder. [Acquisition audit](CURRENCY_DATASET_AUDIT.md) · [Recovery audit](CURRENCY_DATASET_RECOVERY.md)

| INR | Modern design reference | Before → after available INR images | Before modern/older/unknown folder hints | Added modern views / uncertain | Exported training images |
| --- | --- | ---: | ---: | ---: | ---: |
| 10 | Chocolate brown, Konark Sun Temple | 400 → 400 | 200 / 200 / 0 | 0 / 0 | 21 |
| 20 | Greenish-yellow, Ellora Caves | 200 → 200 | 0 / 0 / 200 | 0 / 0 | 9 |
| 50 | Fluorescent blue, Hampi chariot | 400 → 400 | 200 / 200 / 0 | 0 / 0 | 26 |
| 100 | Lavender, Rani ki Vav | 400 → 400 | 200 / 200 / 0 | 0 / 0 | 27 |
| 200 | Bright yellow, Sanchi Stupa | 200 → 204 | 200 / 0 / 0 | 4 / 0 | 9 |
| 500 | Stone grey, Red Fort | 200 → 204 | 200 / 0 / 0 | 2 / 2 | 12 |
| 2,000 | Magenta, Mangalyaan | 200 → 200 | 200 / 0 / 0 | 0 / 0 | 10 |

The existing 114 INR training images include 69 from modern-hint folders, 36 from older-hint folders and nine from the ₹20 folder without a series tag. Those training rows are carried forward as the previously curated subset. There are also 63 saved ₹20 accepts from A2.1, all missing the new explicit design/legal-tender fields. They were preserved and are awaiting metadata confirmation before export. The legacy browser queue changes from 1,664 to **1,672** entries, with 63 reviewed and **1,609 pending**. Earlier withheld images remain outside this queue. [RBI design reference](https://indiancurrency.rbi.org.in/)

The 2,008 INR images now include 1,206 modern hints or intake observations, 600 older hints and 202 unknown. Among the new photos, five fronts and one reverse were visually identifiable, with two uncertain sides. These observations are intake hints. They do not fill reviewer fields or approve images. The evidence ledger contains four verified note groups, up from three. The earlier perceptual audit found 196 candidate pairs in the primary INR/THB data; these were not assumed to prove physical identity.

## Acquisition and provenance

| Candidate | Evidence and disposition |
| --- | --- |
| Veeramsetty, Singal and Badal v1 and the CaptainNemo18 mirror | Primary CC BY 4.0 deposit. The mirror points to that release and identifies old ₹20 and modern ₹200/₹500. The primary authors report augmentation and the mirror contains original-filename families. The dataset viewer reports 10,448 rows, and its 1.95 MB tabular artifact excludes the separately linked photo payloads. Neither is a count of unique usable notes. A pinned file-level pilot succeeded. [Primary deposit](https://data.mendeley.com/datasets/48ympv8jjf/1) · [Mirror and attribution](https://huggingface.co/datasets/CaptainNemo18/IndianCurrencyDataset/tree/965e69abb768012e965d63851af2f0042a49359b) |
| Kadam et al. v1 | CC BY 4.0, mobile photos; source claims both ₹20 designs. The ₹20 folder offers 331 files and 1,617,526,871 total file bytes, without per-file design tags. The prior direct file download returned 403. In this phase the separate official preview route also returned 403. No new Kadam photos were obtained. Prior published file hashes showed no exact overlap with Meshram, while visual and physical overlap remain unknown. [Deposit](https://data.mendeley.com/datasets/8ckhkssyn3/1) · [₹20 file metadata](https://data.mendeley.com/public-api/datasets/8ckhkssyn3/files?folder_id=f9d6c88d-2bcb-4465-80eb-13b47215d4b9&version=1) |
| Meshram et al., damaged notes v4 | CC BY 4.0; the related paper/deposit describes 5,125 damaged ₹10–₹100 images including modern ₹20 in varied lighting. Publisher offers one **762,841,212-byte** archive, no separate file folders. Potential capture/note overlap with the related Meshram source and usable counts are unverified. A large archive was not acquired. Prefer clean ₹20 photos first. [Deposit](https://data.mendeley.com/datasets/jh6979fg2t/4) · [Publisher archive metadata](https://data.mendeley.com/public-api/datasets/jh6979fg2t/files?folder_id=root&version=4) |
| Vishal Mane Kaggle 2020 | Prior local archive audit found 4,002 files, repeated copies and an invalid independent split. Historical listing recorded CC0, but mixed third-party origins and modern ₹20 coverage are unverified. Current download size and eligible modern-image count not established. No reliance on this archive for expansion. [Kaggle listing](https://www.kaggle.com/datasets/vishalmane109/indian-currency-note-images-dataset-2020) |
| GitHub options | Jaydeep Chaudhary lists 6,934 resized images at 864 × 864 and modern ₹20/₹200/₹500, but the README has placeholder release text and the repository MIT notice does not independently establish image rights. Himanshu507 lists available images and YOLO labels, but its GPL claim lacks a versioned license file at the repository root. Neither source has verified usable counts, note diversity, overlap or confirmed dataset payload size. [Jaydeep repository](https://github.com/Jaydeep-Chaudhary/Indian-currency-notes_dataset) · [Himanshu repository](https://github.com/Himanshu507/Indian-Currency-DataSet) |
| Zenodo paper record | Academic work describes modern ₹20/₹200/₹500 and other designs, but the record serves a 1.3 MB article PDF only. The paper does not establish a downloadable image set, dataset license, photos' quality or independence. [Zenodo record](https://zenodo.org/records/10852846) |

**Actual transfer:** eight pinned mirror JPEGs, four each from the ₹200 and ₹500 folders, **12,642,867 bytes** total. All matched the repository content object hashes and decoded at 5344 × 3006 or 3006 × 5344. Original files, source URL/DOI, author/license, SHA-256 and source filename evidence remain in ignored local intake data. Comparing all eight against the A1.4 inventory and each other found **zero exact and zero perceptual matches** at the configured thresholds. Visual inspection found matching visible serials across three ₹200 views. A fourth similar view remains a group candidate. No raw serials were stored. The source filenames and reused artwork do not establish capture sessions or independent notes. The two unclear ₹500 images and the tightly cropped identifiable reverse need individual review. No new image was accepted for training.

## Review tool and reconciliation

Start from the repository root:

```sh
.venv/bin/python -m ml.tools.currency_review
```

Open `http://127.0.0.1:8765`. Existing decisions, navigation, zoom, shortcuts, progress and undo are preserved. Modern priority ranks modern candidates ahead of unclassified and older images, with underrepresented denominations prioritized within the design buckets. The design filter can use a publisher hint before a review decision; the dashboard separately exposes reviewed design and source hints. Filter by denomination, source, review status and front/back. The RBI panel links to official references and never loads them as dataset images.

Record design, legal-tender status, circulation and side separately. Preserve known physical groups and enter a session ID only when supported by evidence. Select individual thumbnails to bulk reject or flag an item. The confirmation states how many images will change, and Undo restores the whole batch. Accept remains an individual action. The eight added images require explicit design and legal-status review before acceptance. A candidate duplicate or unresolved near match is withheld from export.

The locally generated `ml/datasets/indian_currency_a1/modern-expansion-local/a22-v1/` contains an export ledger, class coverage report, and training-only manifest. It has **165 rows** (114 INR + 51 background), the same accepted images as A1.4. Design metadata does not change the eight class indices. The 63 saved legacy accepts have no reviewed design/legal fields and were not promoted. A new version never overwrites the prior manifest:

```sh
.venv/bin/python -m ml.tools.currency_expansion --version a22-next
```

## Validity and rejection

The Mahatma Gandhi (New) Series is distinct from the specified pre-2016 ₹500 and ₹1,000 issues whose legal-tender status ended. Keep legal older designs such as the old ₹10/₹20/₹50/₹100 when identified. Reject or hold demonetised designs and unsupported denominations outside valid INR classes. RBI's June 2026 circular confirms **₹2,000 remains legal tender despite withdrawal from circulation**. [RBI FAQ on specified banknotes](https://rbi.org.in/commonman/English/Scripts/FAQs.aspx?Id=3158) · [RBI ₹2,000 circular](https://www.rbi.org.in/scripts/FS_Notification.aspx?Id=13476)

For future use, gather reviewed unsupported and demonetised negatives separately, test false accepts against visually similar valid notes, and withhold a value when the image or design is uncertain. A denomination prediction cannot establish authenticity or transactional acceptability. Currency remains disabled.

## Manual acquisition and independent photos

1. Open Kadam v1 in a browser, select **Files → 20**, and preview individual files. Select newer greenish-yellow Ellora Caves views of both sides, spreading selection across distinct capture groups where evidence allows. If the browser denies access, prioritize new camera captures. Preserve only selected originals under `ml/datasets/indian_currency_a1/raw/modern-expansion/kadam-v1/`. Keep the publisher download URL, author, CC BY 4.0 status and published SHA-256 for each file.
2. Create an ignored JSON catalog of the new files. Each row needs `path` relative to `raw/`, `label`, `category`, `source`, `source_url`, `author`, `license`, and `sha256`. Run `.venv/bin/python -m ml.tools.currency_expansion --audit-catalog path/to/catalog.json` while the review server is stopped. It validates paths and image hashes, checks both duplicate types, and appends pending candidates. Restart the review tool and confirm each candidate's label, design, legal-tender status, side, and evidence-backed group links.
3. Finish metadata on the 63 existing ₹20 accepts first. If they are older, retain valid reviewed examples while collecting modern ones. Review added ₹200/₹500 candidates and avoid treating an extra view of the same physical note as additional diversity.
4. Keep the 99-photo priority pilot from A2.1. For modern ₹20, ₹200, ₹500 and ₹2,000, collect two distinct development-validation notes and two different holdout notes per denomination, with front/back in even light and front/back in dim or oblique light, plus the 35 dedicated holdout negatives. Prefer new physical examples of ₹200 and ₹500 over more mirror views. Add separate development negatives and broaden to modern ₹10/₹50/₹100 for all-class validation. Never use mirror photos, RBI reference images, or development notes/sessions in the independent holdout. [Capture checklist](CURRENCY_EXPERIMENTAL_TRAINING.md#ayushis-99-photo-priority-pilot)

## A2.3 gate

The review workflow and export now support modern-series expansion. Full training requires reviewed modern positives (especially ₹20), sufficient distinct note groups, separate and leakage-checked development validation, diverse negatives and an independent holdout. No validation/test manifests, evaluation metrics or model weights were produced in A2.2.

## Focused acquisition follow-up

The local evidence audit counts publisher hints separately from reviewed or visually observed design. No modern ₹20 design was identifiable in two thumbnail sheets covering all 200 primary ₹20 frames. This visual pass does not classify indistinct frames or establish note identities. The table counts INR rows by source and denomination and excludes foreign/background images and the reference-only download.

| Source and denomination | Confirmed modern before → after | Suspected modern | Suspected older | Unknown before → after |
| --- | ---: | ---: | ---: | ---: |
| Meshram ₹10 | 0 → 0 | 200 | 200 | 0 → 0 |
| Meshram ₹20 | 0 → 0 | 0 | 0 | 200 → 200 |
| Meshram ₹50 | 0 → 0 | 200 | 200 | 0 → 0 |
| Meshram ₹100 | 0 → 0 | 200 | 200 | 0 → 0 |
| Meshram ₹200 | 0 → 0 | 200 | 0 | 0 → 0 |
| Meshram ₹500 | 0 → 0 | 200 | 0 | 0 → 0 |
| Meshram ₹2,000 | 0 → 0 | 200 | 0 | 0 → 0 |
| Veeramsetty mirror ₹200 | 4 → 6 | 0 | 0 | 0 → 0 |
| Veeramsetty mirror ₹500 | 2 → 3 | 0 | 0 | 2 → 3 |

The Meshram numbers describe recorded design evidence, not the absence of usable modern designs. The visual confidence of previously curated labels and the legal status of older notes are independent questions. The 63 saved decisions are unchanged. The reviewer can filter confirmed modern designs independently of Modern Priority. Unconfirmed includes rows with no verified design, and Suspected modern isolates hints.

Four additional pinned mirror files (6,140,086 bytes) passed the publisher object hash, format, and full decode checks. Two show the modern ₹200 reverse, one the modern ₹500 front, and one ₹500-labeled corner is too blurry to confirm. All four are pending. Exact and perceptual checks found no candidates for the four against the A1.4 inventory or the mirror intake. Visual inspection still linked the new ₹500 front to a prior mirror photo by matching the printed serial. No serial was exported. The known mirror minimum is one physical ₹200 and one physical ₹500. The linked mirror ₹500 differs from the verified Meshram ₹500, so at least two distinct modern ₹500 physical notes are documented across those sources. The added backs, crops, and filename dates establish no additional distinct notes or capture sessions. None qualify as independent holdout samples. [Original CC BY 4.0 deposit](https://data.mendeley.com/datasets/48ympv8jjf/1) · [Pinned mirror](https://huggingface.co/datasets/CaptainNemo18/IndianCurrencyDataset/tree/965e69abb768012e965d63851af2f0042a49359b)

A 1024 × 493 Commons JPEG of the modern ₹20 Ellora Caves reverse passed the publisher SHA-1, decoded, and had no exact or perceptual candidate against the primary ₹20 folder or the mirror intake. The file page attributes it to the uploader as own work under CC BY-SA 4.0. It is a cropped design reference, with no independently verifiable physical-note or capture identity. The original and its attribution are under the ignored expansion directory's `references/` and audit ledger. It is excluded from the review queue and from training and evaluation counts. [Commons original and license](https://commons.wikimedia.org/wiki/File:20_RUPEES_2019.jpg) · [RBI design reference](https://www.rbi.org.in/cw/rupees-twenty.aspx)

No new clean, diverse modern ₹20 camera source was verified. Kadam's official file listing remains a selective option through its browser interface if it permits access. The damaged-note Mendeley deposit remains a 763 MB archive without individually listed images. The GitHub collection with a stated modern ₹20 class still lacks a verified accessible distribution and image-rights chain. The existing Meshram and mirror collections provide candidates for modern ₹10/₹50/₹100/₹200/₹500; the mirror's ₹20 class is explicitly older. No large archive or previously denied endpoint was retried. [Kadam file listing](https://data.mendeley.com/datasets/8ckhkssyn3/1) · [Damaged notes](https://data.mendeley.com/datasets/jh6979fg2t/4) · [GitHub listing](https://github.com/Jaydeep-Chaudhary/Indian-currency-notes_dataset)

Start with the modern ₹20 gap. Collect two separate notes per priority denomination (₹20, ₹200, ₹500) for development validation and two other notes per denomination for holdout, four images each (front/back in even light and front/back in dim or oblique light). That yields 48 positives across 12 distinct notes. For a clean training source, photograph additional distinct notes in a third set of sessions. Keep similar household objects and unsupported-currency negatives from separate sessions in each partition. Add modern ₹10/₹50/₹100 and ₹2,000 before all-class evaluation. Use the existing camera metadata template and opaque IDs. Currency remains disabled, the training-only manifest still has 165 rows and no validation or holdout inputs were added.
