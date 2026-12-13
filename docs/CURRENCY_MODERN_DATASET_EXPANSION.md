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

## Roboflow v1 intake

The supplied YOLOv8 ZIP is 46,985,943 bytes with SHA-256 `5a23f716b6f940b315ac687bf1142296fe063a70fc98aa7245845223a375c94a`. CRC passed for all 4,330 entries. Three byte-identical `data.yaml` entries were extracted once, leaving 4,328 files under the ignored `ml/datasets/indian_currency_a1/raw/modern-expansion/roboflow-v1/`. The original ZIP is preserved. No publisher checksum was available for independent comparison.

Attribute the original dataset to **yagniks Workspace, Indian Currency Notes**. The exported v1 metadata says CC BY 4.0, with no preprocessing or augmentation selected. The original public listing could not be independently reopened during intake. The archive includes watermarked and reference material, so the export license alone cannot establish rights for every image. Hold those images and verify origin before training or redistribution. Keep the publisher attribution, license and original images together in the local intake records. [Original Roboflow listing](https://universe.roboflow.com/yagniks-workspace/indian-currency-notes-q41gc) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

All **2,163** JPEGs decoded (train 1,740, valid 280, test 143). There were 1,407 at 224 × 224 and 633 at 640 × 640. Sixteen had no annotations, 184 had multiple annotation rows and 258 had out-of-range coordinates. There were 1,653 files with polygon rows and 496 with box rows. The annotation map also contains ₹5 (114 images) and `None` (234 images). None of these labels or missing annotations was mapped to background. Full images were used for review because individual annotation regions may only identify denomination marks. Spot review found visibly wrong denomination tags (including three ₹5 images tagged ₹200), stock watermarks, reference/specimen images, composites, multiple notes, poor lighting and partial or unreadable notes. The automated audit did not determine the prevalence of these visual issues.

SHA-256 found zero exact duplicates within the export or against the 7,036 prior image references, which included the accepted training images. Perceptual and difference hashing, including rotation and mirror variants, flagged 956 internal pairs (281 crossing publisher splits) and 234 prior-source pairs. In total, 1,452 new images had at least one perceptual match. These are review leads for resized, compressed or transformed copies and similar artwork. The hashes cannot establish note identity or capture session. The publisher split names are retained for provenance only.

### Coverage and review queue

Counts in the annotation column overlap. Modern and legacy counts below describe visually screened, camera-like candidates added to the queue. A photo-level rights review is still pending. Before counts refer to the existing A2.2 inventory. The 107 held rows are the remaining images in a 168-image visual sample and include both visual rejects and unresolved cases. Another 1,995 archive images sit outside that sample, with their designs unaudited. Perceptual leads overlap other statuses and are not confirmed duplicates.

| Denomination | Available before | New annotation hits | Modern before → after | Added legacy | Added front / reverse / unclear side | New rows pending / sampled held | Archive images with perceptual leads | Accepted training before → after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ₹10 | 400 | 265 | 0 → 5 | 1 | 3 / 3 / 0 | 6 / 18 | 157 | 21 → 21 |
| ₹20 | 200 | 234 | 0 → 5 | 9 | 6 / 7 / 1 | 14 / 10 | 138 | 9 → 9 |
| ₹50 | 400 | 282 | 0 → 8 | 0 | 7 / 0 / 1 | 8 / 16 | 227 | 26 → 26 |
| ₹100 | 400 | 241 | 0 → 4 | 6 | 4 / 6 / 0 | 10 / 14 | 142 | 27 → 27 |
| ₹200 | 206 | 308 | 6 → 15 | 0 | 6 / 3 / 0 | 9 / 15 | 216 | 9 → 9 |
| ₹500 | 206 | 261 | 3 → 8 | 0 | 4 / 1 / 0 | 5 / 19 | 191 | 12 → 12 |
| ₹2,000 | 200 | 208 | 0 → 9 | 0 | 6 / 3 / 0 | 9 / 15 | 116 | 10 → 10 |
| Background | — | — | — | — | — | 0 added | — | 51 → 51 |

The detailed ₹20 pass identified eight modern views. Five entered the queue (three fronts and two Ellora Caves reverses), and three similar reverse views were held. The three queued ₹20 fronts have visibly different printed serials, yielding a verified minimum of three physical notes in the export. Only opaque IDs were assigned to those fronts. Reverse-to-front identity, capture sessions, and additional distinct notes for other denominations remain unresolved. The earlier minimums of one modern ₹200 and two modern ₹500 physical notes remain the only documented counts for those denominations. Modern ₹200 and ₹500 candidates show the Sanchi Stupa and Red Fort reverses respectively. Legacy designs stay eligible for review. Design, legal-tender status and circulation remain separate fields.

The existing reviewer grew from 1,676 to **1,737 items**, with **63 decisions** and **1,674 pending**. Of the 61 new pending items, 45 have visually confirmed modern designs and 16 have visually confirmed legacy designs. No new items were accepted. Use **Source → Roboflow - yagniks Workspace v1** and **Modern Only**, then choose ₹20, ₹200 or ₹500. Unconfirmed design and Modern Priority remain separate controls. Record visual evidence for repeated notes and hold unresolved matches. Leave undocumented capture sessions blank. Inspect the origin and rights for each prospective training photograph. The 165-row training-only manifest is unchanged.

### Reproduce and proceed

Run the audit with the supplied ZIP. For an existing extraction, add `--reuse-extracted --audit-output roboflow-recheck-local` with a fresh output name. Inventories and contact sheets stay in the ignored dataset directory. The visually curated ledger is separate from automated annotation and hash results.

```bash
.venv/bin/python -m ml.tools.roboflow_audit "$HOME/Downloads/indian currency-notes.v1i.yolov8 (1).zip"
.venv/bin/python -m ml.tools.currency_review
```

The archive resolves the absence of modern ₹20 **review candidates**. Phase A2.3 remains blocked by pending photo rights and label review, unresolved related views and sessions, and missing independent development validation and holdout data. Start by reviewing the five queued modern ₹20 images and confirming metadata on the 63 saved decisions. Then review the nine modern ₹200 and five modern ₹500 additions. Maintain the existing priority pilot: capture two distinct modern notes per priority denomination (₹20, ₹200, ₹500) for development validation and two different notes per denomination for holdout. Take front and reverse in even light and in dim or oblique light, yielding 48 positives across 12 notes, with independent negative examples in each partition. Retain the broader 99-photo pilot and all-class validation requirements above. Keep Roboflow and all model-selection data out of the independent camera holdout. Currency recognition remains disabled.

### Follow-up screening of remaining images

The previous visual ledger identified 1,995 unscreened images. The local review pack under `ml/datasets/indian_currency_a1/roboflow-audit-local/remaining-review/` indexes all 1,995 in 61 labelled sheets, up to 36 frames per sheet. It groups by annotation hint, with ₹20, ₹200 and ₹500 taking precedence on mixed-label rows. The hash graph links 1,385 images across 625 multi-image clusters in the complete archive, with up to eight images per cluster. These transitive groups are review leads. Matching printed serials and repeated framing also linked views from different hash clusters. The audit stores opaque note IDs and omits serial text.

The priority pass visually screened **731 additional images** (210 ₹20, 284 ₹200 and 237 ₹500). The remaining **1,264** have contact sheets and have yet to be visually screened. The priority ledger separates 11 queued images from 720 held at screening. Four shortlisted images were held by the duplicate or prior-source checks, and further repeats were held by visual comparison. Other examples include ₹5 notes tagged ₹200, visible stock-photo watermarks, specimen notes, reference composites, dark or folded frames and multiple-note images. Similar frames are visible despite the export README reporting no augmentation. The export documentation does not identify when transformations occurred or attribute individual photos.

| Denomination | Newly screened | Still unscreened | Newly queued modern / legacy | Total Roboflow pending modern / legacy |
| --- | ---: | ---: | ---: | ---: |
| ₹10 | 0 | 241 | 0 / 0 | 5 / 1 |
| ₹20 | 210 | 0 | 1 / 4 | 6 / 13 |
| ₹50 | 0 | 258 | 0 / 0 | 8 / 0 |
| ₹100 | 0 | 217 | 0 / 0 | 4 / 6 |
| ₹200 | 284 | 0 | 4 / 0 | 13 / 0 |
| ₹500 | 237 | 0 | 2 / 0 | 7 / 0 |
| ₹2,000 | 0 | 184 | 0 / 0 | 9 / 0 |
| ₹5, `None` and unlabelled | 0 | 364 | 0 / 0 | 0 / 0 |

The new modern ₹20 front increases the verified Roboflow minimum to **four distinct modern ₹20 notes**. Three visibly different serials establish **at least three distinct modern ₹200 notes** within the newly screened Roboflow subset. Connections to other sources and capture sessions remain unverified. The two new ₹500 views show both sides, with their physical relationship unresolved. The queue now contains **1,748 items**, including 72 Roboflow candidates, with 63 saved decisions and 1,685 pending overall. The training-only export still contains 165 rows.

The archive's README documents the export date and total and carries no photo-level credits. Its `data.yaml` identifies the exporting project and carries the CC BY 4.0 field. Preserve original attribution to yagniks Workspace and check photo-level origin before any training or redistribution. The stock watermarks show why the archive-level licence cannot settle every photo's rights. Keep uncertain origin and note identity flagged. Keep ₹5 and ambiguous background hints out of the eight model classes.

Run `.venv/bin/python -m ml.tools.roboflow_screen` to generate the pack from the prior visual ledger in a fresh output directory. For the existing pack, open `index.csv` and match the sheet and numbered slot to the original. Review the remaining supported denominations first, then inspect the ₹5, `None` and unlabelled buckets for routing errors and flag uncertain cases. In the reviewer, select **Roboflow - yagniks Workspace v1 → Modern Only** to review the pending modern candidates and confirm rights, labels and group evidence. Use the separate priority screening ledger for held cases. Independent development validation and holdout captures still require distinct notes and sessions. Defer extra manual training photography until pending Roboflow rights and duplicate reviews show which denominations still need it. Phase A2.3 remains blocked.

### Final Roboflow screening and handover

All **2,163 images** received a visual pass. The final pass opened every remaining sheet and covered **1,264 images** at contact-sheet resolution, with shortlisted views rechecked at larger scale. No images remain unscreened. The ledger distinguishes the 25 new pending candidates from 1,239 held views. A held decision can mean the thumbnail was inconclusive or the image added little coverage. It does not establish a definitive rejection.

| Denomination | Final pass screened by annotation bucket | Added modern / legacy | Final Roboflow pending modern / legacy |
| --- | ---: | ---: | ---: |
| ₹10 | 241 | 4 / 1 | 9 / 2 |
| ₹20 | 0 | 0 / 0 | 6 / 13 |
| ₹50 | 258 | 6 / 3 | 14 / 3 |
| ₹100 | 217 | 2 / 4 | 6 / 10 |
| ₹200 | 0 | 0 / 0 | 13 / 0 |
| ₹500 | 0 | 0 / 0 | 7 / 0 |
| ₹2,000 | 184 | 5 / 0 | 14 / 0 |
| ₹5, `None`, unlabelled | 364 | 0 / 0 | 0 / 0 |

The unlabelled frames included supported note designs and values, including recognizable ₹20 and ₹50 reverses and a ₹200 front. They were held due to partial views, similar framing or matching clusters. No eligible supported note was found in the ₹5 or `None` buckets. A modern ₹20 reverse appeared twice in the ₹10 bucket and was held as a folded repeat. Additional examples included stock watermarks, caption overlays, specimen images, rendered stacks and multi-note composites. Similar captures and apparent edits do not establish when augmentation occurred. None of these frames became background training examples.

Visible serial differences establish lower bounds of four modern ₹20 notes, three modern ₹200 notes, three modern ₹50 notes, two modern ₹100 notes and two modern ₹2,000 notes within the reviewed Roboflow subsets. Prior exact hashes and the 625 perceptual clusters remain review evidence. For example, the same ₹2,000 serial was visible in two different clusters, and one view of that note was held. Counts are within-denomination lower bounds and do not establish that notes or sessions are independent across sources. No new source-wide physical count is assigned for ₹10 or ₹500. The handover retains only opaque local note IDs.

**Review first.** Open the ignored `roboflow-audit-local/remaining-review/review-first.csv` inside the dataset root. It lists 22 pending candidates from the existing reviewer and six evidence cases to compare or hold. Start with the priority modern views, then the broader modern views and three legacy reverses. Use the source, denomination and design filters or use the stored basename to match the local file shown by the reviewer. The reviewer index is an identifier for this snapshot. Use the path after later queue changes. Check the six hold cases by the sheet and slot fields. Budget **45–75 minutes** for visual, group and metadata triage of these 28 cases. Rights follow-up is separate and has no reliable time estimate. The full queue has **1,773 items**, with 63 decisions and 1,710 pending. The 97 Roboflow candidates comprise 69 modern and 28 legacy views. The 165-row training manifest remains unchanged.

Record denomination from readable text or numerals and design from visible series features. Record note identity only when direct evidence links or distinguishes views, and record a capture session only when independently known. Photo origin and usage rights require per-image attribution or a credible source record. Missing rights or unresolved cross-partition identity keeps a photo ineligible even when design and denomination are clear. Training eligibility also requires the existing label, condition, review and leakage checks. Preserve valid older notes, and keep legal-tender and circulation fields separate.

**Readiness and capture checklist.** Start with the 22 pending photos and the 63 saved decisions that need metadata. Freeze and hash a versioned reviewed training ledger after resolving modern ₹20 and representative negatives. Check exact and perceptual overlaps, physical notes and capture sessions against development validation, calibration and independent holdout. Keep unresolved cases excluded from any partition where independence is required. A2.3 remains blocked until the reviewed data and separate validation satisfy the existing gates.

- For the priority pilot (₹20, ₹200, ₹500 and ₹2,000), collect two distinct notes per denomination in development validation and two different notes per denomination in holdout. For all-class coverage, apply the same plan to ₹10, ₹50 and ₹100. This yields 32 development positives and 32 holdout positives for the four-denomination pilot, or 56 each with all seven denominations.
- Capture four views per note in its assigned partition. Take front and reverse in even light, then front and reverse in dim light or at an oblique angle. Vary surfaces, angles and backgrounds across notes. Keep each positive identifiable. Record design and collect needed legacy variants using additional distinct notes.
- In independent holdout, capture five examples each of blank backgrounds, fictional receipts, printed documents, dummy cards, household objects, foreign notes and unusable blur or occlusion, for 35 negatives. Use those same categories with separate scenes and sessions for development negatives. Keep separate calibration data with distinct notes and sessions. Use neither development nor calibration captures in holdout.
- Put development images in `ml/datasets/indian_currency_a1/development-camera/images/` and holdout images in `ml/datasets/currency_camera/images/`, each with its own `metadata.csv`. Use names like `dv03_n014_front_dim_01.jpg` and `h02_n022_back_even_01.jpg`. Keep opaque note IDs stable for all views of a note and use disjoint session IDs across partitions. Exclude personal documents, identifying details and dataset/reference images from camera evaluation. Reserve holdout for the frozen model and thresholds. [Camera metadata template](currency_camera_metadata_template.csv) · [Existing priority pilot](CURRENCY_EXPERIMENTAL_TRAINING.md#ayushis-99-photo-priority-pilot)

### Assisted review from existing evidence

Generate or refresh local proposals with the saved acceptance audit, then restart the localhost reviewer. The preparation command validates the accepted audit against the queue and verifies the original manifest's recorded SHA-256. It stores content-addressed copies of the original decisions and training manifest alongside the proposals and aggregate readiness report under the ignored `assisted-review-local/` dataset directory. Assisted decisions persist separately in `visual-decisions.json`.

```bash
.venv/bin/python -m ml.tools.currency_assisted
.venv/bin/python -m ml.tools.currency_review --port 8765
```

Open `http://127.0.0.1:8765/assisted` or choose **Assisted review** in the standard reviewer. The default preset opens the nine audit cases. The earlier evidence supplies denomination and design for all 312 proposals and identifies side for 103. Legal-tender status applies to the identified design of RBI-issued notes. The modern ₹2,000 design is marked withdrawn from circulation and legal tender. Other circulation fields stay unrecorded. A photo does not establish the authenticity of an individual note. [RBI currency FAQ](https://www.rbi.org.in/commonman/Upload/English/FAQs/PDFs/INDIANCURRENCY15042025.pdf) · [RBI ₹2,000 withdrawal instructions](https://www.rbi.org.in/scripts/NotificationUser.aspx?Id=13476)

Use **C** to confirm or save corrected visual metadata, **R** to reject, **U** to flag uncertain, **D** to mark a possible duplicate, **S** to skip and **Z** to undo the most recent assisted decision. Arrow keys navigate. The reviewer advances after a successful save and shows failures on the current image. The filtered contact sheet is optional. Confirmation applies only to the assisted record and leaves training eligibility, source rights and the original review decisions unchanged.

The 215 existing accepts and the 97 Roboflow candidates are the visual review pool. The proposals fill denomination, series and design-level legal status for all 312. No new record has fully verified side, note and session metadata. The pool contains 18 evidence-backed note IDs across 22 frames. These are known groups, with additional identities and cross-source overlap unresolved. The existing manifest has 165 rows. Zero proposed images have verified photo rights or training eligibility, and no new rows were exported.

Start with the four clear representatives and five dispute cases in the default preset. Reuse the audit evidence while checking related images, unclear sides and source records. Switch to **Roboflow modern candidates** and start with distinct modern ₹20 views if photo provenance is verifiable. The preset cycles through all seven denominations. Preserve useful readable variation and keep multi-note images, excessive blur, heavy occlusion and unresolved duplicates out of an export. Keep unknown groups and sessions blank. The source license and photo-level rights are separate checks. Review enough eligible representatives to meet coverage rather than rechecking all 312 images. The existing independent development-validation, calibration and camera holdout requirements still apply.

### Modern training priority shortlist

The nine priority cases are saved separately from the original 215 accepts (five visual confirmations, two possible duplicates, one uncertain, and one rejection). A follow-up inspected every photograph in the 69-item Roboflow modern preset and compared it with the existing archive annotations, file hashes and screening evidence. Modern design and denomination were visually supported for all 69. No legacy design, ambiguous denomination or annotation mismatch was found in this subset. Design verification leaves image quality and origin open. Examples held out of the shortlist include multi-note frames, a heavily blurred ₹500 frame, a display-like ₹20 frame, and a ₹2,000 frame with a faint source overlay. Genuine issuance or authenticity cannot be verified from the photos.

| Denomination | Modern views checked | Physical notes distinguished by visible serials, minimum | Shortlist |
| --- | ---: | ---: | ---: |
| ₹20 | 6 | 4 | 3 |
| ₹10 | 9 | 4 | 3 |
| ₹100 | 6 | 3 | 2 |
| ₹500 | 7 | 3 | 3 |
| ₹50 | 14 | 6 | 2 |
| ₹200 | 13 | 5 | 2 |
| ₹2,000 | 14 | 4 | 2 |

All 69 hashes matched the audit inventory. There were zero exact image matches. The archive audit recorded 49 perceptual leads for 34 candidates outside this 69-image subset. Matching serials linked repeated photographs within the preset for ₹50, ₹200, ₹500 and ₹2,000. The counts above include held photos and are lower bounds within the subset. Front-to-reverse pairing, capture sessions and cross-source identities remain open wherever evidence was insufficient. No printed serials were copied to the review ledger.

The export and intake records carry CC BY 4.0 and publisher attribution to yagniks Workspace. The public listing was inaccessible during verification and the local records do not establish who took any of the 69 photographs. Zero new photos have verified photo-level rights or training eligibility. The 165-row training-only manifest remains unchanged. Its source hints provide 11 modern ₹10, 16 modern ₹100 and 12 modern ₹500 views, while the nine ₹20 rows have unknown series in the manifest. Those hints cannot establish eligible modern coverage or independent note counts. [Original Roboflow listing](https://universe.roboflow.com/yagniks-workspace/indian-currency-notes-q41gc) · [CC BY 4.0 terms](https://creativecommons.org/licenses/by/4.0/)

Restart with `.venv/bin/python -m ml.tools.currency_review --port 8765` and open `http://127.0.0.1:8765/assisted`. **Modern training priority shortlist** opens after the nine priority cases are complete. Start with the first 11 images for ₹20, ₹10, ₹100 and ₹500. Review the six other representatives only where they fill a remaining coverage gap. Compare related photos as one case and skip a candidate when photo rights cannot be substantiated. Confirm a reverse-to-front link only with evidence. A saved assisted action removes the case from this preset. Undo restores it. The ignored `assisted-review-local/modern-priority-audit.json` and `modern-priority-shortlist.csv` retain the reasoning and file references. The shortlist adds no training rows.

A2.3 still requires a reviewed, versioned training ledger with eligible modern ₹20 and representative negatives, plus identity- and session-checked evaluation data. Use first-party training photographs from a third set of physical notes and sessions if Roboflow rights remain unverified. Start with modern ₹20 and fill confirmed ₹10, ₹100 and ₹500 gaps. For the existing independent pilot, collect two distinct development-validation notes and two different holdout notes for each of modern ₹20, ₹200, ₹500 and ₹2,000. Capture front and reverse in even light, then front and reverse in dim light or at an oblique angle. That yields 32 positives per partition. Extend the same checklist to modern ₹10, ₹50 and ₹100 for 56 positives per partition. Collect five independent holdout negatives in each of the seven categories in the handover above, for 35 total. Use separate development negative scenes and separate calibration notes and sessions. Complete the metadata template with opaque note and session IDs and keep independent holdout out of training, model selection and calibration.
