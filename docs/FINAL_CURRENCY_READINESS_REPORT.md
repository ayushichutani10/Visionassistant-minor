# VisionAssistant — Final Currency Recognition Readiness Report

**Worktree / Branch:** `Visionassistant-currency` (`feat/currency-recognition`)  
**Hardware Benchmarked:** Apple Silicon MacBook Air M4 (`mps` + `cpu`)  
**Default Runtime State:** **`CURRENCY_ENABLED=false`** *(strictly preserved — NOT enabled in the integrated application)*  
**Selected Calibrated Model Artifact (local, gitignored):** `ml/models/currency_selected_v3_calibrated.pth` (`torchvision.efficientnet_b0`, `15.60 MiB`, `16,353,919 bytes`, SHA-256 `fcae37654b1c2fc26ea4a5e65fedf416ff052e29746b3026de0ff3f1261e4fa2`, temperature `T = 0.5806`)

---

## 1. Executive Verdict (Evidence-Based GO / NO-GO Gate)

| Target Deployment Scope | Verdict | Rationale |
| --- | --- | --- |
| **Unsupervised Blind-User Default Production (`CURRENCY_ENABLED=true` by default)** | **NO-GO** *(Keep `CURRENCY_ENABLED=false`)* | Blocked by 4 verified evidence gaps: `0` self-captured physical-camera background negatives, sparse multi-session physical holdout for `₹10`/`₹20`/`₹50` (`8`/`4`/`5` photos) and `0` old-series physical notes, `15/63` (`23.8%`) false accepts on withdrawn `₹2000` OOD notes at `thr=0.90`, and single-label classifier inability to flag mixed multi-note frames. |
| **Controlled Opt-In Evaluation / Guided Demo (`CURRENCY_ENABLED=true`, `CURRENCY_CONFIDENCE_THRESHOLD=0.90`)** | **CONDITIONAL GO** | Major verified accuracy and robustness leap over every prior baseline: `94.44%` Top-1 / `98.75%` accepted accuracy on independent `test_v2`, `81.70%` Top-1 (`+16.34 pp` over C5) / `95.70%` accepted accuracy on 153 independent real iPhone photos (`camera_holdout`), `0/60` background false accepts across all thresholds, `80.00%` Top-1 on real cropped notes (`+60.00 pp` over C5), `17.31 ms` median MPS latency (`512.1 MiB` standalone peak RSS), and localized EN/HI/TA safe-abstention responses. |

---

## 2. Completed Phases Summary

| Phase | Status | Verified Deliverable |
| --- | --- | --- |
| **C1 — Human-Assisted Verification** | Completed | `171 / 171` self-captured iPhone Indian banknote photographs manually reviewed by Ayushi (`self-captured-decisions.json`). All `171` original photographs preserved untouched. |
| **C2 — Dataset Preparation & Audit** | Completed | EXIF/session grouping, exact & perceptual duplicate checks, quality-tier tagging (`clean`, `useful_variation`, `challenging`), front/back/series & occlusion flags. |
| **C3 — Leakage-Free 7-Class Consolidation** | Completed | Frozen manifests in `ml/datasets/currency_c3_7class/` (`status: FROZEN_BEFORE_TRAINING`, `leakage_free: true`, `issue_count: 0`, `cross_split_near_duplicates: []`). |
| **C4 — Baseline & Multi-Backbone Training (M4 MPS)** | Completed | Trained and compared `MobileNetV3-Small` (C4 standard & robust), `MobileNetV3-Large` (v3), and `EfficientNet-B0` (v3) with quarter-turn rotation (`0/90/180/270`), partial-crop, perspective, low-light gamma, blur, and erasing augmentations (`ml/scripts/train_currency_v3.py`). |
| **C5 — Independent Evaluation & Calibration** | Completed | Strict `validation.csv`-only winner selection (`v3_effnet_b0`), temperature calibration strictly on `calibration.csv` (`T = 0.5806`), independent evaluation across `test_v2`, `camera_holdout`, `test_combined`, withdrawn `₹2000`, `stress_multinote`, 8-axis controlled stress tests, and isolated MPS/CPU latency + RSS (`ml/scripts/evaluate_currency_v3.py`). |
| **C6 — Production-Ready Backend Inference Interface** | Completed | Upgraded `backend/app/services/currency_model.py` and `backend/app/services/currency.py` with allowlisted multi-architecture `weights_only=True` loading, temperature validation, confidence + margin + normalized-entropy abstention guards, withdrawn `₹2000` rejection, localized EN/HI/TA messages, and default-disabled `CURRENCY_ENABLED=false`. |
| **C7 — Verification & Regression Testing** | Completed | Real-model end-to-end FastAPI `POST /api/v1/analyze` verification (EN/HI/TA + background + disabled-default `501`), plus full `ml/tests` and `backend/tests` regression suites passing (`0` failures). |
| **C8 — Finalization & Integration Handover** | Completed | `docs/FINAL_CURRENCY_READINESS_REPORT.md` and `docs/CURRENCY_INTEGRATION_HANDOVER.md` written; verified code, reports, and tests committed and pushed to `origin/feat/currency-recognition` without raw photos or `.pth` binaries. |

---

## 3. Dataset Statistics, Imbalance & Leakage Audit

Frozen dataset: `ml/datasets/currency_c3_7class/dataset.json` (`schema_version: c3_v1`, `seed: 42`).  
Active supported scope: **7 classes** (`10`, `20`, `50`, `100`, `200`, `500`, `background`).  
Excluded unsupported denomination: **withdrawn `₹2000`** (isolated into a 63-image out-of-distribution rejection stress set).

| Split | Total | ₹10 | ₹20 | ₹50 | ₹100 | ₹200 | ₹500 | background | Notes / Sources |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `train` | **2,034** | 318 | 311 | 325 | 299 | 207 | 267 | 307 | Kaggle v2 audited (1,863), Meshram INR/THB (133), Self-captured Session 1 (16), A1.4 synthetic (16), fixtures/CC0 (6). Imbalance ratio: `1.57`. |
| `validation` | **446** | 67 | 67 | 69 | 62 | 51 | 70 | 60 | Used strictly for model selection; zero test leakage. |
| `calibration` | **175** | 25 | 25 | 25 | 25 | 25 | 25 | 25 | Perfectly balanced (25/class); used strictly for post-hoc temperature scaling. |
| `test_v2` | **432** | 69 | 69 | 68 | 62 | 48 | 56 | 60 | Held-out multi-source benchmark (372 banknotes + 60 backgrounds). |
| `camera_holdout` | **153** | 8 | 4 | 5 | 12 | 64 | 60 | 0 | 100% session-isolated real iPhone photos (Sessions 2 & 3 only). |
| `test_combined` | **585** | 77 | 73 | 73 | 74 | 112 | 116 | 60 | Combined independent holdout (`test_v2` + `camera_holdout`). |
| `stress_unsupported_2000` | **63** | — | — | — | — | — | — | — | Withdrawn `₹2000` notes evaluated strictly for safe abstention. |
| `stress_multinote` | **2** | — | — | — | — | — | — | — | Session 1 mixed multi-note captures. |

### Dataset Integrity & Known Structural Gaps
- **Leakage Verification:** `leakage_free = true`, `issue_count = 0`, `cross_split_near_duplicates = []`. All `171` original photographs in `~/Desktop/Currency-Self-Captured` remain untouched.
- **Self-Captured Distribution (`171` confirmed):** `16` single-note Session 1 photos -> `train`; `2` multi-note Session 1 photos -> `stress_multinote`; `153` Session 2 & 3 photos -> `camera_holdout` (`42` clean, `68` useful_variation, `43` challenging; `50` front, `101` back, `2` unknown; `153` modern series, `0` old series; `79` folded, `20` cropped, `59` occluded, `17` multiple_notes).
- **Structural Gaps:**
  1. `0` self-captured physical-camera `background` negatives.
  2. Sparse low-denomination physical holdout (`₹10`: 8, `₹20`: 4, `₹50`: 5) and single-session physical capture for `₹10` and `₹500`.
  3. `39 / 60` (`65%`) of `camera_holdout` `₹500` images are folded with heavy occlusion.

---

## 4. Model Comparison (Validation Selection & Independent Test Benchmarks)

### 4.1 Validation-Only Model Selection (`validation.csv`, `n = 446`)
Model selection used `validation.csv` **exclusively** (`score = val_macro_f1 - 0.01 * bg_false_accepts_085`) before touching any test split:

| Candidate | Architecture | Size (MiB) | Val Top-1 | Val Top-2 | Val Macro F1 | Val ECE (pre-cal) | Val BG FA (`0.85`) | Val 4-Rot TTA F1 | Selected? |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline_v2_a_full` | `mobilenet_v3_small` (legacy 8-class) | 5.95 | `86.55%` | `94.84%` | `0.8676` | `0.0363` | `0 / 60` | `0.8685` | Baseline |
| `c5_mnv3_small` | `mobilenet_v3_small` (C4 robust + C5 cal) | 5.95 | `89.91%` | `93.50%` | `0.8979` | `0.0218` | `0 / 60` | `0.9072` | Prior C5 |
| `v3_mnv3_large` | `mobilenet_v3_large` (v3 aug, full FT) | 16.25 | `97.76%` | `99.33%` | `0.9777` | `0.1033` | `0 / 60` | `0.9657` | Runner-up (`-0.0001` F1) |
| **`v3_effnet_b0`** | **`efficientnet_b0` (v3 aug, full FT)** | **15.59** | **`97.76%`** | **`98.88%`** | **`0.9778`** | **`0.0868`** | **`0 / 60`** | **`0.9736`** | **SELECTED** |

*Note:* Single-pass inference beat 4-rotation TTA on validation (`0.9778` vs `0.9736`) because v3 quarter-turn training augmentations already bake rotational invariance into the weights without incurring 4× inference latency.

### 4.2 Temperature Calibration (`calibration.csv`, `n = 175`)
Fitting temperature scaling strictly on `calibration.csv` for `v3_effnet_b0`:
- **Fitted Temperature:** `T = 0.5806` (compensates for `label_smoothing = 0.05` underconfidence)
- **NLL:** `0.15072` -> **`0.10262`**
- **ECE (10-bin):** `0.06131` -> **`0.03128`** (49% calibration error reduction)
- **Calibration Split Accuracy:** `95.43%` Top-1, `0.9544` Macro F1

### 4.3 Independent Held-Out Comparison Across All 4 Models

| Model | `test_v2` Top-1 / F1 (`n=432`) | `test_v2` Acc@0.85 / BG FA | `camera_holdout` Top-1 / F1 (`n=153`) | `camera_holdout` Acc@0.85 | `test_combined` Top-1 / F1 (`n=585`) | `₹2000` OOD Abstain (`0.85` / `0.90`) |
| --- | --- | --- | --- | ---: | --- | --- |
| `baseline_v2_a_full` | `83.56%` / `0.8426` | `93.31%` / `0/60` | `58.17%` / `0.4313` | `76.54%` | `76.92%` / `0.7772` | `58.73%` / `66.67%` |
| `c5_mnv3_small` | `86.81%` / `0.8748` | `94.12%` / `0/60` | `65.36%` / `0.5201` | `83.33%` | `81.20%` / `0.8137` | `77.78%` / `85.71%` |
| `v3_mnv3_large` *(uncal `T=1.0`)* | `95.60%` / `0.9581` | `98.58%` / `0/60` | `82.35%` / `0.7419` | `98.08%` | `92.14%` / `0.9220` | `92.06%` / `95.24%` |
| **`v3_effnet_b0` *(SELECTED, cal `T=0.5806`)*** | **`94.44%` / `0.9474`** | **`98.78%` / `0/60`** | **`81.70%` / `0.7627`** | **`94.39%`** | **`91.11%` / `0.9099`** | **`69.84%` / `76.19%`** |

*Scientific Observation on OOD Trade-off:* `v3_effnet_b0` was selected strictly on `validation.csv` and was NOT retroactively swapped after viewing test metrics. Notably, sharpening `T = 0.5806` improved in-distribution ECE (`0.0613` -> `0.0313`) while reducing OOD `₹2000` abstention compared to uncalibrated `T = 1.0` models. Operating `v3_effnet_b0` at **`CURRENCY_CONFIDENCE_THRESHOLD=0.90`** (default in `backend/app/config.py`) partially mitigates this (`76.19%` `₹2000` abstention; `85.71%` at `0.95`) while delivering **`98.07%` accepted accuracy on `test_combined`** and **`95.70%` accepted accuracy on `camera_holdout`**.

---

## 5. Detailed Independent Evaluation (`v3_effnet_b0`, Calibrated `T = 0.5806`)

### 5.1 Per-Class Precision, Recall & F1

#### `test_v2` (`n = 432`: 372 banknotes + 60 backgrounds)
| Class | Support | Predicted | TP | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `₹10` | 69 | 65 | 62 | `95.38%` | `89.86%` | `0.9254` |
| `₹20` | 69 | 65 | 64 | `98.46%` | `92.75%` | `0.9552` |
| `₹50` | 68 | 68 | 60 | `88.24%` | `88.24%` | `0.8824` |
| `₹100` | 62 | 65 | 59 | `90.77%` | `95.16%` | `0.9291` |
| `₹200` | 48 | 49 | 48 | `97.96%` | `100.00%` | `0.9897` |
| `₹500` | 56 | 56 | 55 | `98.21%` | `98.21%` | `0.9821` |
| `background` | 60 | 64 | 60 | `93.75%` | `100.00%` | `0.9677` |

**`test_v2` Confusion Matrix (`actual \ predicted`):**
```text
actual\pred   10   20   50  100  200  500   bg
10            62    1    5    0    0    0    1
20             1   64    1    0    1    0    2
50             1    0   60    6    0    1    0
100            1    0    2   59    0    0    0
200            0    0    0    0   48    0    0
500            0    0    0    0    0   55    1
background     0    0    0    0    0    0   60
```

#### `camera_holdout` (`n = 153` Real Session-Isolated iPhone Photos)
| Class | Support | Predicted | TP | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `₹10` | 8 | 18 | 6 | `33.33%` | `75.00%` | `0.4615` |
| `₹20` | 4 | 12 | 4 | `33.33%` | `100.00%` | `0.5000` |
| `₹50` | 5 | 5 | 5 | `100.00%` | `100.00%` | `1.0000` |
| `₹100` | 12 | 16 | 12 | `75.00%` | `100.00%` | `0.8571` |
| `₹200` | 64 | 52 | 51 | `98.08%` | `79.69%` | `0.8793` |
| `₹500` | 60 | 47 | 47 | `100.00%` | `78.33%` | `0.8785` |
| `background` | 0 | 3 | 0 | — | — | — |

**`camera_holdout` Confusion Matrix (`actual \ predicted`):**
```text
actual\pred   10   20   50  100  200  500   bg
10             6    0    0    0    1    0    1
20             0    4    0    0    0    0    0
50             0    0    5    0    0    0    0
100            0    0    0   12    0    0    0
200           10    0    0    1   51    0    2
500            2    8    0    3    0   47    0
background     0    0    0    0    0    0    0
```
*Error Pattern Analysis:* The two dominant raw-prediction confusions on folded/occluded real phone photos are folded orange-brown `₹200` corners predicted as chocolate-brown `₹10` (10 photos) and folded greenish-grey `₹500` backs predicted as greenish-yellow `₹20` (8 photos). Confidence gating (`>= 0.90`) filters most of these out, raising `camera_holdout` accepted accuracy from `81.70%` raw Top-1 to **`95.70%`** (`89/93` accepted correct, `60` safely abstained).

#### `test_combined` (`n = 585`: 525 banknotes + 60 backgrounds)
| Class | Support | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| `₹10` | 77 | `81.93%` | `88.31%` | `0.8500` |
| `₹20` | 73 | `88.31%` | `93.15%` | `0.9067` |
| `₹50` | 73 | `89.04%` | `89.04%` | `0.8904` |
| `₹100` | 74 | `87.65%` | `95.95%` | `0.9161` |
| `₹200` | 112 | `98.02%` | `88.39%` | `0.9296` |
| `₹500` | 116 | `99.03%` | `87.93%` | `0.9315` |
| `background` | 60 | `89.55%` | `100.00%` | `0.9449` |

---

### 5.2 Real-Camera Quality, Fold/Crop/Occlusion & Front/Back Slices (`camera_holdout`, `n = 153`)

| Slice | Count | C5 Small Top-1 | **v3 EfficientNet-B0 Top-1** | Coverage (`thr=0.85`) | Accepted Acc (`thr=0.85`) | Abstained (`thr=0.85`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`clean`** | 42 | `83.33%` | **`85.71%`** | `83.33%` | **`94.29%`** | 7 |
| **`useful_variation`** | 68 | `52.94%` | **`82.35%`** (`+29.41 pp`) | `67.65%` | **`95.65%`** | 22 |
| **`challenging`** | 43 | `67.44%` | **`76.74%`** (`+9.30 pp`) | `60.47%` | **`92.31%`** | 17 |
| **`folded`** | 79 | `60.76%` | **`77.22%`** (`+16.46 pp`) | `60.76%` | **`93.75%`** | 31 |
| **`cropped`** | 20 | `20.00%` | **`80.00%`** (`+60.00 pp`) | `65.00%` | **`92.31%`** | 7 |
| **`heavy_occlusion`** | 54 | — | **`81.48%`** | `62.96%` | **`97.06%`** | 20 |
| **`blur`** | 4 | — | `75.00%` | `50.00%` | `100.00%` (`2/2`) | 2 |
| **`poor_lighting`** | 1 | — | `0.00%` | `0.00%` | — *(safely abstained)* | 1 |
| **`multiple_notes`** *(primary note)* | 17 | — | `94.12%` | `76.47%` | `100.00%` (`13/13`) | 4 |
| **`side_front`** | 50 | — | **`86.00%`** | `82.00%` | **`95.12%`** | 9 |
| **`side_back`** | 101 | — | **`79.21%`** | `63.37%` | **`93.75%`** | 37 |

---

### 5.3 Controlled 8-Axis Robustness Stress Suite (`test_v2`, `n = 432` per condition)

| Perturbation Condition | Top-1 Acc | Macro F1 | Banknote Coverage (`0.85`) | Accepted Acc (`0.85`) | BG False Accepts (`0.85`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clean `test_v2` baseline | `94.44%` | `0.9474` | `88.44%` | `98.78%` | `0 / 60` |
| **Rotated 90° (`rot_90`)** | `94.21%` | `0.9449` | `89.25%` | `97.89%` | `0 / 60` |
| **Rotated 180° (`rot_180`)** | `93.29%` | `0.9364` | `88.98%` | `96.98%` | `0 / 60` |
| **Rotated 270° (`rot_270`)** | `93.52%` | `0.9370` | `88.17%` | `98.17%` | `0 / 60` |
| **Low light (`dark_045`, 45% brightness)** | `95.60%` | `0.9588` | `90.59%` | `98.22%` | `0 / 60` |
| **Cropped 60% (`cropped_60`)** | `95.83%` | `0.9595` | `89.78%` | `99.10%` | `0 / 60` |
| **Overexposed (`bright_165`, 165% brightness)** | `82.64%` | `0.8220` | `72.04%` | `93.28%` | `0 / 60` |
| **Gaussian blur (`blur_25`, radius 2.5)** | `77.78%` | `0.7762` | `61.83%` | `95.65%` | `0 / 60` |
| **30% black-patch occlusion (`occluded_30`)** | `77.78%` | `0.7793` | `65.05%` | `93.39%` | `0 / 60` |

*Key Takeaway:* Rotation (`90°/180°/270°`), low-light darkening, and 60% cropping caused essentially zero accuracy degradation (`93.3%–95.8%` Top-1, `0/60` BG FA). Harsh overexposure, heavy blur, and 30% solid occlusion properly caused the confidence gate to abstain more frequently (`61.8%–72.0%` coverage) while maintaining `93.3%–95.7%` accepted accuracy and `0/60` background false accepts.

---

### 5.4 Safety & Runtime Abstention Policy Sweep

Exact backend runtime policy (`backend/app/services/currency.py`): abstains whenever `confidence < threshold` OR `(top1 - top2) < 0.10` OR `normalized_entropy > 0.55` OR `label == "background"` OR `label not in {"10","20","50","100","200","500"}`.

| Threshold | `test_v2` Cov / Acc / BG FA | `camera_holdout` Cov / Acc | `test_combined` Cov / Acc / BG FA | `₹2000` OOD Safe Abstain (`n=63`) |
| ---: | --- | --- | --- | ---: |
| `0.80` | `90.59%` / `98.22%` / `0/60` | `75.16%` / `92.17%` | `86.10%` / `96.68%` / `0/60` | `61.90%` (`39/63`) |
| `0.85` | `88.44%` / `98.78%` / `0/60` | `69.93%` / `94.39%` | `83.05%` / `97.71%` / `0/60` | `69.84%` (`44/63`) |
| **`0.90` *(Recommended)*** | **`86.29%` / `98.75%` / `0/60`** | **`60.78%` / `95.70%`** | **`78.86%` / `98.07%` / `0/60`** | **`76.19%` (`48/63`)** |
| `0.95` | `82.80%` / `99.35%` / `0/60` | `50.98%` / `98.72%` | `73.52%` / `99.22%` / `0/60` | `85.71%` (`54/63`) |

*Multi-Note Stress Set (`stress_multinote`, `n=2` Session 1 mixed-denomination frames):* `0 / 2` abstained at `0.85`, confirming that a single-label image classifier locks onto the visually dominant note rather than detecting the presence of multiple bills.

---

## 6. Apple Silicon M4 Latency & Memory (Isolated Standalone Subprocess, `n = 50` Real Holdout Photos)

| Device | Cold Model Load | End-to-End Median | End-to-End p95 | Forward-Only Median | Checkpoint Size | Standalone Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Apple Silicon MPS** | `145.21 ms` | **`17.31 ms`** | **`21.13 ms`** | `5.95 ms` | `15.60 MiB` | **`512.1 MiB`** |
| **CPU (M4)** | `57.10 ms` | **`88.92 ms`** | **`91.96 ms`** | `80.81 ms` | `15.60 MiB` | **`381.7 MiB`** |

---

## 7. Known Limitations & Explicit Blockers Requiring Human Action

1. **No Counterfeit Detection (Permanent Safety Boundary):** VisionAssistant performs denomination recognition only and NEVER checks security threads, watermarks, intaglio printing, or note authenticity. Spoken EN/HI/TA templates strictly use hedging phrasing (`"This appears to be a {denomination} rupee note."`) and never claim authenticity.
2. **Blocker 1 — Zero Self-Captured Physical Background Negatives:** Ayushi needs to capture `60–100` real iPhone photos of empty hands, tables, wallets, receipts, cards, and cluttered rooms across 2+ sessions so physical-camera false-accept rate can be audited directly.
3. **Blocker 2 — Sparse Low-Denomination & Old-Series Physical Captures:** Ayushi needs to capture additional independent multi-session iPhone photos of `₹10` (+30), `₹20` (+30), `₹50` (+30), and pre-2016 old-series `₹10`/`₹20`/`₹50`/`₹100` notes if old-series support is desired.
4. **Blocker 3 — Withdrawn `₹2000` & Multi-Note Safety:** Because magenta `₹2000` shares visual similarity with lavender `₹100` (`13/63` false-accepted as `₹100` at `thr=0.90`), either adding an explicit `"unsupported_or_other"` / OOD energy threshold or collecting `₹2000` OOD calibration samples is recommended before unsupervised release. For multi-note frames, a lightweight banknote detector or framing prompt ("show one whole note at a time") is required.
5. **Blocker 4 — Live Physical iPhone 16 & VoiceOver QA:** Automated tests and static holdouts do not substitute for live iPhone 16 camera + VoiceOver verification under real indoor/outdoor lighting.

---

## 8. Reproducible Evaluation Artifacts (Committed)

- Full JSON report: `ml/reports/currency_v3_eval/v3_full_evaluation.json`
- Per-class CSVs, confusion matrices, and threshold sweeps:
  - `ml/reports/currency_v3_eval/test_v2/selected_v3_effnet_b0/`
  - `ml/reports/currency_v3_eval/camera_holdout/selected_v3_effnet_b0/`
  - `ml/reports/currency_v3_eval/test_combined/selected_v3_effnet_b0/`
- Training & evaluation scripts: `ml/scripts/train_currency_v3.py`, `ml/scripts/evaluate_currency_v3.py`
- Regression tests: `backend/tests/test_currency.py`, `ml/tests/test_currency_v3.py`
