# VisionAssistant — Currency Recognition C3–C6 Training, Calibration & Independent Evaluation Report

**Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-currency`  
**Branch:** `feat/currency-recognition`  
**Hardware:** Apple Silicon MacBook Air M4 (`mps` training & inference + CPU benchmark)  
**Default Runtime Safety State:** **`CURRENCY_ENABLED=false`** *(strictly preserved as default — NOT enabled for unsupervised production use; see Section 6 Go/No-Go Gate).*

---

## 1. Phase C3 — Human-Verified Dataset Consolidation (`ml/datasets/currency_c3_7class`)

All **171 / 171** self-captured Indian banknote photographs in `~/Desktop/Currency-Self-Captured` were verified by Ayushi via the assisted review UI (`self-captured-decisions.json`, zero original files modified or deleted) and consolidated non-destructively into a frozen, zero-leakage 7-class dataset (`ml/scripts/consolidate_currency_c3.py`):

- **Active 7-Class Scope:** `10`, `20`, `50`, `100`, `200`, `500`, `background` (withdrawn `₹2000` intentionally excluded into a dedicated 63-image rejection stress split).
- **Leakage Audit:** `leakage_free = true`, `issue_count = 0`, `cross_split_near_duplicates = []`.
- **Self-Captured Split Isolation (171 confirmed photos):**
  - Session 1 (`16` single-note photos) -> `train`; Session 1 multi-note (`2` photos) -> `stress_multinote`.
  - Sessions 2 & 3 (`153` photos, 100% session-isolated from training!) -> `camera_holdout`.

| Split | Samples | 10 | 20 | 50 | 100 | 200 | 500 | background |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train` | **2,034** | 318 | 311 | 325 | 299 | 207 | 267 | 307 |
| `validation` | **446** | 67 | 67 | 69 | 62 | 51 | 70 | 60 |
| `calibration` | **175** | 25 | 25 | 25 | 25 | 25 | 25 | 25 |
| `test_v2` | **432** | 69 | 69 | 68 | 62 | 48 | 56 | 60 |
| `camera_holdout` *(Sessions 2–3)* | **153** | 8 | 4 | 5 | 12 | 64 | 60 | 0 |
| `test_combined` | **585** | 77 | 73 | 73 | 74 | 112 | 116 | 60 |
| `stress_unsupported_2000` | **63** | — | — | — | — | — | — | *(₹2000 OOD)* |

---

## 2. Phase C4 — MobileNetV3-Small Training Comparison (Validation Selection, 446 Samples)

Two 7-class `torchvision.mobilenet_v3_small` models (`IMAGENET1K_V1` pretrained, 5 head epochs + 13 fine-tune epochs, seed `42`, label smoothing `0.05`, Apple Silicon MPS) were trained and compared against `baseline_v2_a_full` on the frozen `validation` split:

| Model Candidate | Config Highlights | Val Top-1 | Val Macro F1 | Darkest-Quarter Acc | BG False Accepts | Training Time |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `baseline_v2_a_full` *(legacy 8-class projected)* | Prior baseline | `86.55%` | `0.8676` | `71.43%` | `0 / 60` | — |
| `c4_standard` | Balanced sampling, standard aug (`470.1 s`) | `88.79%` | `0.8869` | `78.57%` | `0 / 60` | `470.1 s` |
| **`c4_robust` (SELECTED — Best Ep 16)** | Low-light + RandomErasing + `camera_boost=4.0`, `a14_boost=1.5` | **`89.91%`** | **`0.8979`** | **`80.36%`** | **`0 / 60`** | `455.6 s` |

---

## 3. Phase C5 — Temperature Calibration & Independent Evaluation

- **Selected Calibrated Checkpoint (local artifact, gitignored):** `ml/models/currency_mobilenetv3_small_c5_calibrated.pth` (`5.95 MiB`, `6,235,513 bytes`, SHA-256 `3ffbb4291eb82eb113c4de17bbb5c6341f39d24a5c8da73ead65f1177754240d`).
- **Calibration Split (`175` samples, 25/class):** Temperature scaling (`T = 0.7055`) reduced NLL from `0.3119` -> **`0.2790`** and cut ECE in half from `0.0701` -> **`0.0303`** (`top-1 = 90.86%`, `top-2 = 97.14%`, `macro F1 = 0.9067`).

### Independent Test & Real Camera Holdout Comparison
| Split | Model | Samples | Top-1 Acc | Top-2 Acc | Macro F1 | ECE | BG False Accepts (`thr=0.85`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`test_v2`** | `baseline_v2_a_full` | 432 | `83.56%` | `95.83%` | `0.8426` | `0.0550` | `0 / 60` |
| **`test_v2`** | **`c5_calibrated` (`robust`)** | 432 | **`86.81%`** (`+3.25 pp`) | **`96.53%`** | **`0.8748`** (`+3.22 pp`) | **`0.0399`** | **`0 / 60`** (`94.12%` accepted acc) |
| **`camera_holdout`** *(Real iPhone)* | `baseline_v2_a_full` | 153 | `58.17%` | `77.12%` | `0.4313` | `0.2136` | N/A (`0` bg) |
| **`camera_holdout`** *(Real iPhone)* | **`c5_calibrated` (`robust`)** | 153 | **`65.36%`** (`+7.19 pp`) | **`85.62%`** (`+8.50 pp`) | **`0.5201`** (`+8.88 pp`) | **`0.1118`** | N/A (`83.33%` accepted acc at `thr=0.85`) |
| **`test_combined`** | `baseline_v2_a_full` | 585 | `76.92%` | `90.94%` | `0.7772` | `0.0933` | `0 / 60` |
| **`test_combined`** | **`c5_calibrated` (`robust`)** | 585 | **`81.20%`** (`+4.28 pp`) | **`93.68%`** | **`0.8137`** (`+3.65 pp`) | **`0.0311`** | **`0 / 60`** (`91.95%` accepted acc) |

### Independent Camera Holdout Quality-Slice Breakdown (`153` Real iPhone Photos)
| Holdout Slice | Count | Baseline Top-1 | Selected Top-1 | Selected Accepted Acc (`thr=0.50`) | Honest Assessment |
| --- | ---: | ---: | ---: | ---: | --- |
| **`clean`** | 42 | `76.19%` | **`83.33%`** | **`91.89%`** (`88.1%` cov) | Strong on clear tabletop / full-frame notes |
| **`useful_variation`** | 68 | `50.00%` | `52.94%` | `60.38%` (`77.9%` cov) | Modest gain; angle/lighting domain gap remains |
| **`challenging`** | 43 | `53.49%` | **`67.44%`** | `67.65%` (`79.1%` cov) | `+13.95 pp` jump from low-light & erasing aug |
| **`folded`** | 79 | `53.16%` | **`60.76%`** | `66.13%` (`78.5%` cov) | Improved `+7.60 pp`, still requires framing guidance |
| **`cropped`** | 20 | `20.00%` | **`20.00%`** | `21.43%` (`70.0%` cov) | **Weakness:** cropped/partial notes remain unreliable |

### Stress Tests & Recommended Confidence Threshold
- **Unsupported `₹2000` Stress Set (`63` images):** Safe abstention rate is `60.3%` at `thr=0.70`, `71.4%` at `thr=0.80`, **`77.8%` at `thr=0.85`**, **`85.7%` at `thr=0.90`**, and `88.9%` at `thr=0.95`.
- **Multi-Note Stress Set (`2` Session 1 images):** `50.0%` (`1/2`) safely abstained across thresholds.
- **Recommended Operational Threshold for Opt-In Testing:** **`CURRENCY_CONFIDENCE_THRESHOLD=0.85`** (or `0.90` for strict high-precision demos), delivering `94.12%` accepted accuracy on `test_v2`, `83.33%` accepted accuracy on real camera holdout, `0/60` background false accepts, and `77.8%–85.7%` safe abstention on withdrawn `₹2000` notes.

---

## 4. Apple Silicon M4 Inference Latency & Memory (`n=50` Real Holdout Images)

| Device | End-to-End Median | End-to-End p95 | Forward-Only Median | Process Peak RSS | Checkpoint Size |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Apple Silicon MPS** | **`12.33 ms`** | `16.02 ms` | `4.11 ms` | `737.4 MiB` | `5.95 MiB` |
| **CPU (M4)** | **`35.58 ms`** | `38.41 ms` | `27.51 ms` | `577.4 MiB` | `5.95 MiB` |

---

## 5. Phase C6 — Backend Service & Verification
- `backend/app/services/currency_model.py` & `currency.py`:
  - Supports both 7-class (`ACTIVE_CLASSES`) and legacy 8-class checkpoints with strict temperature validation (`T > 0`, finite).
  - Deterministically abstains (`rejection_reason="ambiguous"`, `denomination=None`) if any legacy checkpoint outputs withdrawn `"2000"`.
  - Preserves **`CURRENCY_ENABLED=false`** as the strict default (zero model loading when disabled).
- **Automated Verification:** All `backend/tests` + `ml/tests` pass (`0` failures); all `171` original photographs in `~/Desktop/Currency-Self-Captured` remain untouched.

---

## 6. Honest Production Go/No-Go Gate

**Decision: KEEP `CURRENCY_ENABLED=false` BY DEFAULT (Ready for Controlled Opt-In Evaluation Only — NOT Certified for Unsupervised Production Use).**

Remaining data & safety prerequisites before enabling currency recognition for blind/low-vision users:
1. **Collect Independent Self-Captured `background` Negatives:** Currently `0` self-captured background photos in `camera_holdout` (hands, tables, wallets, non-currency paper).
2. **Expand Self-Captured `₹10`, `₹20`, and `₹50` Multi-Session Coverage:** `camera_holdout` currently has `₹10` (`8` photos, `37.5%` recall), `₹20` (`4` photos), and `₹50` (`5` photos, `20.0%` recall).
3. **Address Cropped/Partial Banknote Reliability (`20.0%` Top-1):** Combine framing guidance (`partial_visibility` / `move_farther`) with live physical camera testing before trusting partial views.
4. **Live Physical Camera & VoiceOver QA:** Test live iPhone 16 / MacBook webcam captures under real indoor/outdoor lighting and verify spoken EN/HI/TA uncertainty prompts.
