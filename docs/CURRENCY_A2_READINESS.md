# Currency Recognition Readiness — Phases A2.4, A2.5, and A2.6

**Branch / Worktree:** `feat/currency-recognition` (`/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-currency`)
**Runtime Policy:** Currency recognition remains **disabled** (`CURRENCY_ENABLED=false`) until human photograph review, leakage-free dataset partitioning, calibrated training, and independent camera holdout verification are completed and approved.

---

## 1. Audit of Existing MobileNetV3-Small Pipeline & Previous Experimental Results

* **Architecture:** `MobileNetV3-Small` (`ml/scripts/train_currency.py`, `backend/app/services/currency_model.py`, local ImageNet checkpoint `ml/models/mobilenet_v3_small-047dcff4.pth`, `5.95 MiB` exported checkpoint — ideal for Apple Silicon M4 CPU inference at `~56–78 ms`).
* **Previous controlled v2 results (`ml/reports/currency_optimization/report.md`):**
  * `baseline_v2` (8 classes, 534 val): `86.89%` accuracy, `0.8708` macro F1, `71.64%` ₹20 recall, `4.74 pp` ECE, `0/60` background false accepts.
  * `a_full` (8 classes, selected reference): `86.89%` accuracy, `0.8683` macro F1, `74.63%` ₹20 recall, `75.37%` darkest-quarter accuracy, `2.21 pp` ECE, `1/60` background false accepts (`< 0.90` confidence).
  * `d_full` (frozen BN): `85.58%` accuracy, `0.8558` macro F1, `64.18%` ₹20 recall.
* **Key findings carried forward:** Keep `MobileNetV3-Small`, keep `freeze_feature_bn: false`, preserve aspect-ratio padding (`224x224`, RGB `[114, 114, 114]`), disable flips (preserve readable numerals/text), retain tempered inverse-sqrt `WeightedRandomSampler`, and add post-hoc temperature scaling strictly on a held-out calibration split.

---

## 2. Proposed New Active Recognition Scope (`₹2000` Excluded)

* **Proposed 7-class active scope (`ml/configs/currency_m4_cpu_7class.json`):** `10`, `20`, `50`, `100`, `200`, `500`, `background`.
* **Rationale:** RBI withdrew `₹2000` banknotes from active circulation, and zero self-captured `₹2000` camera photographs exist in `~/Desktop/Currency-Self-Captured`.
* **Preservation guarantee:** Historical 8-class checkpoints (`ml/models/currency_mobilenetv3_small*.pth`), historical v2 reports, and the existing disabled backend runtime contract (`backend/app/services/currency_model.py`) remain completely untouched until an explicitly approved new model release replaces them.

---

## 3. Minimum Remaining Human & Dataset Requirements Before Training

Based on the verified read-only audit of `~/Desktop/Currency-Self-Captured` (`171` new readable photos; `0` corrupted; `0` exact duplicates; `2` near-duplicate pairs):

| Requirement | Current Self-Captured State | Minimum Target Before Final Training |
| --- | --- | --- |
| **Human review of 171 Desktop photos** | `0 / 171` reviewed (`60` high-uncertainty prioritized) | Review all `171` in A2.4 UI; confirm/correct denomination, side, series, quality, and partitions |
| **`background` hard negatives** | **`0`** self-captured | **`>= 40`–`60`** real camera negatives (tabletops, receipts, cards, hands, non-INR items) across >= 2 sessions |
| **Low-count classes (`₹50`, `₹20`, `₹100`, `₹10`)** | Provisional `₹50: 4`, `₹20: 10`, `₹100: 13`, `₹10: 19` | **`>= 25`–`30`** verified photos per denomination covering both front & back and modern designs (especially modern greenish-yellow `₹20`) |
| **Session independence (leakage prevention)** | Only `1` verified EXIF session per denomination (`Dec 13` iPhone 16 Pro: `20/50/100`; `Dec 14` iPhone 16 Plus: `10/200/500`) + `34` EXIF-stripped root photos | **`>= 2`–`3`** independent capture sessions on distinct physical notes per class so `train`, `validation`, `calibration`, and `camera_holdout` share **zero** physical notes and **zero** capture sessions |
| **Format & API compatibility** | `119` HEIC + `18` MPO + `79` photos `> 4096 px` | Handled automatically & non-destructively by `ml/scripts/prepare_currency_self_captured.py` (converts copies to `<= 2048 px` RGB JPEG with SHA-256 provenance) |

---

## 4. End-to-End Commands (After Human Review Completes)

### Step 1 — Launch Assisted Human Review UI (Phase A2.4)
```sh
cd ~/Desktop/ayushicodes/Visionassistant-currency && \
~/Desktop/ayushicodes/Visionassistant-minor/.venv/bin/python -m ml.tools.currency_self_captured serve \
  --source ~/Desktop/Currency-Self-Captured \
  --review-dir ~/Desktop/ayushicodes/Visionassistant-currency/ml/datasets/indian_currency_a1/self-captured-review-local \
  --port 8766
```
Open **http://127.0.0.1:8766/self-captured**. Use **Quick Mode (`Q`)**, **Grid & Bulk Group View (`G`)**, and **Side-by-Side Compare** to verify photographs.

### Step 2 — Non-Destructive Dataset Preparation & Leakage Check (Phase A2.5)
```sh
cd ~/Desktop/ayushicodes/Visionassistant-currency && \
~/Desktop/ayushicodes/Visionassistant-minor/.venv/bin/python -m ml.scripts.prepare_currency_self_captured prepare \
  --source ~/Desktop/Currency-Self-Captured \
  --review-dir ml/datasets/indian_currency_a1/self-captured-review-local \
  --output ml/datasets/indian_currency_a1/derived-self-captured-v1 \
  --max-dimension 2048 --jpeg-quality 92

~/Desktop/ayushicodes/Visionassistant-minor/.venv/bin/python -m ml.scripts.prepare_currency_self_captured validate \
  --dataset-dir ml/datasets/indian_currency_a1/derived-self-captured-v1
```

### Step 3 — Independent Camera Evaluation & Calibration (Phase A2.6)
```sh
cd ~/Desktop/ayushicodes/Visionassistant-currency && \
~/Desktop/ayushicodes/Visionassistant-minor/.venv/bin/python -m ml.scripts.evaluate_currency_independent \
  --dataset-dir ml/datasets/indian_currency_a1/derived-self-captured-v1 \
  --manifest ml/datasets/indian_currency_a1/derived-self-captured-v1/manifests/camera_holdout.csv \
  --checkpoint <approved-checkpoint.pth> \
  --output ml/reports/currency_independent_eval
```
