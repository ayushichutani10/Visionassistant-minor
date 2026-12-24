# VisionAssistant — Currency Recognition Manual Review Checklist (Phases A28–A30)

> [!IMPORTANT]
> **Runtime Safety Status:** `CURRENCY_ENABLED=false` remains strictly enforced across all backend, agent, and companion APIs. No currency model training, automatic label approval, or runtime enablement has been performed during the A22–A33 sprint.

---

## 1. Protected Currency Assets (Verified Untouched)
- **Original Self-Captured Photographs:** `/Users/ayushichutani/Desktop/Currency-Self-Captured` (`171` files — verified untouched)
- **Isolated Currency Worktree:** `/Users/ayushichutani/Desktop/ayushicodes/Visionassistant-currency` on branch `feat/currency-recognition` (`57540c9`)
- **Approved Historical Manifest:** `ml/datasets/indian_currency_a1/a14-local/manifests/train.csv` (SHA-256 verified)
- **Human Assisted-Review Decisions:** `ml/datasets/indian_currency_a1/assisted-review-local/visual-decisions.json` (SHA-256 verified)
- **Automated Currency ML Infrastructure Tests:** `Visionassistant-currency/ml/tests` (`31 passed, 0 failed`)

---

## 2. Exact Steps Ayushi Must Complete Manually Before Training

1. **Launch the Assisted Currency Review Interface (in `Visionassistant-currency`):**
   ```bash
   cd /Users/ayushichutani/Desktop/ayushicodes/Visionassistant-currency
   /Users/ayushichutani/Desktop/ayushicodes/Visionassistant-minor/.venv/bin/python -m ml.currency.assisted_review_server
   ```
2. **Verify Remaining Unreviewed Photographs:**
   - Confirm or correct **denomination** (`₹10`, `₹20`, `₹50`, `₹100`, `₹200`, `₹500`, or `background/uncertain` — keeping `₹2000` outside the active scope without deleting historical records).
   - Confirm **front / back**, **design series** (modern Mahatma Gandhi New Series vs legacy), and **image quality** (`good`, `usable`, `poor/blurry`).
   - Do **not** guess on unclear frames — mark them `uncertain` or `exclude`.
3. **Confirm Physical-Note & Capture-Session Grouping (Leakage Prevention):**
   - Review side-by-side duplicate / near-duplicate clusters so photos of the **same physical banknote** or **same capture session** are never split across `train`, `val`, and independent camera `test` sets.
4. **Capture Any Remaining Underrepresented Denominations (If Needed):**
   - Run the coverage report after review to verify minimum sample counts per active denomination across multiple lighting conditions, angles, backgrounds, and non-currency `background` negatives.
5. **Run Non-Destructive Dataset Preparation & Leakage Audit:**
   - Convert approved originals (`HEIC`/`MPO` → API-compatible `JPEG` copies with EXIF orientation and SHA-256 provenance) without modifying `~/Desktop/Currency-Self-Captured`.
   - Confirm `0` physical-note or capture-session leakage warnings in the manifest validator.
6. **Train & Independently Evaluate MobileNetV3-Small on MacBook Air M4:**
   - Train only on explicitly human-approved photographs using the prepared CPU/M4 config with class-imbalance weighting and background rejection.
   - Verify per-denomination precision, recall, macro F1, confusion matrix, calibrated confidence thresholds, and false-positive rejection rate on the **independent camera holdout set**.
7. **Gate Runtime Enablement:**
   - Only after independent holdout accuracy and false-positive rejection meet documented accessibility safety thresholds should `CURRENCY_ENABLED=true` be considered in a dedicated reviewed PR.
