# Currency model validation and error analysis

## Scope

Evaluated the epoch-13 baseline on CPU with the same EXIF correction, aspect fit, 224 × 224 ImageNet-mean padding, and normalization used during training. The validation manifest matched the SHA-256 recorded at training time. The reserved test manifest and its images were outside this evaluation. All scores below use the prepared validation labels, including cases flagged for later review.

Run from the repository root with `.venv/bin/python ml/scripts/evaluate_currency.py`. The evaluator writes aggregate CSV and JSON files and local review grids under this directory. The `local/` folder is Git-ignored because it contains banknote thumbnails and per-image predictions.

## Overall and class results

**Top-1 accuracy 86.14% (460/534), top-2 accuracy 93.63% (500/534), macro F1 0.8626.** The correct class was runner-up for 40 of the 74 top-1 misses. Without a confidence threshold, 0/60 background images were classified as a denomination, and 8/474 banknote images were classified as background (1.69%). The 60 validation backgrounds provide limited evidence about false acceptance on unfamiliar scenes.

![Validation confusion matrix with raw counts and row-normalized percentages](confusion_matrix.png)

| Actual class | Support | Precision | Recall / class accuracy | F1 |
|---|---:|---:|---:|---:|
| ₹10 | 69 | 73.68% | 81.16% | 0.7724 |
| ₹20 | 69 | 100.00% | 69.57% | 0.8205 |
| ₹50 | 68 | 70.59% | 88.24% | 0.7843 |
| ₹100 | 62 | 94.12% | 77.42% | 0.8496 |
| ₹200 | 48 | 89.80% | 91.67% | 0.9072 |
| ₹500 | 70 | 88.16% | 95.71% | 0.9178 |
| ₹2000 | 88 | 95.06% | 87.50% | 0.9112 |
| Background | 60 | 88.24% | 100.00% | 0.9375 |

Here class accuracy is the fraction of images with that true class classified correctly. The per-class CSV also includes one-vs-rest accuracy. The most frequent directed banknote confusions were ₹20 → ₹10 (9), ₹10 → ₹50 (7), ₹100 → ₹50 (7), and ₹2000 → ₹50 (5). ₹50 absorbed 25 wrong predictions, while ₹20 received none and missed 21 of 69 true examples.

[Raw counts](confusion_counts.csv) · [Normalized percentages](confusion_row_percent.csv) · [Per-class metrics](per_class.csv) · [Machine-readable summary](summary.json)

## Confidence and exploratory rejection

Mean top-1 confidence was 92.29% for correct predictions and 73.97% for errors. Median confidence was 99.30% and 76.42%, respectively. Ten equal-width top-1 confidence bins yielded an expected calibration error of **5.49 percentage points**. The 0.90–1.00 bin contained 373 images with 98.56% average confidence and 94.91% accuracy. These are descriptive validation estimates. Bin counts and the limited negative set matter when interpreting the diagram.

![Confidence distributions, reliability diagram, and accuracy versus coverage](confidence_calibration.png)

| Minimum confidence | Accepted accuracy | Coverage | Rejection | Incorrect accepted | Background false acceptance |
|---|---:|---:|---:|---:|---:|
| 0.50 | 87.70% | 95.88% | 4.12% | 63 | 0/60 |
| 0.60 | 88.59% | 91.95% | 8.05% | 56 | 0/60 |
| 0.70 | 90.11% | 85.21% | 14.79% | 45 | 0/60 |
| 0.80 | 92.84% | 78.46% | 21.54% | 30 | 0/60 |
| 0.85 | 94.04% | 75.47% | 24.53% | 24 | 0/60 |
| 0.90 | 94.91% | 69.85% | 30.15% | 19 | 0/60 |
| 0.95 | 96.42% | 62.73% | 37.27% | 12 | 0/60 |

Acceptance means maximum softmax confidence meets the threshold, including accepted background predictions. Background false acceptance means predicting a denomination on a true background and accepting it, divided by all 60 true backgrounds. At 0.95, four of the 12 accepted errors were confirmed annotation mismatches. Eight accepted predictions still disagreed with their labels after accounting for those four confirmed cases. The sweep does not select a deployment threshold. [Threshold data](thresholds.csv) · [Calibration bins](calibration.csv)

## Image review

Reviewed all 74 error thumbnails as seen by the model, and checked full-resolution source detail for suspected label mismatches. IDs below map to the local prediction CSV. Visible conditions can co-occur and are descriptive observations. There was no matched clean version or controlled perturbation for any reviewed image.

| Factor | Verified observation | Open hypothesis |
|---|---|---|
| Labels | V008 is labeled ₹10 but contains ₹200 faces. V029 is labeled ₹10 but clearly shows ₹50. V176 and V183 are labeled ₹20 but clearly show ₹200. The model predicts the visible value in all four. | The error-only review cannot estimate label noise across correctly classified images or the training set. |
| Lighting | The darkest validation quarter by model-input luminance contained 38/134 errors (28.4%), compared with 36/400 (9.0%) elsewhere. Median luminance was 74.7 for errors versus 116.3 for correct predictions. V188 and V189 show dim, low-contrast notes on a patterned surface. | Dim lighting may contribute, but note series, clutter and capture-group membership are confounded with luminance. |
| Blur | V351, V378 and V400 show visibly blurred notes. The lowest quarter by Laplacian variance contained 22/134 errors (16.4%) versus 52/400 (13.0%) elsewhere. This proxy measures edges in the resized frame and can respond to clutter. | Blur may be important for specific captures. The aggregate proxy gives weaker evidence than the lighting analysis. |
| Orientation and note sides | Rotated or sideways notes occur in errors, including V095 and V257. Errors include identifiable fronts and backs, such as V074 (old ₹100 front) and V095 (old ₹100 reverse), both predicted ₹50. Complete note-orientation and side annotations are unavailable. | The ±9° training rotation may underrepresent sideways notes. Whole-image portrait ratio cannot measure note rotation or establish side performance. |
| Partial notes and clutter | V496 is a cropped ₹100 detail predicted as ₹2000. V319 shows a hand occluding a folded note. V189 shows a small note on floral fabric and was rejected as background. | The model may rely on surrounding texture or global color when denomination marks are small. |
| Watermarks and composition | V109 shows multiple notes and a stock-image footer. V097 shows a reverse-side note framed inside a video screenshot with a watermark. V497 is an annotated ₹20 graphic predicted as ₹50. | The classifier may learn publisher or image-composition cues. None of these cases isolates the effect of the watermark. |
| Similar notes and preprocessing | Older note designs were present among ₹100 → ₹50 and ₹10 → ₹50 errors. The input grids show that aspect fitting retains the full frame, but small notes and wide source graphics can occupy little of the 224 × 224 input. V189 illustrates this. | Note crops or more pixels on the denomination could help. A controlled comparison is needed to determine whether full-frame resizing, note design, or background dominates. |

V158 contains several partly occluded notes. Their denomination could not be confirmed from the review, so it remains an unresolved case. The four confirmed label mismatches are observations for follow-up. The baseline labels and metrics remain as evaluated.

## Distribution and training behavior

- **Concentrated errors.** One prepared group accounted for 21 of 74 errors (21 errors in 34 images, eight ₹10 and 13 ₹20), with repeated patterned-fabric scenes among the misses. One ₹2000 group contained 88 images and 11 errors. This concentration limits how much the image count alone says about generalization.
- **Frame distribution shift.** Portrait frames were 121/280 in ₹500 training versus 70/70 in validation, and 79/290 in ₹2000 training versus 83/88 in validation. ₹20 was 212/322 portrait in training versus 18/69 in validation. Within validation ₹20, there were 20 errors among 51 nonportrait frames and one among 18 portrait frames. These are frame-level statistics and may reflect group or scene differences. ₹500 retained high recall despite its frame shift.
- **Overfitting.** During the frozen-head stage, training loss fell from 0.2861 at epoch 4 to 0.2473 at epoch 5 while validation loss rose from 0.7674 to 1.0369. Fine-tuning improved validation F1 from the head-stage best of 0.7647 to 0.8579 at epoch 8. From epochs 8 to 11, training loss continued falling (0.1448 to 0.0640) while validation loss rose (0.5424 to 0.6501). Epoch 13 achieved the best F1 (0.8626). The 12.61-point best-epoch accuracy gap compares augmented online training metrics with deterministic validation metrics.
- **Scheduling and stopping.** Fine-tuning started at head/features learning rates 0.0003/0.0001. The scheduler halved both for epoch 12 and again for epoch 17. The epoch-13 improvement followed the first reduction. Five later epochs failed to improve macro F1, so stopping at epoch 18 followed the configured rule.
- **Frozen layers and batch normalization.** The classifier trained with all feature blocks in evaluation mode during stage 1. In stage 2, blocks 0–7 remained frozen and kept their running statistics fixed. Blocks 8 onward trained with active batch normalization. The checkpoint ran in evaluation mode for validation. There is no ablation isolating the effect of updating late-block normalization statistics from changing late-block weights.
- **Regularization, augmentation and class balance.** The baseline used AdamW weight decay, MobileNet classifier dropout, and moderate training-only geometry, color, and blur augmentation. Their causal effect was not measured. Training counts range from 223 (₹200) to 323 (₹10), but ₹200 recall was 91.67% and ₹20 recall was 69.57% with 322 training rows. This points to auditing label quality and group diversity before changing class weights.

## Prioritized optimization plan

1. **Audit labels and coverage first.** Track the four verified mismatches and inspect related training groups, especially ₹10/₹20, ₹50/₹100, and backgrounds. Add note side, series, clipping, scene, and device annotations where visible. Apply corrections through a reviewable manifest revision and retain the original baseline metrics.
2. **Test note framing and capture diversity.** Compare the current aspect-fit input with a conservative note crop that retains borders and numerals. Build controlled validation slices for dim, cluttered, rotated, folded, front, and reverse images, and add independently collected hard negatives before relying on background rejection. Preserve group separation.
3. **Run controlled training ablations next.** Compare stronger camera-matched augmentation, late-layer batch-normalization freezing, and a shorter or more regularized fine-tuning schedule, changing one major factor at a time. Measure macro F1, ₹20 recall, ₹50 precision, group-level errors, and the fraction of high-confidence wrong denominations.
4. **Calibrate after model and label changes.** Fit calibration on data reserved for that purpose. Compare selective accuracy and coverage on independent examples before selecting an operating point. Keep the reserved test split for final evaluation.
