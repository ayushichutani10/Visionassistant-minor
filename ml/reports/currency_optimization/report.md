# Controlled currency model optimization

## Label audit and corrected reference

The review covered 64 wide-frame training images (eight per class) and 39 validation images (the 34-image high-error capture group and five other reviewed images). The wide-frame sample targeted likely scans and graphic layouts. The audit does not estimate dataset-wide label error prevalence.

Five corrections were based on legible printed denominations. The training image `10__283.jpg` visibly shows ₹50. The four validation corrections are ₹10 to ₹200, ₹10 to ₹50, and two ₹20 to ₹200. Each confirmed corrected image belonged to a singleton prepared group. The 34-image capture group contains repeated floral-background scenes, hand occlusion and weak lighting. No clear denomination mismatch was established there. One multi-note image remains uncertain and retains its existing label. [Versioned review records](label_review_v2.csv)

Both v2 manifests preserve the rows, file hashes, split membership and group IDs of v1. Only five labels changed, leaving 2,328 train and 534 validation rows. Running the original model against v2 raised measured accuracy from 86.14% to 86.89% and macro F1 from 0.8626 to 0.8708. This is an annotation effect. The model weights were identical. The reserved test split was outside the audit and experiments. [Baseline v2 evaluation](baseline_v2/summary.json)

## Crop investigation

The probe applies EXIF orientation, computes edges, and searches for a central convex four-corner contour with plausible banknote aspect ratio and area. It expands accepted rectangles by 7% per side, preserves their aspect ratio, and otherwise retains the entire frame. This rule uses no ground-truth boxes, extra packages or learned detector. The probe showed full-frame and cropped views side by side on five validation images per folder class (seed 42).

The crop triggered on only **5/35 note images** and **0/5 backgrounds**. On the same 40 frames, the unchanged baseline got 35 correct with full frames and 36 with crop-or-fallback, with one corrected prediction and none broken. This uses corrected labels and the existing full-frame checkpoint. It does not measure what a crop-trained model could learn. Cropping improved framing on some clean examples but fell back on dim, cluttered, curved, occluded or partial notes. The five negatives cannot establish safety. The probe preserves geometry and uses the same ImageNet normalization, but it cannot reliably increase visibility for difficult notes or resolve sideways orientation. **Experiment C was withheld.** [Crop counts](crop_probe.json)

## Controlled design

All screened models use the v2 manifests, seed 42, batch size 32, two workers and the same pretrained MobileNetV3-Small weights. Screening uses two head epochs and two fine-tuning epochs, with the same validation checkpoint rule for all three. Experiment A uses the original optimizer, augmentations, rates and regularization. Experiment B changes only the training input distribution by applying joint moderate gamma, brightness and contrast changes before padding with probability 0.35. Experiment D keeps feature batch-normalization running statistics frozen during fine-tuning. Its unfrozen affine parameters can still train. Learning rates, dropout and AdamW decay remain fixed in D so the statistics change can be isolated. The experiment does not establish the effects of changing those other parameters.

All evaluations use the full corrected validation set and unchanged deterministic aspect-fit preprocessing. The darkest cohort consists of the same 134 lowest-luminance inputs, ranked after reversing normalization and excluding padding. Online training accuracy includes augmented data. Confidence at 0.90 is a comparison point only.

## Screening results

| Candidate | Accuracy | Macro F1 | ₹20 recall | Darkest-quarter accuracy | Background false accepts | Banknotes rejected as background |
|---|---:|---:|---:|---:|---:|---:|
| A · original settings | 79.03% | 0.8021 | 67.16% | 55.22% | 1/60 | 2/474 |
| B · additional low-light augmentation | 79.40% | 0.8045 | 64.18% | 59.70% | 1/60 | 2/474 |
| D · frozen feature BN statistics | 81.65% | 0.8217 | 65.67% | 62.69% | 0/60 | 10/474 |

B improved by six correct predictions in the darkest quarter versus A, with two fewer correctly classified ₹20 images. D led screening on macro F1 and dark images, with a higher banknote rejection count. Full training was limited to D and the A control to check whether D's screening gains carried through the original training schedule. Each full run starts from the same ImageNet weights. B's results are limited to screening.

## Full-training results and selection

Both full runs used Apple MPS and stopped at epoch 13 under the original patience-five rule. Both selected epoch 8 by validation macro F1. The first five head epochs matched in all recorded train and validation metrics. D led early in fine-tuning, but A recovered the lead at epoch 8.

| Model | Accuracy | Macro F1 | Top-2 | ₹20 recall | Darkest-quarter accuracy | ECE | Train–validation gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original baseline on v2 | 86.89% | 0.8708 | 94.19% | 71.64% | 71.64% (96/134) | 4.74 pp | 11.86 pp |
| A · original settings on v2 | 86.89% | 0.8683 | 94.57% | 74.63% | 75.37% (101/134) | 2.21 pp | 8.17 pp |
| D · frozen running statistics on v2 | 85.58% | 0.8558 | 92.88% | 64.18% | 70.90% (95/134) | 4.71 pp | 12.19 pp |

| Model | Background false accepts | Banknote false rejections | Coverage at 0.90 | Accepted accuracy at 0.90 | Wrong accepted at 0.90 | Checkpoint | Training time |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original baseline on v2 | 0/60 (0.00%) | 8/474 (1.69%) | 69.85% | 95.98% | 15 | 5.94 MiB | 15m 22s |
| A · full | 1/60 (1.67%) | 6/474 (1.27%) | 65.17% | 96.55% | 12 | 5.95 MiB | 12m 58s |
| D · full | 0/60 (0.00%) | 8/474 (1.69%) | 70.97% | 96.57% | 13 | 5.95 MiB | 12m 59s |

**Select A for further validation. Keep the baseline as the reference.** A improved darkest-quartile accuracy by 3.73 percentage points, ₹20 recall by 2.99 points, and ECE by 2.53 points compared with the baseline on identical labels. Overall accuracy tied at 464/534 and macro F1 decreased by 0.0025. A corrected 15 baseline errors but introduced 15 of its own. The high-error group improved from 13/34 to 18/34 correct. A's one new background false acceptance had confidence below 0.90. With only 60 background samples, the comparison cannot establish real-camera background safety.

A's confidence trade-off depends on the comparison point. At 0.90 it accepted three fewer wrong predictions with 4.68 points less coverage. At 0.95 it accepted 10 wrong predictions at 56.37% coverage versus the baseline's eight at 62.73%. Lower ECE therefore does not guarantee fewer highly confident mistakes. No operating threshold was selected. D preserved zero observed background false accepts and improved ₹50 precision to 79.41%, but its weaker ₹20, darkest-frame and overall results led to withholding it from promotion.

Compare on independent camera captures with additional hard negatives and more distinct ₹20 notes, plus explicit collection-session and note-side labels. Keep the low-light treatment as a hypothesis for a matched full-run follow-up if that independent set confirms dark-image failures. The present results come from one seed and a validation set used for model selection. They do not establish an external generalization gain.

[Complete comparison](comparison.csv) · [A per-class metrics](a_full/evaluation/per_class.csv) · [D per-class metrics](d_full/evaluation/per_class.csv) · [A learning curves](a_full/training/learning_curves.png) · [D learning curves](d_full/training/learning_curves.png) · [A confusion matrix](a_full/evaluation/confusion_matrix.png) · [A reliability diagrams](a_full/evaluation/confidence_calibration.png)

## Reproduction

Run from the repository root with the existing virtual environment and ImageNet checkpoint. Use fresh run names when repeating training in a workspace with existing checkpoints.

```sh
python=.venv/bin/python
root=ml/reports/currency_optimization
data=ml/datasets/indian_currency/processed/v2
"$python" ml/scripts/correct_currency_manifests.py
"$python" ml/scripts/evaluate_currency.py --manifest "$data/validation.csv" \
  --training-config "$root/baseline_v2_config.json" --output "$root/baseline_v2"
"$python" ml/scripts/audit_currency_inputs.py --compare-predictions \
  "$root/baseline_v2/local/predictions.csv"

run_candidate() {
  name=$1
  shift
  "$python" ml/scripts/train_currency.py --manifests "$data" --run-name "v2_$name" \
    --reports "$root/$name/training" "$@" &&
  "$python" ml/scripts/evaluate_currency.py --manifest "$data/validation.csv" \
    --training-config "$root/$name/training/config.json" \
    --checkpoint "ml/models/currency_mobilenetv3_small_v2_$name.pth" \
    --output "$root/$name/evaluation"
}

run_candidate a_screen --epochs 4 --head-epochs 2
run_candidate b_screen --epochs 4 --head-epochs 2 --low-light
run_candidate d_screen --epochs 4 --head-epochs 2 --freeze-bn
run_candidate a_full
run_candidate d_full --freeze-bn
"$python" ml/scripts/compare_currency_runs.py baseline_v2 a_screen b_screen d_screen a_full d_full
```

The comparison CSV records checkpoint sizes, timing and scalar metrics. Evaluation folders contain per-class metrics, confusion matrices, reliability diagrams and accuracy/coverage sweeps. The training folders contain configurations and learning curves. Checkpoints and local image grids remain Git-ignored.
