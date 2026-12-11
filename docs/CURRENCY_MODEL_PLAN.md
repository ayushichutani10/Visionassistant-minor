# Phase A1 · CPU currency model plan

## Model choice

Use **MobileNetV3-Small** with the existing eight-output checkpoint format and compatible aspect-preserving 224-pixel preprocessing. It has the smallest upstream compute estimate among the three convolutional candidates, works with the existing local PyTorch/torchvision dependencies, and avoids changing the disabled FastAPI adapter. Prefer **MobileNetV2** as the fallback model in offline comparisons if the primary loses on important validation slices. Keep a classical baseline as a diagnostic.

| Approach | Upstream ImageNet model reference | CPU and deployment trade-off |
| --- | --- | --- |
| MobileNetV3-Small | 2.54M parameters, 0.06 GFLOPS, 9.8 MB weights | Lowest listed compute and best fit for a frozen-backbone first experiment. Less capacity for difficult partial views. Compatible with the current adapter if the checkpoint and transforms match. [Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) |
| MobileNetV2 | 3.50M parameters, 0.30 GFLOPS, 13.6 MB weights | Straightforward transfer learning with the same dependencies. More nominal compute and a larger checkpoint. A useful offline fallback candidate, with adapter support required before serving. [Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v2.html) |
| EfficientNet-B0 | 5.29M parameters, 0.39 GFLOPS, 20.5 MB weights | Largest reference here. Additional capacity may help fine detail but CPU and memory costs make it a lower priority. Uses the same dependencies and would require an adapter change. [Torchvision](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html) |
| Classical OpenCV baseline | No fixed size or FLOP count | HSV histograms plus HOG and OpenCV's linear SVM can train and infer without PyTorch. Size and time depend on descriptor and classifier dimensions. Likely sensitive to clutter, color shifts, viewpoint and folds. Useful for detecting shortcuts. |

These are published architecture specifications and design hypotheses. They do not measure currency accuracy, inference speed, or fine-tuned checkpoint size on the M4. Use the [Phase 3.7 report](BACKEND_INTEGRATION_REPORT.md) for previously measured provisional API timings and their fixture limitations. A1 performed no model training or latency benchmarks.

## A2 experiment and evaluation

1. Freeze reviewed manifest versions with hashes. Report unique physical groups, side/design counts, negative types and sources. Keep an independent camera holdout separately, including people/devices/sessions not used in training, and leave the project’s existing test split untouched.
2. Explicitly use CPU for training and inference. Run a small frozen-backbone smoke experiment first with a batch of 8–16, zero loader workers and capped CPU threads. Log memory, wall time and validation metrics. Increase batch size only if measured headroom allows it. Fine-tune the final block only if validation evidence justifies it. Avoid copies of augmented data and stay offline after approved local initialization weights are available.
3. Apply rotation (start around ±12°), moderate brightness/contrast, mild perspective, occasional slight blur, limited occlusion and controlled background variation **during training only**. Preserve the note's text, denomination markers and proportions. Use real varied backgrounds first. Synthetic compositing needs trustworthy note masks and should avoid class-correlated backgrounds. Skip transformations that hide the denomination cues. Validation and test use deterministic matching inference preprocessing.
4. Compare candidates on the same validation groups. Report macro F1, class precision and recall, confusion counts, and errors by note series, side, lighting, occlusion and camera. Report accepted coverage, false denomination rate among accepted results, unknown/non-currency false accepts and known-note rejection. Report uncertainty and counts by independent group. Calibrate a score-and-margin rule on validation only, choose acceptance criteria before opening the independent test, and use that test once for the selected model. Insufficient slice support or unreliable rejection blocks rollout.
5. Benchmark on the M4 with a pinned CPU/thread configuration. Record cold model-load time, warm CPU median and p95, end-to-end request time, peak process RSS and checkpoint bytes. Include camera examples and compare with the classical diagnostic. Preserve the baseline and record exact preprocessing and package versions.

## Accessibility and rejection

The background class includes reviewed non-currency and unsupported currency examples, but softmax confidence can still be high on unfamiliar images. Measure open-set false accepts and withhold values under low confidence, near ties or detected non-currency. Use retries such as “Place one note flat in even light, show the whole note, and try the other side.” For an unknown image, say the denomination could not be identified. Avoid suggesting a guessed amount. Report the likely denomination only when the score and margin meet the validated policy. The model cannot verify authenticity or determine whether a note is acceptable for a transaction.

Keep currency disabled while acquiring and auditing data, validating camera performance and agreeing on acceptance criteria. `CURRENCY_ENABLED=false` remains the normal configuration. See the [data acquisition workflow](CURRENCY_DATASET_RESEARCH.md).
