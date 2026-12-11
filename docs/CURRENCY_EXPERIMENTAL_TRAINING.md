# Phase A2.1 · Currency review and CPU smoke training

## What was verified

The current classifier has eight outputs ordered `10, 20, 50, 100, 200, 500, 2000, background`. The normal trainer and backend share EXIF-aware RGB decoding, aspect-fit to 224 pixels, centered ImageNet-mean padding and ImageNet normalization. The trainer adds affine, perspective, brightness/contrast and small blur transforms only for training. Its frozen stage updates the classifier head with AdamW and cross-entropy. The normal trainer still requires a separate validation manifest, including for its pre-existing `--smoke` option. [Training readiness](CURRENCY_TRAINING_READINESS.md) · [Model plan](CURRENCY_MODEL_PLAN.md)

The application still defaults to disabled. The existing service checks low confidence, a top-two margin, and the background class. Unknown or out-of-distribution images can still receive high softmax scores. Keep currency disabled until independent testing and explicit integration approval. For uncertain input, ask the user to show a single note flat in even light or try the other side. The classifier does not verify authenticity.

## Review the 1,664 remaining images

From the relocated repository root:

```sh
.venv/bin/python -m ml.tools.currency_review
```

Open `http://127.0.0.1:8765`. Keep one server instance running per review workspace. The local app reads the A1.4 ledger and earlier audit evidence, validates image paths against the raw root, and serves thumbnails and full-size previews through indexed routes. It listens only on loopback and rejects other Host headers and cross-origin browser requests. It has no external services.

The queue starts with ₹20, ₹200, ₹500 and ₹2000. Filter by expected denomination and review status. Use the paged contact sheet, larger preview and zoom to inspect folds, blur and visible denomination. All actions are explicit.

| Keys | Action |
| --- | --- |
| ← / → | Previous / next image in the filtered queue |
| A / R / U | Accept / reject / uncertain denomination |
| M / O / B | Multiple notes / heavy occlusion / blurry |
| I / D | Incorrect label / possible duplicate |
| Z | Undo the last decision |
| + / − / 0 | Zoom in / zoom out / fit |

Enter opaque physical-note and session IDs only when there is evidence. Source-verified IDs are locked. Use Incorrect label to flag a possible correction. It does not change the original label. Accept rechecks the reviewed image's SHA-256. The saved position, decisions and single-step undo are in ignored `ml/datasets/indian_currency_a1/a21-review/decisions.json`. Restarting resumes that state. The file records a queue fingerprint so changes to the source ledger cannot silently reassign a saved decision to another image. The raw files, annotations and A1.4 manifests stay as they were. Exporting reconciled decisions into a new training ledger is an A2.2 task.

## Isolated smoke run

```sh
.venv/bin/python -m ml.scripts.smoke_currency_training_only \
  --experimental-training-only --run-name a21-cpu-repeat --steps 4 --batch-size 8
```

Choose a new run name each time. The command requires the existing official `ml/models/mobilenet_v3_small-047dcff4.pth` ImageNet weights. It does not download or silently replace them. It reuses the normal model factory, input dataset, head optimizer, batch loop and atomic serialization. It requires the training-only flag, permits at most eight batches of eight, and never reads validation or test data.

| Measured on the local CPU run | Result |
| --- | ---: |
| Training manifest | 165 rows, all eight classes |
| Work executed | 4 steps × 8 images, 2 CPU threads, 0 workers |
| Batch cross-entropy in execution order | 2.1275, 1.7714, 2.1167, 1.6430 |
| Largest absolute output-head weight update | 0.004011 |
| Experiment elapsed, including model construction, steps, checkpoint write/reload and probability check | 1.123 s |
| First single-sample forward after reload, tensor already prepared | 34.689 ms |
| Experimental checkpoint | 6,229,507 bytes (5.94 MiB) |
| Process peak RSS | 408.6 MiB |

No memory exhaustion occurred in this short run. Peak RSS covers the process, not just training tensors. The first and last losses are from different augmented batches and give no accuracy or generalization estimate. Timing is a single local measurement, not a latency distribution.

The experimental checkpoint round-tripped through a strict MobileNetV3-Small state-dict load, preserved the class mapping, and reproduced the same finite eight-element probability vector (in range and summing to one). The normal backend loader rejected the real smoke artifact. Its experimental wrapper deliberately omits the production checkpoint schema. Artifacts are under ignored `ml/datasets/indian_currency_a1/experimental-smoke/a21-cpu/`, outside the normal checkpoint location. No backend setting or API response changed.

## Proposed full training configuration

1. Freeze the reviewed training ledger and hash its manifest. Provide separate, sufficiently supported, identity- and session-checked development validation. Keep the independent holdout outside the trainer. Resolve the newer ₹20 gap and include representative negative examples.
2. Use CPU, zero workers, batch size 8 and seed 42 initially. Start with the existing five head epochs at AdamW learning rate `1e-3` and weight decay `1e-4`. If validation justifies it, unfreeze the existing feature tail from block 8 with head and feature rates `3e-4` and `1e-4`, and keep feature batch-normalization statistics frozen using `--freeze-bn`. Keep the same inference transform for validation and holdout. Train-only light, perspective and blur augmentations should preserve denominations and text.
3. Compare the uniform sampler against opt-in `--balance-classes` on the same validation groups. The option draws as many training examples as the manifest has rows per epoch, with replacement and weights proportional to inverse square root of class frequency. It is seeded each epoch and does not resample validation. Review minority-note diversity before relying on repeated sampling.
4. Use the normal validation macro-F1 scheduler and best checkpoint rule, early stopping patience 5 in fine-tuning, and a unique run name with an ignored report directory. Resume only when the saved configuration and manifest hashes still match. Calibrate confidence and the top-two margin on separate calibration data. Report wrong denominations among accepted predictions, rejection and coverage, and evaluate once on the frozen independent holdout.

## Ayushi's 99-photo priority pilot

| Capture | Photos |
| --- | ---: |
| Newer ₹20 | 16 |
| ₹200 | 16 |
| ₹500 | 16 |
| ₹2,000 | 16 |
| Independently captured negative scenes | 35 |

For each denomination, use **two distinct development-validation notes and two different holdout notes**. Take four shots per note. Capture front and back in even light, then front and back under dim light or at an oblique angle. Across the set vary backgrounds, camera angle, and mild occlusion without making a positive label unreadable. Collect five negative scenes each for blank surfaces, fictional receipts, plain printed pages, dummy cards, household objects, foreign notes and unusably blurred/occluded captures. Use different capture sessions in each partition. Do not use the same physical note or scene in both.

Save development-validation photos under `ml/datasets/indian_currency_a1/development-camera/images/` and holdout photos under `ml/datasets/currency_camera/images/`. Put a separate `metadata.csv` at each collection root. Use names such as `dv03_n014_front_dim_01.jpg` or `h02_n022_back_even_01.jpg`. Give each physical note a stable opaque ID across views, and record the real capture-session grouping with distinct opaque IDs across partitions. Use the existing template for label, side, lighting, orientation and clutter. Avoid personal documents, locations and photos of people. Do not copy training examples into either set. The 35 new negatives here are reserved for independent holdout. Collect separate development negatives for model selection or calibration. [Metadata template](currency_camera_metadata_template.csv) · [Camera evaluation guide](CURRENCY_CAMERA_EVALUATION.md)

**A2.2 entry criteria.** The local tooling and bounded training mechanics are verified. Next, review queue decisions, export a versioned ledger, audit labels and overlaps, add newer ₹20 and diverse negatives, and build reviewed development-validation and calibration sets. The 99-photo pilot covers four priority denominations. Broader evaluation requires ₹10, ₹50 and ₹100, sufficient design coverage, and more independent notes and sessions. Full model training, independent reliability evaluation and deployment remain pending.
