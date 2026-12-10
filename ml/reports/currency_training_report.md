# Indian currency classifier training

## Architecture and data

The training pipeline uses torchvision MobileNetV3-Small with the official `IMAGENET1K_V1` checkpoint. It replaces the final linear layer with eight outputs, in this order: `10`, `20`, `50`, `100`, `200`, `500`, `2000`, `background`. The pipeline verifies the official weight file against the SHA-256 prefix in its release filename. [Torchvision model reference](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html)

Images are read from the existing 2,328-row training and 534-row validation manifests, one batch at a time. The loader corrects EXIF orientation, converts to RGB and fits each image onto a 224 × 224 canvas with ImageNet-mean padding to retain the frame. The normalization matches the pretrained model. Only training applies ±9° rotation, scaling from 0.88 to 1.03, occasional mild perspective and blur, and small brightness and contrast changes. Validation uses deterministic preprocessing. The 485-image test split is reserved for Phase 3.3.6.

## Hyperparameters

| Setting | Value |
|---|---|
| Optimizer and loss | AdamW with weight decay `1e-4` and cross-entropy |
| Batch size and data loader workers | 32 and 2 |
| Seed and epoch cap | 42 and 30 |
| Stage 1 | 5 epochs with features and their batch-normalization statistics frozen, classifier learning rate `1e-3` |
| Stage 2 | Starts from the best stage 1 checkpoint. Trains feature blocks 8 onward at `1e-4` and the classifier at `3e-4`. |
| Scheduling | ReduceLROnPlateau per stage, factor 0.5, patience 2, floor `1e-6` |
| Early stopping | Stop fine-tuning after five consecutive epochs without improving the best validation macro F1 |
| Checkpoint selection | Highest validation macro F1 across both stages |

The head starts at a higher rate because its output layer is new. Fine-tuning uses a smaller rate on pretrained feature blocks to limit changes to existing representations. Each complete epoch saves a recovery checkpoint with the optimizer, scheduler, history and best model. Recovery resumes at the next epoch. Seeds and manifest hashes are recorded, while MPS does not guarantee bitwise repeatability.

## Measured results

The two-stage MPS smoke run completed in 59.4 seconds of training time and verified checkpoint recovery between stages. The full run used Apple MPS for all 18 epochs and stopped after five epochs without a validation macro F1 improvement. The recorded full training time was 921.7 seconds (15 minutes 22 seconds), excluding the smoke run. The peak sampled MPS driver allocation was 1,093.6 MiB, and sampled free disk space stayed above 21 GiB. Batch size remained 32.

The best checkpoint was epoch 13. Training metrics were measured on augmented batches during the epoch.

| Split | Loss | Accuracy | Macro F1 |
|---|---:|---:|---:|
| Training | 0.0465 | 98.75% | 0.9880 |
| Validation | 0.5857 | 86.14% | 0.8626 |

The model has 1,526,056 parameters. The best checkpoint occupies 6,232,269 bytes (5.94 MiB) and loaded on CPU for a synthetic forward pass that returned eight finite logits. The backend regression suite passed all 70 tests.

[Learning curves](currency_training/learning_curves.png) · [Epoch metrics](currency_training/metrics.json) · [Run configuration](currency_training/config.json) · [Class mapping](currency_training/class_to_index.json)

## Reproduction and recovery

From the repository root with the prepared dataset and existing virtual environment:

```sh
mkdir -p ml/models
curl -fL https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth \
  -o ml/models/mobilenet_v3_small-047dcff4.pth
.venv/bin/python ml/scripts/train_currency.py --smoke
.venv/bin/python ml/scripts/train_currency.py
.venv/bin/python ml/scripts/train_currency.py --resume
```

The smoke run uses separate weights and three batches per split per stage. Full training prefers MPS and uses CPU when the MPS probe fails. Set `--device cpu` to select CPU explicitly. Resume requires the same training configuration and manifest hashes. The best checkpoint is `ml/models/currency_mobilenetv3_small.pth` and the recovery checkpoint is `ml/models/currency_training_last.pth`. Both are Git-ignored.

## Limitations

Validation metrics describe this internal holdout and were used for checkpoint selection. At the best epoch, training accuracy exceeded validation accuracy by 12.61 percentage points. Duplicate and probable burst grouping reduce measured leakage, but the dataset lacks verified physical-note and collection-session identities. Front/reverse balance, real camera performance, unfamiliar backgrounds, worn notes, skew, glare and image quality still need evaluation. The classifier has eight fixed classes, including background. Generalization and rejection behavior require the separate Phase 3.3.6 evaluation.
