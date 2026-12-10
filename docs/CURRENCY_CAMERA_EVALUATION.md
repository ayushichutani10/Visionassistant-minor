# Independent currency camera evaluation

Collect new camera photos under `ml/datasets/currency_camera/`. Copy `docs/currency_camera_metadata_template.csv` into that directory as `metadata.csv`. Images, filled metadata, and local results under the directory are Git-ignored. Use JPEG, PNG, or WebP with the API's existing size and upload limits.

Use different physical notes and capture sessions from training or internal validation. Record the true denomination by inspecting the original note before capture, without looking at model predictions. Keep session and note IDs anonymous. Avoid faces, identifying documents, and location metadata. Group every repeated shot of a physical note or camera burst by its identifiers when planning a future calibration or evaluation partition. Keep uncertain or multi-note scenes out of the eight-class scores and record them separately for qualitative review.

| Column | Meaning |
| --- | --- |
| `path` | Image path relative to the external dataset directory |
| `label` | One of `10,20,50,100,200,500,2000,background` |
| `session_id` | Anonymous capture-session identifier |
| `note_id` | Anonymous physical-note identifier, blank for background |
| `side` | `front`, `back`, or `na` |
| `lighting` | A consistent label such as `daylight`, `indoor`, `dim`, or `glare` |
| `orientation` | A consistent label such as `upright`, `sideways`, or `upside_down` |
| `clutter` | A consistent label such as `plain` or `cluttered` |

Capture both sides, older and newer series where available, and several physical notes and sessions per denomination. Include dim light, glare, worn and partly occluded notes, sideways captures, and hard negatives such as receipts, foreign notes, and patterned surfaces. Add challenging negatives from the same camera sessions as the positives. Keep calibration captures separate from the final assessment.

From the repository root:

```sh
.venv/bin/python ml/scripts/evaluate_currency_camera.py --synthetic
.venv/bin/python ml/scripts/evaluate_currency_camera.py \
  --metadata ml/datasets/currency_camera/metadata.csv \
  --output ml/datasets/currency_camera/comparison.json
```

The synthetic command generates a geometric fixture in memory and checks forward passes for both checkpoints. It has no accuracy interpretation. The camera command checks labels and session IDs, rejects exact duplicate bytes, and evaluates both models on the same images with API preprocessing and rejection logic. For each model it reports raw top-1 accuracy and per-class counts, coverage, accepted accuracy, background false accepts, and banknote rejections. The comparison threshold defaults to 0.90 and is uncalibrated. The current repository contains no independent camera results.
