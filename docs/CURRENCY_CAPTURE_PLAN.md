# Currency dataset readiness and camera capture plan

Snapshot verified on 13 December 2026. Phase A2.3 remains blocked. The current training-only manifest has 165 rows (114 banknote photos and 51 backgrounds). These rows are eligible under the existing export, whose provenance and design evidence varies by source. No assisted decision or Roboflow photo added a training row. No captured images or metadata were present at the four camera collection destinations when checked.

## Training coverage and capture targets

The design column shows **source hints** in the exported manifest. The reviewed series field is unknown for all 114 banknote rows. The distinct-note column counts only verified group IDs on manifest rows, corroborated by the existing note-link audit. A zero there means the identities are unresolved. No manifest row has a known capture session.

The minimum column is an actionable collection floor for **new photos**, since A2.3 has no approved denomination-wise numeric quota. For the verified modern ₹20 gap, capture at least two distinct modern notes, front and reverse once per note. For other denominations, the existing training export already contains that class. Start with review of the carried-forward photos and collect the conditional floor when it cannot substantiate usable modern coverage. These starter counts do not establish model reliability or authorize training.

| Denomination | Current training images | Verified distinct training notes | Export hints modern / legacy / unknown | Main training deficiency | Minimum additional rights-cleared photos | Recommended new photos |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| ₹10 | 21 | 0 | 11 / 10 / 0 | No verified modern note IDs or sessions | 0 if verified from existing rows, otherwise 4 | 16 from 4 modern notes |
| ₹20 | 9 | 0 | 0 / 0 / 9 | No confirmed modern training example | 4 from 2 modern notes | 16 from 4 modern notes |
| ₹50 | 26 | 1 | 11 / 15 / 0 | One known group across 3 frames, modern diversity unresolved | 0 if verified from existing rows, otherwise 4 | 12 from 3 modern notes |
| ₹100 | 27 | 1 | 16 / 11 / 0 | One known group across 2 frames, modern diversity unresolved | 0 if verified from existing rows, otherwise 4 | 16 from 4 modern notes |
| ₹200 | 9 | 0 | 9 / 0 / 0 | Small training set with note and session identities unresolved | 0 if verified from existing rows, otherwise 4 | 12 from 3 modern notes |
| ₹500 | 12 | 1 | 12 / 0 / 0 | One known group across 2 frames, modern diversity unresolved | 0 if verified from existing rows, otherwise 4 | 16 from 4 modern notes |
| ₹2,000 | 10 | 0 | 10 / 0 / 0 | Small training set with note and session identities unresolved | 0 if verified from existing rows, otherwise 4 | 12 from 3 modern notes |
| Background | 51 | — | — | 29 foreign-currency images and few ordinary real camera scenes | Fill missing scene types, starting with 1 independent usable scene per missing type | 21 real scenes, 3 per category |

The recommended training collection is **100 positive photos from 25 physical notes**, plus 21 negative scenes. Capture four views per positive note across the recommended plan. Prioritize ₹20, ₹10, ₹100 and ₹500. Preserve useful legitimate legacy coverage for ₹10, ₹20, ₹50 and ₹100 once series, provenance and grouping are reviewed. Keep legacy coverage separate in the audit rather than treating publisher hints as verified labels. The fixed camera evaluation counts below apply even if additional archive training candidates are cleared.

## Keep the four camera partitions separate

| Partition and suggested owner | Camera positives per denomination | Camera negatives | Purpose |
| --- | --- | --- | --- |
| Training · Ayushi | Use the minimum and recommended counts above | Recommended 3 scenes per category | Fit the model after readiness gates pass |
| Development validation · Vedant | 2 distinct notes × 4 views = 8 photos | Plan 5 separate scenes per category | Model and preprocessing selection |
| Calibration · Ayushi | Starter target of 2 other distinct notes × 4 views = 8 photos | Plan 5 separate scenes per category | Estimate confidence and ambiguity thresholds after model selection |
| Independent holdout · Vedant | 2 other distinct notes × 4 views = 8 photos | 5 separate scenes per category | Evaluate once with the model, preprocessing and thresholds frozen |

Each development, calibration and holdout collection covers ₹10, ₹20, ₹50, ₹100, ₹200, ₹500 and ₹2,000 at the all-class starter level (14 notes and 56 positives per partition). The existing 99-photo pilot covers ₹20, ₹200, ₹500 and ₹2,000 with 32 positives per development and holdout partition plus 35 holdout negatives. Keep the planned separate development and calibration negatives. Calibration counts are a collection target. Adequacy depends on coverage and the precision of error estimates, especially for false accepts. Add separately assigned notes for legacy or other condition slices before claiming performance for them.

1. Before shooting, assign each physical note to exactly one partition in a shared, ignored allocation ledger. Give it a globally unique opaque ID such as `n014`. Check physical notes side by side where possible before assigning IDs. If a note changes hands, keep its ID and partition. Keep raw serials and personal details out of filenames and metadata.
2. Schedule separate capture sessions for each partition. Assign opaque session IDs such as `tr-a01`, `dv-v01`, `cal-a01` and `ho-v01`, with each ID representing one actual batch of captures. Record a new session for a genuinely separate collection. Switch device, setting or operator where practical for holdout. Check shared notes, objects, scenes and sessions before freezing partitions.
3. Photograph each note front and reverse in even light, then front and reverse in dim light or at a mild oblique angle. Use both plain and cluttered backgrounds across notes. Keep denomination and design features visible. Reserve severely blurred or occluded frames for separately labelled unusable examples.
4. Collect seven negative categories in each partition where needed: blank backgrounds, fictional receipts, plain printed documents, dummy cards, household objects, foreign notes and unusably blurred or occluded captures. Use independently acquired scenes and physical objects for each partition. Keep personal documents, faces, identifiers and location details out of the frames.
5. Review lighting, readability, design, correct denomination, single-note visibility and rights. Record capture by Ayushi or Vedant and their explicit permission for project use. Keep uncertain images out of manifests. Check SHA-256 and perceptual matches across all four partitions and against candidate training files, then resolve note and session overlaps. Quarantine unresolved matches and keep the holdout inaccessible to model selection and calibration.

### Folders and records

| Partition | Images directory |
| --- | --- |
| Training | `ml/datasets/indian_currency_a1/training-camera/images/` |
| Development validation | `ml/datasets/indian_currency_a1/development-camera/images/` |
| Calibration | `ml/datasets/indian_currency_a1/calibration-camera/images/` |
| Holdout | `ml/datasets/currency_camera/images/` |

Keep a `metadata.csv` and a separate local `provenance.csv` at each collection root. Use `tr-a01_n014_front_even_01.jpg` for positives and `ho-v01_neg008_dummy-card_01.jpg` for negatives. In the metadata template, record the relative path, denomination or `background`, session ID, note ID when applicable, side, lighting, orientation and clutter. For rejected or unclear conditions, record the actual observation. In the local provenance file, record relative path, design series or negative category, photographer alias, permission record, quality disposition and SHA-256. Keep an allocation ledger with note ID, denomination, series and assigned partition. Store all of these under ignored dataset folders. Freeze approved manifests with hashes. [Camera metadata template](currency_camera_metadata_template.csv)

## Academic report record

- Roboflow v1 contains 2,163 images and all were visually screened in three passes. The 69-candidate follow-up confirmed the modern design and expected denomination of all 69. No legacy, ambiguous-denomination or mislabeled examples were identified in this subset. The broader 97 pending Roboflow views include 69 modern and 28 legacy candidates.
- Within the 69 reviewed modern images, verified minimum physical-note counts were ₹10/20/50/100/200/500/2,000 = 4/4/6/3/5/3/4. These are audit counts and contribute zero to the verified training-note column. The audit found no exact matches and recorded 49 perceptual leads for 34 candidates outside the subset. Matching serials also linked repeated views that hashing missed. The priority shortlist contains 17 cases.
- The Roboflow export lists CC BY 4.0 and credits yagniks Workspace. The source listing was inaccessible during the prior verification, individual rights remain unresolved, and no Roboflow photo entered the manifest. [Source listing](https://universe.roboflow.com/yagniks-workspace/indian-currency-notes-q41gc)
- The original 215 decisions were all accepts (71 legacy ₹20 and 144 modern ₹200 based on visual audit), with no additions to the training manifest. The nine separately saved assisted decisions were five confirmations, two possible duplicates, one uncertain and one rejection. Neither decision file nor the 165-row training manifest changed. The manifest matched its recorded SHA-256 `d12c166722e765dcf8bdbf304e72f2b77345f2818b0e3af034219dcdf9da3435`.
- The ML and backend suite passed all 244 tests. The readiness snapshot does not measure model accuracy or field reliability. Currency recognition remains disabled and Phase A2.3 training has not started.

### Assisted-ledger integrity baseline

The verification on 13 December 2026 established SHA-256 `110b3127d74d83ca5bd765703b794a0d686eb61b218896c12a0e2102f59b39d8` for the ignored `assisted-review-local/visual-decisions.json`. All nine saved outcomes were independently verified, comprising five confirmations, two possible duplicates, one uncertain decision and one rejection. All nine associated image hashes matched. The ledger remained unchanged during the audit, and its hash was recalculated before the implementation commit. This hash is the baseline for future checks.

No historical hash baseline or backup was available for this assisted ledger, so historical byte-for-byte preservation could not be verified. The earlier preservation statement records stability during the audit. The original review ledger and training manifest were separately verified against their saved copies. The historical assisted-ledger evidence limitation was acknowledged and approved for the source-code commit.

The preceding documentation commit is `b0c9f1802ad5cc8cd29d943d4a6fb03fd05bb81d`. The previously reported `3fd05bb81d` is its suffix. Git history requires no correction.

[Roboflow audit and review handover](CURRENCY_MODERN_DATASET_EXPANSION.md#modern-training-priority-shortlist)
