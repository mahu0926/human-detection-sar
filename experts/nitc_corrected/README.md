# NITC person expert — corrected, scene-disjoint retraining

Retrains the NITC (urban) expert of the terrain-gated MoE on a split with **no shared scenes, video clips or near-duplicate frames between train, val and test**. The team's original NITC split was random over video frames; the leakage audit found ~50–86% of its test frames had a near-identical train frame, so the old 0.991 / 0.814 test mAP was not a generalization result. Everything except the split is unchanged from the first expert.

> **Status:** this folder is self-contained and **does not touch** `weights/nitc_expert_export/` (the old expert) or `config.yaml`. The MoE still uses the old expert until you opt in (see *Integrating into the MoE*).

## Results (held-out test scene, `weights/best.pt`)

| Split | Scene | Images | Boxes | Precision | Recall | mAP50 | mAP50:95 |
|---|---|---:|---:|---:|---:|---:|---:|
| Val (used for early stopping / checkpoint selection) | L3_covered_terrace | 220 | 1,992 | 0.838 | 0.687 | 0.794 | 0.388 |
| **Test (held out)** | L1_rooftop_hose | 370 | 3,206 | **0.854** | **0.756** | **0.830** | **0.487** |

Evaluated with YOLOv5 `val.py --task test --imgsz 640 --conf-thres 0.001 --iou-thres 0.6` (`scripts/evaluate.sh`). Raw numbers: `results/metrics.json`; logs: `results/logs/`; curves: `results/train/results.png`, `results/train/*_curve.png`, `results/eval/*` (test-set PR/F1 curves, confusion matrix, sample predictions).

**Do not compare these numbers with the old table row (0.992 / 0.814 on the 182-image shared NITC test set).** That test set is from the leaky split, and the new training scenes contain those frames, so the new expert must be evaluated only on the corrected test scene. The two numbers measure different things; the new one is the honest one.

Read with caution: the test set is a **single location** (high variance), the same campus/day/drone/volunteers appear in every scene (person-appearance leakage remains), and the scene IDs are reconstructed, not original (see below). For a more robust figure use the 5 leave-one-scene-out folds in `splits/nitc_loso_folds.csv` (not run here).

## The corrected split

Source of truth: `splits/nitc_scene_split.csv` (one row per image: `domain, image, label, split, scene_id, hash_cluster_id, scene_assignment, orig_split, n_boxes, width, height, sha256_image, sha256_label`).

| split | scene(s) | images | % | person boxes |
|---|---|---:|---:|---:|
| train | L2_maroon_building (634), L4_greyroof_rooftop (451), L5_blue_building (149) | 1,234 | 67.7 | 8,598 |
| val | L3_covered_terrace | 220 | 12.1 | 1,992 |
| test | L1_rooftop_hose | 370 | 20.3 | 3,206 |

- Whole scenes are assigned to one split. With only 5 scenes (634/451/370/220/149 images) this is the assignment closest to 70/15/15 (smallest squared deviation).
- The original video/sequence IDs could not be recovered (opaque hashed filenames, no metadata). Scenes were **reconstructed**: pHash-64/dHash-256 connected components, merged by physical location after visual inspection; 69 leftover frames (3.8%) were assigned by eye (`scene_assignment = manual`). If the dataset authors' IDs become available, re-derive the split and re-run the audit.
- `splits/{train,val,test}.txt` are image lists relative to `datasets/nitc_scene`. `docs/scene_locations_check.jpg` shows frames per scene.

### Leakage audit — PASS (`docs/split_audit.json`, `tools/audit_split.py`)

No exact duplicates (file/pixel/label SHA-256) across splits; no frame within dHash ≤ 30 or pHash ≤ 10 of another split (nearest-other-split pHash min 16–18 vs a random-pair 1st percentile of 10); no similarity-graph component spans splits at any tested threshold; no scene in more than one split. Old split for comparison: 49.5% of test frames had a train frame within dHash ≤ 10.

## Training procedure

| | |
|---|---|
| Code | Ultralytics YOLOv5 @ `794e40d9c2a3e4fe3c0014db6b6924ec0160d498`, unmodified (identical to `weights/nitc_expert_export/yolov5`) |
| Init | `weights/visdrone_best.pt` (VisDrone-person YOLOv5s, SHA-256 `1ca5b545…ffa3bbf`; same checkpoint as the other experts); no `--cfg`, 349/349 tensors transfer |
| Settings | `hyp.scratch-high.yaml`, imgsz 640, batch 32, ≤400 epochs, patience 50, SGD, `--cos-lr`, seed 0, `--cache ram`, AMP |
| Hardware | Modal, 1× NVIDIA L40S (`modal_app.py`, same arguments as `scripts/train.sh`) |
| Outcome | Early-stopped at epoch 94/400 (~8 min); best epoch 43 (0-based) by YOLOv5 fitness on the val scene |

Resolved hyperparameters and arguments of the actual run: `results/train/hyp.yaml`, `results/train/opt.yaml` (paths inside refer to the Modal container). Dataset splits and training configuration were not modified.

## Reproduce the evaluation

The dataset is **not** in git. Rebuild it from the original NITC files (the team's `sar_person.zip` `images/ntic` + `labels/ntic`, or `NTIC_human_dataset_70_percent/`); every file is checked against the manifest SHA-256.

```bash
cd experts/nitc_corrected
bash scripts/fetch_yolov5.sh                                   # copies the identical yolov5/ already in this repo
python tools/build_dataset.py --src <dir with original NITC jpg/txt>   # -> datasets/nitc_scene (1234/220/370)
bash scripts/setup_env.sh                                      # venv + CUDA torch (or make your own venv; see requirements.txt)
bash scripts/verify_setup.sh --checksums                       # optional: dataset/split/checkpoint integrity
bash scripts/evaluate.sh weights/best.pt                       # test split; CPU: DEVICE=cpu BATCH=16 bash scripts/evaluate.sh weights/best.pt
```
Expected: `all 370 3206 0.854 0.756 0.83 0.487` (independently re-run from this folder on CPU, torch 2.11.0: `0.855 0.756 0.83 0.487`; last-digit differences are expected across hardware/torch versions). `TASK=val bash scripts/evaluate.sh weights/best.pt` gives the val row; `bash scripts/evaluate.sh weights/visdrone_best.pt` gives the zero-shot baseline on the new test scene.

Retrain: `bash scripts/smoke_test.sh` then `bash scripts/train.sh` (local GPU), or Modal: `modal volume create nitc-expert-corrected && modal volume put nitc-expert-corrected datasets/nitc_scene /datasets/nitc_scene && MODAL_GPU=L40S modal run --detach modal_app.py::train`, then `modal run modal_app.py::evaluate`. Note: `verify_setup.py` reports a false-negative `torch build supports sm_89` on L40S/RTX 40-series (the torch build ships sm_86 binaries, which run on sm_89); training and eval work.

## Integrating into the MoE

The checkpoint is a standard YOLOv5s, single class `person`, 640 input — the same interface as the old urban expert, so no code changes. `integration/moe_config_urban_corrected.yaml` lists the two keys to override (`experts.weights.urban`, `eval.test_sets.urban`) in a copy of `config.yaml`. Do not change `config.yaml` on main until the team agrees to replace the old expert.

Caveats for MoE evaluation:
- The shared NITC test set (182 images) is leaky for this expert (its frames are in the new train split). Report the corrected-test number above, or retrain/re-evaluate **every** component on scene-disjoint splits before comparing models.
- The old numbers for Heridal and SeaDronesSee were not re-audited here; they need the same leakage audit.

## Reusing the split for gate and multi-domain retraining

Rule: **use the same `split` column everywhere; never train the gate or multi-domain model on images that are val/test for any expert.** `tools/materialize_split.py` writes path lists without copying images:

```bash
python tools/materialize_split.py --manifest splits/nitc_scene_split.csv --root datasets/nitc_scene --out runs/lists/nitc
# -> train.txt/val.txt/test.txt, gate_{train,val,test}.csv (path,domain,scene_id), data.yaml (YOLOv5, single class)
# multi-domain: pass several --manifest/--root pairs (other domains need scene-disjoint manifests with the same columns)
```
The manifest has a `domain` column (`nitc`) and per-image `scene_id`, `split` and SHA-256, so it concatenates with other domains' manifests. Note the current MoE `config.yaml` builds NITC gate data with a random split (`preserve_splits: false`); switch the NITC part to these lists before retraining the gate. `splits/nitc_loso_folds.csv` has 5 leave-one-scene-out folds (test sizes 370/634/220/451/149).

## Contents

```
weights/best.pt              corrected NITC expert (14 MB, SHA-256 e64b8e2a…c106)
weights/visdrone_best.pt     VisDrone-person init checkpoint
configs/nitc_scene.yaml      YOLOv5 dataset config (relative path: yolov5/ next to datasets/)
splits/                      scene split manifest, image lists, leave-one-scene-out folds
docs/                        split_audit.json (leakage audit), scene_locations_check.jpg
results/                     metrics.json/.md, train curves + results.csv, test-set curves, logs
scripts/ tools/ modal_app.py training / evaluation / dataset-rebuild / audit code, Modal launcher
integration/                 MoE config override
```
