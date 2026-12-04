# Terrain-Gated Mixture of Experts for Drone SAR Human Detection

A small CNN gate looks at each drone image, decides its terrain (maritime, urban or vegetation), and sends the full-resolution image to the YOLOv5 expert trained for that terrain.

![architecture](docs/moe_architecture.png)

| Expert | Trained on | Weights |
|---|---|---|
| 1 · Maritime | VisDrone → SeaDronesSee | `weights/best_seabornsee.pt` |
| 2 · Urban | VisDrone → NTIC | `weights/nitc_expert_export/weights/best.pt` |
| 3 · Vegetation | VisDrone → Heridal | `weights/heridal_random_best.pt` |
| Gate | MobileNetV3-Large, 3 classes | `weights/gate_best.pt` |

## Results

End-to-end person detection on the team's shared test sets (`test_images/`), the same images used for the Baseline and Multi-domain models.

| Test set | Model | Precision | Recall | mAP@50 | mAP@50:95 |
|---|---|---|---|---|---|
| Heridal (vegetation)<br>159 img, 288 persons | Baseline | 0.826 | 0.740 | 0.807 | 0.415 |
| | Multi-domain (downsampled) | **0.842** | 0.757 | 0.828 | 0.404 |
| | Multi-domain (weighted) | 0.834 | **0.788** | **0.843** | **0.433** |
| | **MoE (ours)** | 0.803 | 0.781 | 0.801 | 0.369 |
| SeaDronesSee (maritime)<br>1,047 img, 4,372 persons | Baseline | 0.330 | 0.259 | 0.187 | 0.064 |
| | Multi-domain (downsampled) | 0.808 | 0.762 | 0.760 | 0.320 |
| | Multi-domain (weighted) | **0.876** | **0.848** | **0.844** | **0.408** |
| | **MoE (ours)** | 0.834 | 0.809 | 0.806 | 0.371 |
| NITC (urban)<br>182 img, 1,367 persons | Baseline | 0.109 | 0.040 | 0.024 | 0.005 |
| | Multi-domain (downsampled) | **0.985** | **0.990** | **0.992** | **0.814** |
| | Multi-domain (weighted) | 0.980 | 0.980 | 0.991 | 0.806 |
| | **MoE (ours)** | 0.980 | 0.987 | **0.992** | 0.800 |
| Mean over domains | Baseline | | | 0.339 | 0.161 |
| | Multi-domain (downsampled) | | | 0.860 | 0.513 |
| | Multi-domain (weighted) | | | **0.893** | **0.549** |
| | **MoE (ours)** | | | 0.866 | 0.514 |

- The gate routes **100%** of the 1,388 test images to the correct expert.
- MoE vs. Baseline: mean mAP@50 0.339 → 0.866. MoE matches downsampled multi-domain fine-tuning (0.866 vs 0.860) and beats it on maritime (+0.046), but multi-domain with weighted sampling is best overall (0.893).
- Routing matters: running all 3 experts on every image and merging with NMS gives only 0.757 mean mAP@50 (3x the compute); each expert alone scores 0.28–0.34.

Full report with charts and annotated examples: [`runs/moe_eval_sar/report.html`](runs/moe_eval_sar/report.html) (download or clone, then open it in a browser). Baseline and Multi-domain numbers are from the team's YOLOv5 `val.py` runs.

### SAHI on the Heridal baseline

Not yet run with the released baseline weights, so no numbers are reported.

| Test set | Model | mAP@50 | mAP@50:95 |
|---|---|---|---|
| Heridal_random test (159 img, 288 persons) | Baseline, full image | not yet run | not yet run |
| | Baseline + SAHI (1280 px slices) | not yet run | not yet run |

`baselines/sahi` scores with torchmetrics (at most 100 detections per image), so its numbers will not be directly comparable to the table above. The default 1280 px slices are resized to 640 for inference.

### Caveats on possible train/test overlap

- **Maritime.** The expert was trained on a by-video split of SeaDronesSee's official train set (7,590 images). The shared test set appears to be a random 10% of the pooled official train + val images (about 10,477). If so, roughly 72% of it was in the expert's training set. The expert's best mAP@50 on its own held-out videos was 0.657, against 0.806 here. Not yet confirmed image by image.
- **Gate.** It was trained on dataset splits that differ from the shared test sets, so some test images may have been seen in training and the 100% routing figure may be optimistic.
- **`runs/moe_eval/`.** The vegetation expert was trained on a different Heridal split: of the 12 example images there, 3 are in its training split and 6 in its validation split. Use `runs/moe_eval_sar/` instead.

## Model lineage

All detectors are YOLOv5s trained at 640 px. The vegetation and maritime experts were trained on **full images**, not tiles; nothing in the urban or multi-domain checkpoints' recorded options indicates tiling, but their training data was not checked.

```
yolov5s.pt (COCO)
└─ visdrone_best.pt (VisDrone, stage 1)
   ├─ heridal_random_best.pt      Heridal baseline = vegetation expert
   ├─ best_seabornsee.pt          maritime expert (SeaDronesSee)
   ├─ nitc_expert_export/…/best.pt  urban expert (NITC)
   └─ multidomain_{downsampled,weighted}.pt
```

| File in `weights/` | MB | Training options |
|---|---|---|
| `visdrone_best.pt` | 14.3 | `configs/train/stage1_visdrone.opt.yaml` |
| `heridal_random_best.pt` | 14.4 | `configs/train/stage2_heridal_random.opt.yaml` |
| `best_seabornsee.pt` | 56.7 | `configs/train/stage2_sds.opt.yaml` |
| `nitc_expert_export/weights/best.pt` | 14.3 | `configs/train/nitc_expert.opt.yaml` |
| `multidomain_downsampled.pt` | 14.4 | see the report |
| `multidomain_weighted.pt` | 14.4 | `reweighting/` |
| `gate_best.pt` | 17.0 | `config.yaml` (`train`) |

All YOLOv5 runs use `configs/train/hyp.scratch-high.yaml`. Dataset YAMLs are in `configs/data/`; YOLOv5 resolves their relative `path` against its own folder, so edit `path` to your layout. The VisDrone person YAML is not included yet.

To retrain the Heridal baseline from a YOLOv5 checkout:

```bash
python train.py --weights <repo>/weights/visdrone_best.pt --data <repo>/configs/data/heridal_random.yaml \
  --hyp <repo>/configs/train/hyp.scratch-high.yaml --img 640 --batch 32 --epochs 400 --patience 50 \
  --cos-lr --cache ram --workers 4 --seed 0 --name stage2_heridal_random
```

## Setup

```bash
conda create -y -n moe python=3.12
conda activate moe
python -m pip install -r requirements.txt
```

Put the datasets in this folder under these names (paths are set in `config.yaml`):

```
seadronessee/                               # maritime (Hugging Face: dronefreak/SeaDronesSee)
NTIC_human_dataset_70_percent/              # urban
Heridal Human Detection.v1i.yolov5pytorch/  # vegetation (Roboflow export)
extra_urban/VisDrone2019-DET-train/         # extra urban images, gate training only
test_images/                                # team's shared test sets (sar_person_*_test/)
```

The SAHI scripts use our 70/20/10 Heridal split, `Heridal_random/{train,val,test}/{images,labels}` (ask the team for the archive). Set its location with `sahi.dataset` in `config.yaml`. `tools/sds_to_yolo.py --src <SeaDronesSee> --dst <out>` builds the maritime expert's dataset. For SeaDronesSee, run `eval_sahi` with `--test-list baselines/sahi/splits/seadronessee_test.txt`: these are the 1,047 test images the report uses (rebuilt by `tools/sds_team_test_list.py`). `sds/test` (1,547 images) is SeaDronesSee's official val, a different set.

## Run

The trained gate and expert weights are already in `weights/`. To run the MoE:

```bash
python eval_moe.py --output runs/moe_eval_sar   # evaluate on test_images/ (~5 min on an M-series Mac)
open runs/moe_eval_sar/report.html               # metrics, charts, annotated examples

python run_moe.py --source <image or folder> --save   # detect on any images -> runs/moe/
```

To retrain the gate:

```bash
python build_gate_cache.py                 # one-time 320px image cache (~3 min)
python train_gate.py                       # -> weights/gate_best.pt
python eval_gate.py --split test           # accuracy + confusion matrix -> runs/gate_eval/
```

To run the baseline with and without SAHI (from this folder, needs a GPU by default):

```bash
python -m pip install -r baselines/sahi/requirements.txt
python -m baselines.sahi.check_eval             # ground truth vs itself, should give mAP 1.0
python -m baselines.sahi.eval_sahi --no-slice   # baseline, full image
python -m baselines.sahi.eval_sahi              # baseline + SAHI
python -m baselines.sahi.make_tiles             # optional: build the 640 px tile dataset
```

`python -m baselines.sahi.demo_sahi` compares both modes on one image, using stock `yolov5s.pt` (set `sahi.demo.weights`). Paths and settings are in the `sahi` block of `config.yaml`. For NITC, use `--test-list baselines/sahi/splits/nitc_test.txt` (the 182 team-split test images, 1,367 persons).

To run the MoE with SAHI experts on the shared test sets (team-split gate `weights/gate_teamsplit.pt`, top-1). `eval_moe_sahi.py` routes each image to one expert and takes every expert's weights and mode (`plain` or `sahi`, set in `experts.mode`) from the config. SAHI experts use the `sahi.eval` settings of `eval_sahi` (640 px slices, 20% overlap). Scoring is `eval_moe.py`'s val.py-style, plus TP / FP / FN at score ≥ 0.25 and IoU ≥ 0.5. It expects `../sds_team`, `../nitc_team` and `../heridal/Heridal_random` next to this folder (`tools/build_sds_team.py`, `tools/build_nitc_team.py`), and writes `results.md` and `summary.json`.

```bash
# C (main): all three experts are tile models + SAHI
python eval_moe_sahi.py --config configs/moe_tiles_sahi.yaml --output runs/moe_tiles_sahi_eval_teamsplit
# A (comparison): vegetation tile model + SAHI, maritime and urban experts plain
python eval_moe_sahi.py --config configs/moe_mixed_sahi.yaml --output runs/moe_mixed_sahi_eval_teamsplit
```

The tile models were trained on `tools/make_team_tiles.py` output (the `heridal_tiles` recipe applied to the train/val splits of `sds_team` and `nitc_team`; test images are never tiled).

`eval_moe.py` also writes `results_table.md` and `results_table.tex`: per-test-set Precision / Recall / mAP@50 / mAP@50:95 plus a mean-over-domains row, in the same layout as the team table. To add the team's Baseline and Multi-domain models as rows, list their weights in `config.yaml`:

```yaml
experts:
  baselines:
    Baseline: weights/<baseline>.pt
    Multi-domain: weights/<multi_domain>.pt
```

Useful flags: `eval_moe.py --limit 10` (quick check), `--from-cache` (re-render the report), `--tta` (5-crop gate). `run_moe.py --mode top2` adds the second-best expert when the gate is unsure.

## Layout

```
moe/                 library code
  data.py            dataset discovery and splits
  cache.py           320px gate-image cache
  gate_data.py       gate dataset and augmentation
  gate_model.py      MobileNetV3 gate
  experts.py         YOLOv5 experts, router, box merging
  utils.py           config, device, seed
build_gate_cache.py  train_gate.py  eval_gate.py  ood_check.py  run_moe.py  eval_moe.py
baselines/sahi/      SAHI evaluation, label check, demo and tiling
configs/             dataset YAMLs and recorded training options
reweighting/         data preparation and domain-balanced training
tools/audit_datasets.py   one-off dataset audit -> docs/audit_report.md
tools/sds_to_yolo.py      SeaDronesSee -> YOLO layout
config.yaml          all settings
weights/             gate + expert checkpoints (YOLOv5 code in weights/nitc_expert_export/yolov5)
```

## Notes

- Test sets: `eval.test_sets` in `config.yaml` points at the team's shared split in `test_images/`. The gate's own training/validation splits (official NTIC and Heridal splits, SeaDronesSee val split by frame ID) are separate; `runs/moe_eval/` holds an earlier evaluation on those.
- These are in-domain results, and NTIC test frames come from the same videos as its training frames, so urban scores are optimistic.
- Some SeaDronesSee labels are offset by a few pixels, which lowers maritime mAP even where detections are correct.
- `ood_check.py --source <folder> --expect urban` routes outside images to check the gate learned terrain, not dataset cues (VisDrone val: 100% urban).
