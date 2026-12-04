# Terrain-Gated Mixture of Experts for Drone SAR Human Detection

A small gate looks at each drone image, decides its terrain (maritime, urban or vegetation), and sends the full-resolution image to the YOLOv5 expert trained for that terrain. Two gates are available: the default MobileNetV3 CNN gate (Gate A), and an opt-in CLIP-based semantic gate (Gate B, `--gate semantic`, see [Semantic gate](#semantic-gate-opt-in)). The experts and the router are the same for both.

![architecture](docs/moe_architecture.png)

| Expert | Trained on | Weights |
|---|---|---|
| 1 · Maritime | VisDrone → SeaDronesSee | `weights/best_seabornsee.pt` |
| 2 · Urban | VisDrone → NTIC | `weights/nitc_expert_export/weights/best.pt` |
| 3 · Vegetation | VisDrone → Heridal | `weights/heridal_random_best.pt` |
| Gate A (default) | MobileNetV3-Large, 3 classes | `weights/gate_best.pt` |
| Gate B (opt-in) | frozen CLIP ViT-B/32 + linear probe + zero-shot prompts | `weights/semantic_gate.pt` (CLIP weights download on first use) |

## How the gate evolved

The gate went through two versions. The router and the three experts stayed the same for both.

**Version 1 · MobileNetV3 CNN gate (Gate A).** A small CNN fine-tuned on our three datasets, labelled by which dataset each image came from. It routes **99.86%** of the 1,388 test images correctly (1,386) and gives mean mAP@50 of 0.866. We planned to explore more because each terrain in our data is one dataset, meaning one camera, flying height and viewing angle. A CNN can score well by recognising the dataset instead of the terrain, and our test split cannot reveal that. It showed up on photos from outside our datasets. A forest photo was sent to the urban expert, likely because NTIC has angled rooftop scenes with trees. On 90 openly licensed outside photos the gate got only **52 of 90** right.

![Version 1: MobileNetV3 CNN gate](docs/report/figures/moe_architecture.png)

**Version 2 · CLIP semantic gate (Gate B), the gate we are using.** A frozen CLIP model describes what is in the image. A small trained classifier and a set of text sentences each vote on the terrain, and the votes are blended. We chose it because it routes our test images just as well (**99.93%**, same 0.866 mAP@50) while getting **89 of 90** outside photos right. It also says when it is unsure, so top-2 mode can run two experts without leaving the mixture of experts. The cost is a 605 MB CLIP download and a little more compute. Details, results and caveats are in [Semantic gate (opt-in)](#semantic-gate-opt-in). In the code, Gate A is still the default, so add `--gate semantic` to use Gate B.

![Version 2: CLIP semantic gate](docs/moe_architecture_semantic_gate.png)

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

- The gate routes **99.86%** of the 1,388 test images to the correct expert (1,386; two maritime images go to the urban expert). It trains only on the shared train/val split, so it never sees these test images.
- MoE vs. Baseline: mean mAP@50 0.339 → 0.866. MoE matches downsampled multi-domain fine-tuning (0.866 vs 0.860) and beats it on maritime (+0.046), but multi-domain with weighted sampling is best overall (0.893).
- Routing matters: running all 3 experts on every image and merging with NMS gives only 0.757 mean mAP@50 (3x the compute); each expert alone scores 0.28–0.34.

Full report with charts and annotated examples: [`runs/moe_eval_sar/report.html`](runs/moe_eval_sar/report.html) (download or clone, then open it in a browser). Baseline and Multi-domain numbers are from the team's YOLOv5 `val.py` runs. All MoE rows above use the default gate (Gate A).

## Semantic gate (opt-in)

Each terrain in the gate's training data is one dataset, meaning one camera, flying height and viewing angle. A gate fine-tuned end to end can score 99.86% on the test split by recognising the dataset instead of the terrain. On 90 photos from outside our datasets, the default gate sends 32 maritime and vegetation photos to urban. The semantic gate is built to avoid that. It is not the default.

How it works (Gate B in the diagram):

1. The image is shrunk like the default gate's input (short side 320), then to CLIP's 224×224 centre crop.
2. A frozen CLIP ViT-B/32 (OpenAI weights, 88M, never trained here) turns the image into 512 numbers. CLIP was trained on hundreds of millions of photos with captions, so an image and a sentence that describe the same thing end up with similar numbers.
3. Two classifiers read those numbers:
   - **Trained classifier** (a linear layer, 512→3, 1,539 weights). It learns from our shared train split: 7,334 maritime, 7,748 urban and 1,105 vegetation images, labelled by source dataset.
   - **Text matching** (zero-shot). It uses none of our images and no training. We wrote 4 sentences per terrain (table below). CLIP turns each sentence into 512 numbers, the 4 are averaged into one "fingerprint" per terrain, and the image gets the terrain whose fingerprint is closest.
4. Each classifier gives probabilities, and the two are blended 50/50. The gate is *unsure* when the two pick different terrains or the blended top probability is below 0.6. In `--mode top2` an unsure image runs the two best experts and their boxes are merged. Routing never leaves the mixture of experts.

The sentences used by text matching (`PROMPTS` in `moe/semantic_gate.py`):

| Terrain | Sentences |
|---|---|
| maritime | "an aerial photo of open sea water" · "a drone photo of the ocean with a small boat" · "a top-down drone view of a lake or sea" · "an aerial photo of calm water with swimmers" |
| urban | "an aerial photo of a city street with cars and buildings" · "a drone photo of a building rooftop" · "an aerial view of an urban area with roads and houses" · "a drone photo of a campus with buildings and pavement" |
| vegetation | "an aerial photo of a forest" · "a drone photo of trees and bushes on open land" · "a top-down aerial photo of dry grassland and shrubs" · "a photo looking down at a forest trail between trees" |

The sentence fingerprints are saved inside `weights/semantic_gate.pt`, so after editing the sentences rerun `python train_semantic_gate.py` (quick, because the image features are cached).

| Check | Gate A (default) | Gate B (semantic) |
|---|---|---|
| Routing accuracy, shared test split (1,388 images) | 99.86% (1,386) | 99.93% (1,387) |
| End-to-end mean mAP@50 on that split | 0.866 | 0.866 |
| VisDrone val routed urban (548 images, unseen split) | 100% | 99.1% |
| 90 outside photos routed correctly | 52 (58%) | **89 (99%)** |
| Wrong routes among the 90 | 38 | 1 (flagged unsure) |

- **Outside photos:** 30 per terrain from Wikimedia Commons (openly licensed), listed in [`docs/gate_probe_sources.md`](docs/gate_probe_sources.md). The photos themselves are not in the repo (47 MB). I chose them by eye from scene content, before running either gate. Reproduce with `eval_semantic_gate.py --probe-dir <folder with maritime/ urban/ vegetation/>`.
- **Where the gain comes from:** text matching alone gets 89/90 and the trained classifier alone 82/90. The blend is kept because text matching alone is weaker on our own test split (97.4%, mostly NTIC's angled rooftop scenes), and because the two disagreeing is a useful warning sign.
- **Never-seen-dataset check:** a probe refit without NTIC still routes 99.2% of NTIC frames to urban. Refit without VisDrone it routes 84%, partly because some VisDrone frames show harbours and sea. The default gate cannot be tested this way without retraining it.
- **Cost of top-2:** the gate is unsure on about 2.7% of test images. Running two experts on those scores 0.864 mean mAP@50 against 0.866 for always using one, because the gate was already right on them. Top-2 is a safety net for unfamiliar images, which the test split cannot measure.
- **Caveats:** the outside photos are clean, unambiguous scenes, easier than real SAR frames, and there are only 90 of them from one run. The 50/50 blend and the 0.6 cutoff were fixed before the photos were collected and were not tuned on them. Retuning on this set would use it up, so a new set would be needed. The prompts were written after looking at sample images from the three datasets and one outside forest photo (which is not among the scored 90).
- **Requirements:** `python -m pip install open_clip_torch`. The first run downloads 605 MB of CLIP weights.

## Setup

```bash
conda create -y -n moe python=3.12
conda activate moe
python -m pip install -r requirements.txt
```

Only the semantic gate needs one more package: `python -m pip install open_clip_torch` (it downloads 605 MB of CLIP weights on first use). Skip it if you use the default gate.

Put the datasets in this folder under these names (paths are set in `config.yaml`):

```
sar_person/                                 # team's shared train/val/test split: images/<dataset>/<split> for seadronessee, ntic, heridal
extra_urban/VisDrone2019-DET-train/         # extra urban images, gate training only
test_images/                                # team's shared test sets (sar_person_*_test/)
```

## Run

The trained gate and expert weights are already in `weights/`. To run the MoE:

```bash
python eval_moe.py --output runs/moe_eval_sar   # evaluate on test_images/ (~5 min on an M-series Mac)
open runs/moe_eval_sar/report.html               # metrics, charts, annotated examples

python run_moe.py --source <image or folder> --save   # detect on any images -> runs/moe/
```

Both scripts use the default gate (Gate A). Add `--gate semantic` to use the CLIP semantic gate (Gate B) instead:

```bash
python run_moe.py --source <image or folder> --mode top2 --gate semantic --save
python eval_moe.py --gate semantic --output runs/moe_eval_semantic
```

To retrain the gate:

```bash
python build_gate_cache.py                 # one-time 320px image cache (~3 min)
python train_gate.py                       # -> weights/gate_best.pt
python eval_gate.py --split test           # accuracy + confusion matrix -> runs/gate_eval/
```

To retrain and evaluate the semantic gate (it reuses the 320px cache above):

```bash
python train_semantic_gate.py              # CLIP features (~3 min), then fits the probe -> weights/semantic_gate.pt
python eval_semantic_gate.py --test-cache runs/moe_eval_sar/predictions.pkl --probe-dir <folder> --output runs/semantic_gate_eval
```

`<folder>` holds `maritime/`, `urban/` and `vegetation/` sub-folders of outside photos. `predictions.pkl` is written by `eval_moe.py`. The report compares both gates on the test split, the outside photos and end-to-end mAP.

`eval_moe.py` also writes `results_table.md` and `results_table.tex`: per-test-set Precision / Recall / mAP@50 / mAP@50:95 plus a mean-over-domains row, in the same layout as the team table. To add the team's Baseline and Multi-domain models as rows, list their weights in `config.yaml`:

```yaml
experts:
  baselines:
    Baseline: weights/<baseline>.pt
    Multi-domain: weights/<multi_domain>.pt
```

Useful flags: `eval_moe.py --limit 10` (quick check), `--from-cache` (re-render the report), `--tta` (5-crop gate). `run_moe.py --mode top2` adds the second-best expert when the gate is unsure (Gate A: top probability below 0.75; Gate B: its two classifiers disagree or the top probability is below 0.6). `--tta` only applies to Gate A.

## Layout

```
moe/                 library code
  data.py            dataset discovery and splits
  cache.py           320px gate-image cache
  gate_data.py       gate dataset and augmentation
  gate_model.py      MobileNetV3 gate (Gate A)
  semantic_gate.py   CLIP semantic gate (Gate B, opt-in)
  experts.py         YOLOv5 experts, router, box merging
  utils.py           config, device, seed
build_gate_cache.py  train_gate.py  eval_gate.py  ood_check.py  run_moe.py  eval_moe.py
train_semantic_gate.py  eval_semantic_gate.py
tools/audit_datasets.py   one-off dataset audit -> docs/audit_report.md
config.yaml          all settings
weights/             gate + expert checkpoints (YOLOv5 code in weights/nitc_expert_export/yolov5)
```

## Notes

- Test sets: `eval.test_sets` in `config.yaml` points at the team's shared split in `test_images/`. The gate trains only on the shared train/val split in `sar_person/` (seed 0), so it never sees these test images. `runs/moe_eval/` is an older evaluation from before the gate was retrained (old gate, trained on each dataset's official folders, which overlapped this test set).
- These are in-domain results, and NTIC test frames come from the same videos as its training frames, so urban scores are optimistic.
- Some SeaDronesSee labels are offset by a few pixels, which lowers maritime mAP even where detections are correct.
- `ood_check.py --source <folder> --expect urban` routes outside images with the default gate (Gate A) to check it learned terrain, not dataset cues (VisDrone val: 100% urban). That check is easy to pass, because VisDrone is also in the gate's training data. The 90-photo comparison in [Semantic gate](#semantic-gate-opt-in) is a stricter test.
- Limitation, out-of-scope images: the experts were fine-tuned on small, far-away people seen from above, and they miss many people in close-up, angled or ground-level photos. On three stock photos (a man in a forest, a rescuer on a hillside, two swimmers at a beach), our experts and both multi-domain models missed most of the people, while a stock COCO YOLOv5s found most of them. The gap is in the experts, so a better gate does not fix it. Treat the system as built for high-altitude drone frames.
- The diagram's source is `docs/moe_architecture.svg`. `docs/moe_architecture.png` is rendered from it at 2x.
