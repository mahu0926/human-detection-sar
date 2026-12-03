# Cross-environment human detection — comparison demo

Upload one aerial image and see **every checkpoint from the mid-semester report side by side**:

| Panel | What runs |
|---|---|
| Baseline | YOLOv5s, VisDrone → Heridal |
| Multi-domain · Downsampled | YOLOv5s fine-tuned on Heridal + SeaDronesSee (every 6th frame) + NITC |
| Multi-domain · Weighted | same, with weighted sampling (α = 0.5) |
| Mixture of Experts | MobileNetV3 terrain gate → one of three YOLOv5s experts (top-2 + NMS merge when the gate is unsure) |

Each panel is labelled with its training recipe and shows person count and latency; the MoE panel also shows the gate's terrain probabilities and which expert(s) it routed to. A **comparison table** under the panels puts the four models side by side: per-image mAP@50 / mAP@50:95, precision / recall / F1 and TP / FP / FN (when the image has ground-truth labels), plus the report's full-test-set numbers (Table 3) for reference.

Controls: confidence slider (live, no re-run) · show scores · show ground truth · add labels · 2×2 / 1×4 layout · synced zoom & pan · **Export PNG** of the side-by-side comparison, table included (exports the current zoom).

> **Synthetic mode.** Any checkpoint that is not in `ckp/` is replaced by generated boxes so you can rehearse the UI before the weights exist. These panels carry a yellow **SYNTHETIC** badge, a page banner and a watermark in exported PNGs. They are *not* predictions. For the real demo start with `--strict`, which refuses to run unless every checkpoint is present.

---

## 1. Quick start (Mac, Apple-silicon M2)

Needs Python 3.10–3.12 and git (`brew install python@3.11 git` if missing).

```bash
unzip uav-demo.zip && cd uav-demo
./setup.sh                  # venv + deps + clones yolov5 into third_party/ (a few minutes)
./run.sh                    # opens http://127.0.0.1:8000
```

`./setup.sh --lite` installs only the web dependencies (no torch) — enough to try the UI in synthetic mode.

If `python3` is not the version you want: `PYTHON=python3.11 ./setup.sh`.

## 2. Add the checkpoints

Copy the files into `ckp/` using the names in [`ckp/README.txt`](ckp/README.txt):

```
ckp/baseline.pt                  ckp/expert_maritime.pt
ckp/multidomain_downsampled.pt   ckp/expert_urban.pt
ckp/multidomain_weighted.pt      ckp/expert_vegetation.pt
                                 ckp/gate.pt
```

Then restart. The terminal prints a table showing every file as `OK`, `SYNTHETIC` or `ERROR`; the same table is in the page under **Checkpoint status**. Files can be added one at a time — the rest stay synthetic until they arrive.

For the actual demo:

```bash
./run.sh --strict
```

Names/paths, labels and the reported numbers all live in [`models.yaml`](models.yaml); no code changes are needed to rename files, add a model, or change the gate threshold.

## Updating an existing copy

Unzip the new zip over the project folder (your `ckp/`, `.venv`, `third_party/` and any `demo_images/` content are not in the zip, so they are untouched), then **restart** the server:

```bash
cd <folder that contains uav-demo>
unzip -o "$(ls -t ~/Downloads/uav-demo*.zip | head -1)" -x 'uav-demo/models.yaml'    # newest download
cd uav-demo && ./run.sh
```

* The page footer shows **`Demo build vN · ui <hash>`**. If it is missing, or N is lower than expected, you are still running an older copy (wrong zip, or the server was not restarted). Browsers renaming a repeat download to `uav-demo (1).zip` is the usual culprit, hence the `ls -t` above.
* The server restarts are needed for Python changes; the browser never serves stale UI files (they are revalidated and fetched by content hash).

## 3. Using it

1. Click the drop box (or drag an image anywhere, or paste). JPG / PNG / WebP.
2. All four panels fill in together. Move the **confidence** slider to filter boxes instantly.
3. Scroll to zoom, drag to pan, double-click (or **Reset zoom**) to reset. All panels move together — people in 4000×3000 Heridal frames are only a few pixels wide, so zoom in to compare. Boxes smaller than ~14 px get a ring so they can be found on a projector.
4. **Export PNG** saves a 2×2 comparison sheet (titles, per-model counts/latency/TP-FP-FN, gate output and the comparison table) at the current confidence and zoom.

See section 3a for the ground-truth overlay and the comparison table.

## 3-routing. Manual routing of the Mixture of Experts

The **Routing** control in the Mixture of Experts panel chooses how the expert is picked, for **both** MoE panels at once (MoE and, when SAHI is on, MoE + SAHI):

| Choice | What happens |
|---|---|
| **Gate (auto)** (default) | the MobileNetV3 gate looks at the image and routes it (top-2 when it is unsure), as in the report |
| **Maritime (sea) / Urban / Vegetation** | the gate is **skipped**: that terrain's expert is used directly. MoE + SAHI uses the same terrain's *tile-trained* expert |

* Typical uses: show what the gate buys you (force the wrong expert on an image and watch it collapse, as in the report's Table 5), run an image the gate misroutes, or compare the experts on one image.
* In manual mode the gate bars stay visible but greyed out, with a line saying what the gate alone would have chosen; the MoE latency no longer includes the gate. The table notes the manual routing.
* Changing the choice re-runs **only** the two MoE panels (the other panels do not depend on it), and the choice is kept for the next image you upload. If SAHI is switched off at the time, MoE + SAHI is refreshed when you switch it on.
* A manual route only needs the chosen expert's checkpoint: the gate checkpoint is not used for routing in that mode.
* The reported-numbers rows in the table still follow what the *gate* thinks the image is, not the manual choice, so forcing a wrong expert does not change which test set's numbers you are shown.

## 3a. Ground truth and the comparison table

Per-image mAP needs to know where the people really are, so the app looks for the image's **YOLO label file**:

1. **Found by name.** Upload `heridal_ab12.jpg` and the app looks for `heridal_ab12.txt` anywhere under `demo_images/` (set in `labels_dirs` in `models.yaml`). Simply copy the unzipped test folders (`heridal/images`, `heridal/labels`, …) into `demo_images/`; the header shows "N label files indexed". New files are picked up without a restart.
2. **Attached.** Click **Add labels (.txt)**, or select/drop the image and its `.txt` together (they are paired by name).
3. **None** (e.g. an image found online) → detections are drawn as plain **blue** boxes, with no legend and no ground-truth colouring. The table shows, per model, how many persons were detected at the confidence slider, their mean confidence and the inference time (more detections is not "better": without labels nothing can be scored), plus the report's full-test-set numbers for reference.

With labels, the panels switch to the Fig. 2 view (uncheck *Show ground truth* for plain boxes):

| Colour | Meaning |
|---|---|
| **green** | correct detection (overlaps a labelled person with IoU ≥ 0.5) |
| **red** | false alarm — nothing there (overlaps no labelled person) |
| **orange** | *near a person, not counted* — it overlaps a labelled person by less than half (IoU < 0.5: right place, box off) or duplicates one already found |
| **yellow dashed** | a labelled person this model missed |

**An orange box next to a yellow dashed box is one person counted twice** — once as a false alarm and once as a miss — because the predicted and the labelled box disagree by a few pixels. For people only a few pixels wide that happens easily (a person 8 px wide drops below IoU 0.5 with a 3 px offset; 12 px wide, 5 px), and the report notes the same for SeaDronesSee, whose labelled boxes are sometimes offset. Zoom in to compare the two boxes. The table splits false alarms into "nothing there" and "near a person" so you can tell genuine mistakes from alignment misses. The table under the panels then shows, per model:

| Row | Meaning |
|---|---|
| mAP@50, mAP@50:95 | Average precision over **all** confidence levels (detections down to 0.001), at IoU 0.5 / averaged over IoU 0.5…0.95. Does not move with the slider. |
| Precision, Recall, F1, TP, FP, FN | At the confidence slider's current value. Correct = overlaps a labelled person with IoU ≥ 0.5, each person claimed once, highest score first. |
| Reported on the full test sets | The report's Table 3 for the terrain the gate predicted, and the 3-domain mean — for reference only. |

**Read the per-image numbers with care.**
* With 1–16 people per image, mAP moves in big steps (one miss can cost 0.1–0.5). Use it together with TP / FP / FN.
* AP is the standard **COCO definition**. YOLOv5's `val.py` adds an interpolation ramp that is generous when recall is incomplete (it scores "found 1 of 8 people" at 0.56 instead of 0.13 and a perfect detector at 0.995), which is misleading on a single image; the YOLOv5 variant is still available in `server/metrics.py` (`method="yolov5"`) and covered by tests.
* Per-image numbers are **not comparable** with the full-test-set mAP from the report; that is why the report's numbers are kept in their own block.
* "Best" cells are highlighted only when the models actually differ. False-alarm and missed counts are not highlighted (a model that detects nothing has no false alarms).

`scripts/pick_demo_images.py` (next section) copies each picked image **together with its label file**, so picked images get these metrics automatically when you put them in `demo_images/`.

## 3b. Choosing demo images (one per terrain)

`scripts/pick_demo_images.py` runs **your real models** over a dataset's **test split**, scores every image against its ground-truth labels (TP / FP / FN → F1 per model at the UI's confidence threshold, IoU ≥ 0.5), and copies the images that best illustrate a story into `demo_images/`.

| Story | Meaning | Use for |
|---|---|---|
| `all-good` | every model's F1 ≥ 0.7 (ranked by the weakest model) | Heridal — "all models do the basic job" |
| `ours-better` | our 3 models' F1 ≥ 0.7 **and** ≥ 0.3 above the baseline | NITC (urban), SeaDronesSee (marine) |

Point it at the same YOLOv5 dataset `.yaml` you gave `val.py` (`--data`); it then uses exactly that **test** split and finds labels the way YOLOv5 does (`.../images/<ds>/test` → `.../labels/<ds>/test`). For example, with the layout from the weighted-model test logs:

```bash
source .venv/bin/activate     # (setup.sh created it)
D=/home/ubuntu/datasets/sar_person/configs

python scripts/pick_demo_images.py --story all-good    --terrain vegetation --data $D/heridal.yaml       --out demo_images/heridal --min-gt 2
python scripts/pick_demo_images.py --story ours-better --terrain urban      --data $D/ntic.yaml          --out demo_images/urban
python scripts/pick_demo_images.py --story ours-better --terrain maritime   --data $D/seadronessee.yaml  --out demo_images/marine --sample 200
```

(`--images DIR` works too if you only have a folder; `--labels DIR` overrides label lookup.)

* **Run it where the datasets are.** The Heridal/SeaDronesSee test images are large; running on the machine that holds them (copy `uav-demo` + `ckp/` there, or `scp` the test folders to your Mac) avoids moving gigabytes. To reuse the exact YOLOv5 checkout you trained with: `YOLOV5_DIR=~/yolov5 python scripts/pick_demo_images.py ...`.
* **Use the test split only** (the default `--split test`). Training/validation images flatter the models and would misrepresent the results.
* **Leak check across models.** The test split above belongs to *one* model's training run. If teammates' models (baseline, downsampled, the MoE experts) were trained on a *different* split, an image that is "test" for you may have been a *training* image for them, which flatters their panel. Ask for their train/val folders, image lists or dataset `.yaml` files and pass them: `--exclude <their_train_dir> <their_data.yaml> ...`. Any image whose **file name** appears there is never picked. (Matching is by name, so it cannot catch re-exports that renamed files, e.g. a fresh Roboflow download.)
* Images with no label file are treated as background and skipped (the Heridal test log shows 66 of 159 are backgrounds). Heridal averages only ~3 people per labelled image, so use `--min-gt 2` there.
* It refuses to run unless every real checkpoint loads (no fake numbers). `--sample N` scores a random subset — SeaDronesSee has ~1,000 test images, so start with 200.
* `--terrain` also requires the MoE gate to route the image to the right expert first.
* Defaults skip images with fewer than 3 or more than 25 people (`--min-gt`, `--max-gt`); the report notes failures concentrate in crowded Heridal scenes, so mention that these picks exclude them.
* Besides the picks, it prints dataset-level F1/precision/recall per model and the % of images where each model beats the baseline. **Quote that alongside the example** so a hand-picked image is not mistaken for typical behaviour. Full per-image scores are written to `<out>/scores.csv`.
* Near-duplicate frames from one video sequence can fill the top ranks (SeaDronesSee); if so, pick from different ranks.

Then drag the picked images into the demo. Run the unit tests for the scoring code with `python -m unittest discover -s tests`.

## 3c. SAHI ablation (tiled inference)

Report section 5 asks whether slicing a large frame into tiles (SAHI) helps find tiny people. Switch on **SAHI ablation** (top bar) and every model gets a SAHI partner **right next to it**: Baseline | Baseline + SAHI, Downsampled | Downsampled + SAHI, Weighted | Weighted + SAHI, MoE | MoE + SAHI, and the tile-trained model on a row of its own (its partner is *Baseline + SAHI*: same SAHI, different training). Each SAHI panel shows what SAHI changed versus its partner (`vs plain: TP +2 · FP +5 · FN −2`) and shares the zoom and colour of its partner, so you compare the same spot.

| Panel | What runs | In the report (Heridal test) |
|---|---|---|
| Baseline + SAHI | the baseline weights on every 640×640 tile (20% overlap) + one whole-image pass | mAP@50 **0.622**, mAP@50:95 0.294 — *worse* than plain inference (0.807 / 0.415): the weights never saw people at full-resolution scale, and ~48 tiles add false positives on rocks and vegetation |
| Tile-trained + SAHI | baseline fine-tuned 20 epochs on full-resolution tiles, then SAHI | mAP@50 **0.810**, mAP@50:95 0.435 (mean recall 0.455 → 0.574): SAHI only helps when training and inference use the same scale |
| Downsampled / Weighted + SAHI | the same weights as their partner, on tiles | **not in the report** — exploratory |
| MoE + SAHI | the gate looks at the **whole image** and picks the terrain as usual; that terrain's **tile-trained expert** (`experts_tile` in `models.yaml`) then runs on the tiles (top-2 results merged as in the MoE panel). The panel says which expert file ran | **not in the report** — exploratory. It differs from the MoE panel in training *and* inference, so a gain or loss cannot be credited to SAHI alone |

* The comparison table groups the columns by model (`standard | + SAHI`) and adds the report's Heridal numbers where they exist ("–" elsewhere; the table says which columns are exploratory). The report evaluated SAHI on Heridal only, so on other terrains treat these panels as a what-if, not a result.
* **Show tiles** draws the tile grid (48 tiles for a 4000×3000 frame). Export PNG includes all visible panels and the grouped table.
* Off by default: every SAHI panel runs the detector ~49 times (48 tiles + the whole image). The panels run **one after another and appear as each finishes**; switching the option on never re-runs the main panels. With five SAHI panels expect several seconds in total (the cost scales with the image: a 1920×1080 frame has only 8 tiles).
* MoE + SAHI is one possible definition (gate on the whole image, SAHI per expert). Gating every tile separately would be a different method and is not implemented.
* **Files:** the SAHI panels reuse their partner's weights (`ckp/baseline.pt` is the team repo's `heridal_random_best.pt`); the tile-trained models are `ckp/expert_vegetation_tile.pt` (the team repo's `yolov5s_visdrone_heridal_tiles.pt`, renamed; it is both the *Tile-trained + SAHI* panel and MoE + SAHI's vegetation expert), `ckp/expert_urban_tile.pt` and `ckp/expert_maritime_tile.pt`. If it is missing, the page runs fine and only that panel is unavailable (also under `--strict`).
* **The settings mirror the team repo** (branch `submission/sahi-baseline`, `baselines/sahi/eval_sahi.py` + `config.yaml` `sahi.eval`), verified by reading that code and the SAHI source:

  | Setting | Value | Where it comes from |
  |---|---|---|
  | Tiles | 640×640, 20% overlap → 48 on a 4000×3000 frame | `slice: 640`, `overlap: 0.2` |
  | Whole-image pass | **yes**, added to the tiles | SAHI's `perform_standard_pred=True` default (the repo does not override it) |
  | Confidence floor / image size | 0.001 / 640 | `sahi.eval.conf`, `image_size` |
  | Per-pass NMS | IoU 0.45, ≤ 1000 boxes | defaults of the `yolov5` package that SAHI wraps |
  | Merging the passes | **NMS, IoU ≥ 0.5** (keeps the best box, no merging) | SAHI's default is GREEDYNMM/IOS, but SAHI **automatically switches to NMS/IOU when the model confidence is below 0.1** (true in every release since at least 0.11.14); 0.001 is below that |

  The tiling is the same algorithm as SAHI's `get_slice_bboxes`, re-implemented in `server/sahi.py` (not the `sahi` package), with tests that pin these defaults to the table above.
* **Which checkpoint is which** (from the options saved inside each file): `visdrone_best.pt` is the stage-1 VisDrone pretrain — *not* tile-trained, the shared starting point of every other model; `heridal_random_best.pt` is the baseline (VisDrone → Heridal, 400 epochs, full images); `yolov5s_visdrone_heridal_tiles.pt` is the tile-trained model (`heridal_tiles.yaml`, 20 epochs, run name `tiles_quick`, initialised from `sahi_exp/best.pt`, which is not in the repo).
* **Caveats.** The repo's README still says "not yet run with the released baseline weights" and mentions 1280 px slices; its code and `config.yaml` use 640 px, which is what the demo follows. The repo scores with torchmetrics (top-100 detections per image, COCO-style), the report's 0.622 / 0.810 came from the earlier `sahi_exp` experiments, and the demo's per-image table uses its own scorer, so none of these three numbers is directly comparable. To get SAHI numbers for the *released* weights, run `python -m baselines.sahi.eval_sahi` (and with `--weights weights/yolov5s_visdrone_heridal_tiles.pt`) in the team repo, then update the `benchmark` values of the two SAHI entries in `models.yaml`.

## 4. Running on AWS (optional)

It works; a Mac is simpler for an in-person demo (no network dependency). If you want a GPU box, use `g4dn.xlarge` (the report's training instance) with Ubuntu + NVIDIA drivers (or a Deep Learning AMI), then:

```bash
# on the instance, after copying the project and ckp/ files over
./setup.sh
./run.sh --no-browser            # serves on 127.0.0.1:8000 of the instance
```

```bash
# on your laptop: forward the port, then open http://localhost:8000
ssh -L 8000:localhost:8000 ubuntu@<instance-public-ip>
```

Prefer the SSH tunnel over `--host 0.0.0.0` + an open security-group port: the demo server has no authentication.

## 5. How inference matches the report

* YOLOv5 pre-processing as in `val.py`: long side → 640 (`INTER_AREA` when shrinking), grey padding to a multiple of 32. NMS IoU 0.6 via YOLOv5's own `non_max_suppression`.
* The server returns every box ≥ 0.05; the UI default threshold is 0.25 (as in the report's Fig. 2). The report's *metrics* use 0.001 — those numbers are shown as reported, not recomputed.
* Gate: image resized to short side 256, 224 center crop, **no letterbox**, ImageNet normalisation, softmax. `max p < 0.75` → top-2 experts, boxes merged with NMS IoU 0.5. Otherwise only the top expert runs (the other two are not executed).
* Checkpoints are loaded with the YOLOv5 source tree in `third_party/yolov5` (needed to un-pickle them). If you trained with a particular commit/fork, use the same one: `YOLOV5_REF=<commit> ./setup.sh`, or point `YOLOV5_DIR` at your checkout.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| Panel shows **ERROR**, see *Checkpoint status* | The file exists but failed to load — the message says why. Errors are never replaced by synthetic output. |
| `Can't get attribute 'DetectionModel' …` / `No module named 'models…'` | yolov5 version differs from training. Check out the training commit in `third_party/yolov5`. |
| `No module named 'pathlib._local'` | The checkpoint was saved under Python 3.13 and you run ≤ 3.12. Handled automatically (`install_pickle_shims` in `server/detectors.py`); if you see it, you are on an older copy of the demo. |
| `gate checkpoint does not match …` | `server/detectors.py` (`TerrainGate._build`) expects torchvision `mobilenet_v3_large` with `classifier[3] = Linear(1280, 3)` (this reproduces the report's 4.21M params). Adjust if your gate was built differently. |
| Gate routes to the wrong expert | Check `gate.classes` order in `models.yaml` matches the order used when training the gate. |
| MPS error / odd results on Mac | `./run.sh --device cpu`. (`PYTORCH_ENABLE_MPS_FALLBACK=1` is already set.) |
| Page looks like an old version after an update | See *Updating an existing copy*: check the footer's build number, unzip the newest zip, restart `./run.sh`. |
| Port in use | `./run.sh --port 8001` |
| "This browser cannot display that file" | Convert TIFF/other formats to JPG or PNG. |

## 7. Layout

```
models.yaml            panels, checkpoint paths, labels, Table 3 numbers, gate settings, label folders
run.py / run.sh        start the server          setup.sh   one-time install
ckp/                   put .pt files here        third_party/   yolov5 clone lands here
server/                FastAPI backend: config, registry (load + MoE routing), detectors, SAHI tiling, metrics, ground truth, synthetic fallback
static/                single-page UI (index.html, app.js, style.css) - no CDN, works offline
scripts/make_dummy_checkpoints.py   random-weight checkpoints to smoke-test the real code path
scripts/pick_demo_images.py         score a test split with the real models and copy the best demo images
demo_images/                        picked images + their label files    tests/   unit tests (matching, AP, label lookup)
```

Smoke-test the real inference path without the trained files (random weights — output is noise):

```bash
source .venv/bin/activate
python scripts/make_dummy_checkpoints.py --out ckp_dummy
python run.py --ckp-dir ckp_dummy --strict
```
