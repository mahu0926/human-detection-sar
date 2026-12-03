# Cross-environment human detection: comparison demo

Upload one aerial image and see every checkpoint from the mid-semester report side by side: the baseline,
both multi-domain models and the terrain-gated Mixture of Experts (MoE), optionally with SAHI tiled inference.
Everything runs locally in your browser; the models run in a small Python server.

## What you need

- macOS (Apple silicon) or Linux. Not tested on Windows.
- Python 3.10–3.12 and `git`.
- Internet for the first setup (it installs PyTorch and clones the YOLOv5 source), and a few GB of disk.
- The checkpoints, in `ckp/` (see "Checkpoints").

## Quick start

```bash
git clone https://github.com/mahu0926/human-detection-sar.git
cd human-detection-sar
git checkout submission/demo
cd demo
```

```bash
./setup.sh        # one time: virtualenv + dependencies + YOLOv5 source (a few minutes)
./run.sh          # starts the server and opens http://127.0.0.1:8000
```

To pick a Python: `PYTHON=python3.11 ./setup.sh`. To preview the UI without PyTorch: `./setup.sh --lite`.

## How to tell it is working

| You should see | Meaning |
|---|---|
| Chip **Device: mps** (Mac), **cuda** (NVIDIA) or **cpu** | where the models run |
| Chip **11/11 checkpoints loaded** | every file in `ckp/` was found and loaded |
| Footer **Demo build vN** | the version of the demo code you are running |
| A yellow **"Synthetic preview"** banner and **SYNTHETIC** badges | **some checkpoints are missing: those panels show generated boxes, not model results.** Fix `ckp/` |

For the real demo start with `./run.sh --strict`: it refuses to start unless every required checkpoint is present.

## Checkpoints (`ckp/`)

| File | What it is | Needed |
|---|---|---|
| `baseline.pt` | YOLOv5s, VisDrone → Heridal | required |
| `multidomain_downsampled.pt`, `multidomain_weighted.pt` | multi-domain fine-tuned YOLOv5s | required |
| `expert_maritime.pt`, `expert_urban.pt`, `expert_vegetation.pt` | MoE experts | required |
| `gate.pt` | MobileNetV3-Large terrain gate (maritime / urban / vegetation) | required |
| `expert_maritime_tile.pt`, `expert_urban_tile.pt`, `expert_vegetation_tile.pt` | tile-trained experts | optional: only for the SAHI section. `expert_vegetation_tile.pt` is also the "Tile-trained + SAHI" model |

Names and paths are set in `models.yaml`; to read them from another folder use `./run.sh --ckp-dir /path/to/folder`.
If you rebuild `ckp/` from the repo's `weights/`, the likely mapping is `gate_best.pt` → `gate.pt`,
`nitc_expert_export/weights/best.pt` → `expert_urban.pt`, `yolov5s_visdrone_heridal_tiles.pt` → `expert_vegetation_tile.pt`,
and `multidomain_*.pt` unchanged. Ask the team which file is the maritime expert (`best_seabornsee.pt` or
`maritime_teamsplit.pt`) and whether `heridal_random_best.pt` is byte-identical to `baseline.pt`
(`shasum -a 256 file1 file2`).

## Test images and labels

`demo_images/` is empty on purpose (images are not stored in git). Copy test images into it, or just use the upload button.

- **With labels:** put the YOLO label `.txt` files anywhere under `demo_images/` (or the dataset's `images/` + `labels/`
  folders as they are). Uploading `abc.jpg` finds `abc.txt` by name and the page then scores each model on that image.
  Use **test-split** images only.
- **Without labels** (e.g. an image found online): works as is. Detections are drawn as blue boxes and the table shows
  detection counts, mean confidence and inference time.

## Using the demo

1. Upload an image (or drop / paste it). All panels run on the same image.
2. **Confidence** slider, **Show scores**, scroll to zoom and drag to pan (all panels move together), **2 × 2 / 1 × 4** layout.
3. **SAHI ablation** adds a SAHI version beside each model, plus the tile-trained model. It takes a few seconds per panel.
4. **Routing** (in the MoE panel): *Gate (auto)*, or pick Maritime / Urban / Vegetation to skip the gate and use that
   expert. It drives both the MoE and MoE + SAHI panels.
5. **Export PNG** saves the side-by-side comparison and the table.

Details on metrics, SAHI settings and the image picker: [DETAILS.md](DETAILS.md).

## Updating

```bash
git pull
./run.sh
```

Check the footer's build number. If the page looks old, restart `./run.sh` and reload.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Yellow "Synthetic preview" banner | a checkpoint is missing in `ckp/` (see the table above and the page's *Checkpoint status*) |
| A panel shows **ERROR** | the file exists but did not load: the message under *Checkpoint status* says why |
| `No module named 'models'` / `Can't get attribute 'DetectionModel'` | the YOLOv5 version differs from training: `YOLOV5_REF=<commit> ./setup.sh`. The training log shows `v7.0-561-gaf08ba15` (not verified with this demo) |
| MPS error or odd results on a Mac | `./run.sh --device cpu` |
| Port already in use | `./run.sh --port 8001` |

## Running on a remote GPU machine (optional)

```bash
./run.sh --no-browser            # on the remote machine
ssh -L 8000:localhost:8000 user@host    # on your laptop, then open http://localhost:8000
```

The server has no authentication, so use the tunnel rather than opening its port to the network.

## Tests

```bash
source .venv/bin/activate
python -m unittest discover -s tests
```

## Layout

`models.yaml` (models, labels, settings) · `run.py` / `run.sh` / `setup.sh` · `server/` (backend) · `static/` (page) ·
`ckp/` (checkpoints) · `demo_images/` (your test images) · `scripts/` (image picker, dummy checkpoints) · `tests/`.