# SAR person detection — data preparation and YOLOv5 domain-balanced training

This repository reproduces our **VisDrone-pretrained → Heridal + SeaDronesSee + NTIC** fine-tuning experiment on YOLOv5, with **domain-balanced sampling** (alpha = 0.5).

## Folder structure

```text
reweighting/
├── README.md
├── data_prep/
│   ├── prepare_sar_datasets.py
│   └── update_heridal_only.py
└── training/
    ├── train_domain_balanced.py  # FINAL weighted experiment
    └── train_sar.py              # standard, unweighted launcher
```

**These four files are supporting scripts, not the YOLOv5 repository or the datasets.** Obtain the official YOLOv5 source code separately and use the same Git commit as the original experiment when possible. You also need the **VisDrone stage-1 `best.pt`** checkpoint and a prepared `sar_person` dataset. Never overwrite the official `yolov5/train.py`.

## What the scripts do

| Script | Role | Required to rerun the completed weighted experiment? |
| --- | --- | --- |
| `data_prep/prepare_sar_datasets.py` | Convert Heridal, SeaDronesSee and NTIC into single-class YOLOv5 datasets; perform 70/20/10 image splits. | **No**, if the prepared `sar_person` folder is already available. |
| `data_prep/update_heridal_only.py` | Update the Heridal portion from a newer Heridal export without rebuilding SeaDronesSee/NTIC. | **No**, unless Heridal changes. |
| `training/train_sar.py` | Validate the prepared directories, generate AWS-absolute YAML configurations and optionally run **unweighted** YOLOv5 training. | **Run once with `--dry-run`** to validate paths and generate YAMLs. |
| `training/train_domain_balanced.py` | Call YOLOv5's original `train.py`, replacing class-weighted image sampling with **domain-weighted sampling** each epoch. | **Yes**, for the weighted experiment. |

**Important:** Weighting is applied **during training**. It does not create a smaller/rebalanced set of image files and does not alter the validation or test splits.

## A. If the dataset was already prepared (recommended)

You should receive a compressed dataset, e.g. `sar_person_ready.tar.gz`, whose content has the following layout:

```text
sar_person/
├── images/
│   ├── heridal/{train,val,test}/
│   ├── seadronessee/{train,val,test}/
│   └── ntic/{train,val,test}/
├── labels/
│   ├── heridal/{train,val,test}/
│   ├── seadronessee/{train,val,test}/
│   └── ntic/{train,val,test}/
└── configs/
```

All training labels are YOLO `class x_center y_center width height`, normalized to [0,1], with **class 0 = person**. The **updated** Heridal data should be under `images/heridal` and `labels/heridal`; if your prepared dataset contains `heridal_updated`, rename both source directories consistently **before transferring**. The validation and test splits must remain identical across compared experiments.

On a **Mac/local terminal** (replace paths and IP with your own):

```bash
# Run from the parent folder containing sar_person/ if you need to create the archive:
tar --exclude='sar_person/_working' -czf sar_person_ready.tar.gz sar_person

# Copy this project's folder and your prepared dataset to AWS:
scp -i /PATH/TO/key.pem -r reweighting ubuntu@EC2_PUBLIC_IP:/home/ubuntu/
scp -i /PATH/TO/key.pem sar_person_ready.tar.gz ubuntu@EC2_PUBLIC_IP:/home/ubuntu/
# Transfer your VisDrone stage-1 pretrained weights (NOT the stage-2 Heridal baseline):
scp -i /PATH/TO/key.pem /PATH/TO/VISDRONE_STAGE1/best.pt \
  ubuntu@EC2_PUBLIC_IP:/home/ubuntu/visdrone_best.pt
```

On **EC2**:

```bash
mkdir -p /home/ubuntu/datasets
# Produces /home/ubuntu/datasets/sar_person/
tar -xzf /home/ubuntu/sar_person_ready.tar.gz -C /home/ubuntu/datasets
```

**If you already have this dataset on AWS, skip Section B and the upload/extraction above.**

## B. Only if rebuilding or updating data locally

Run these commands on your local machine, where you have source ZIPs/NDJSON and image files. This is not a required AWS training step.

For a fresh prepare (example paths):

```bash
python -m pip install pyyaml
python reweighting/data_prep/prepare_sar_datasets.py \
  --heridal /PATH/TO/heridal.zip \
  --sea /PATH/TO/seadronessee.ndjson \
  --ntic /PATH/TO/NTIC.zip \
  --output /PATH/TO/datasets \
  --seed 0
```

This creates `/PATH/TO/datasets/sar_person/`. The NDJSON alone may reference remote images; if its URLs have expired, reuse local Sea images via `--sea-images-dir /PATH/TO/SEA_IMAGES` or obtain a new authorized export. For reproducibility, use the same original source data/split membership used for the reported experiment; regenerating random splits can change test membership.

If **only Heridal** changes, do not rerun all preparation. Use the update helper (with the **actual** updated Heridal YAML and image files):

```bash
python reweighting/data_prep/update_heridal_only.py \
  --dataset-root /PATH/TO/datasets/sar_person \
  --new-heridal-yaml /PATH/TO/new_heridal/data.yaml \
  --dry-run
# Review the preview, then rerun without --dry-run to apply.
```

The helper writes an updated Heridal directory (`heridal_updated`) and changes split manifests. When sharing the final directory-style dataset used in Section A, ensure the **intended updated Heridal** is under `heridal` in both `images/` and `labels/`, and regenerate YAMLs in Section D. Do not accidentally train on both the original and updated copies or change the held-out test examples.

## C. Set up YOLOv5 and CUDA on AWS EC2

Use an AWS GPU EC2 instance (our completed run used **g5.2xlarge with one NVIDIA A10G**). Allow SSH TCP 22 from your IP only. The documented run used a compatible NVIDIA driver and **PyTorch 2.5.1 with CUDA 12.4**; a later PyTorch CUDA 13 build failed to initialize on that driver.

```bash
# On EC2, after successful SSH login:
nvidia-smi
sudo apt-get update
sudo apt-get install -y git tmux unzip

source /opt/conda/etc/profile.d/conda.sh
conda create -p /home/ubuntu/yolo-cu124 python=3.10 -y
conda activate /home/ubuntu/yolo-cu124

python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu124

cd /home/ubuntu
git clone https://github.com/ultralytics/yolov5.git
cd /home/ubuntu/yolov5
# Recommended for reproducibility: use the exact commit recorded in yolov5_commit.txt
# git checkout YOUR_ORIGINAL_COMMIT

cat > /home/ubuntu/yolo-pins.txt <<'PINS'
torch==2.5.1
torchvision==0.20.1
numpy==1.26.4
opencv-python==4.10.0.84
PINS
python -m pip install -r requirements.txt -c /home/ubuntu/yolo-pins.txt

python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); assert torch.cuda.is_available(), 'CUDA unavailable'"
```

If the machine has a different NVIDIA driver, choose a PyTorch CUDA build supported by that driver instead; **verify `torch.cuda.is_available()` is True before paying for a long training run**. Do not let later dependency installation silently replace the pinned CUDA build.

## D. Put the stage-1 checkpoint and scripts in the expected locations

```bash
cd /home/ubuntu/yolov5
mkdir -p runs/train/stage1_visdrone/weights
cp /home/ubuntu/visdrone_best.pt runs/train/stage1_visdrone/weights/best.pt

# Both launchers live beside the UNMODIFIED official YOLOv5 train.py:
cp /home/ubuntu/reweighting/training/train_sar.py .
cp /home/ubuntu/reweighting/training/train_domain_balanced.py .

# Validate all datasets and write AWS-compatible YAMLs:
python train_sar.py --experiment heridal_sea_ntic --dry-run
# Optional: also generate the two-domain YAML:
python train_sar.py --experiment heridal_sea --dry-run
```

Expected YAML for the three-domain experiment:

```yaml
path: /home/ubuntu/datasets/sar_person
train:
  - images/heridal/train
  - images/seadronessee/train
  - images/ntic/train
val:
  - images/heridal/val
  - images/seadronessee/val
  - images/ntic/val
test:
  - images/heridal/test
  - images/seadronessee/test
  - images/ntic/test
nc: 1
names: [person]
```

The generated file is `/home/ubuntu/datasets/sar_person/configs/heridal_sea_ntic.yaml`. If `train_sar.py` reports missing `images/heridal`, check the `heridal_updated` naming from Section A. The `--dry-run` here checks files and does **not** start training.

## E. Inspect sampling shares and start the weighted training

```bash
cd /home/ubuntu/yolov5
source /opt/conda/etc/profile.d/conda.sh
conda activate /home/ubuntu/yolo-cu124

python train_domain_balanced.py \
  --data /home/ubuntu/datasets/sar_person/configs/heridal_sea_ntic.yaml \
  --domain-alpha 0.5 \
  --dry-run
```

For the completed experiment's original training counts (Heridal 1,105; NTIC 1,277; SeaDronesSee 7,334), expected sampling shares were approximately **21.50%, 23.11%, and 55.39%**. One epoch draws 9,716 training image indices with replacement. If your numbers differ substantially, verify the prepared dataset and split membership first.

Start a persistent terminal session:

```bash
tmux new -s sar_weighted
```

**Inside tmux**:

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate /home/ubuntu/yolo-cu124
cd /home/ubuntu/yolov5

python train_domain_balanced.py \
  --weights runs/train/stage1_visdrone/weights/best.pt \
  --data /home/ubuntu/datasets/sar_person/configs/heridal_sea_ntic.yaml \
  --hyp data/hyps/hyp.scratch-high.yaml \
  --img 640 --batch 32 --epochs 400 --patience 50 \
  --cos-lr --workers 4 --seed 0 --device 0 \
  --domain-alpha 0.5 \
  --name stage2_heridal_sea_ntic_alpha05_gpu
```

Detach with **Ctrl+B**, release, then **D** (not Command+D on macOS). Training continues while SSH disconnects, but **not** if you stop/terminate EC2. From a separate SSH window, check `nvidia-smi` or `watch -n 2 nvidia-smi`.

**How weighting works:** The wrapper computes `w_i = (N_domain(i))^(-alpha)`, patches YOLOv5's image-selection callback at runtime, and draws image indices with replacement at each epoch. It does **not** modify YOLOv5 `train.py` or the YOLO loss. It is designed for **one GPU** on compatible YOLOv5 versions, not distributed multi-GPU training. Do not also specify YOLOv5's `--image-weights` or `--resume` when using this particular wrapper.

If you want **ordinary unweighted** training, use `python train_sar.py --experiment heridal_sea_ntic` or official `python train.py ...`; that does not apply domain balancing.

## F. Results, test evaluation, and backup

Trained model output should appear under:

```text
/home/ubuntu/yolov5/runs/train/stage2_heridal_sea_ntic_alpha05_gpu/
├── weights/best.pt  # best validation-selected checkpoint
├── weights/last.pt
├── results.csv      # per-epoch VALIDATION metrics + loss
└── ...               # training plots, hyperparameter files
```

For paper-quality **test** metrics, use the final `best.pt` and evaluate each domain separately, **without resampling test images**:

```bash
cd /home/ubuntu/yolov5
WEIGHTS=runs/train/stage2_heridal_sea_ntic_alpha05_gpu/weights/best.pt
for domain in heridal seadronessee ntic; do
  python val.py --weights "$WEIGHTS" \
    --data "/home/ubuntu/datasets/sar_person/configs/${domain}.yaml" \
    --task test --img 640 --device 0 \
    --name "final_weighted_${domain}" \
    2>&1 | tee "final_weighted_${domain}.log"
done
```

The per-domain test metrics are in those logs and their `runs/val/` folders; `results.csv` contains validation metrics, **not final test mAP**. Select checkpoints using validation, not test performance. Ensure per-domain YAMLs point to the same held-out test splits used by comparison models.

Before deleting EC2, download **both checkpoints, all training results, test plots/logs, YAML configs, and this code**. Example backup:

```bash
cd /home/ubuntu/yolov5
python -m pip freeze > requirements_installed.txt
git rev-parse HEAD > yolov5_commit.txt
tar -czf /home/ubuntu/sar_weighted_final_backup.tar.gz \
  runs/train/stage2_heridal_sea_ntic_alpha05_gpu \
  runs/train/stage1_visdrone/weights/best.pt \
  runs/val \
  final_weighted_*.log \
  train_domain_balanced.py train_sar.py \
  requirements_installed.txt yolov5_commit.txt \
  -C /home/ubuntu/datasets/sar_person configs
```

Download on your **Mac**:

```bash
scp -i /PATH/TO/key.pem \
  ubuntu@EC2_PUBLIC_IP:/home/ubuntu/sar_weighted_final_backup.tar.gz .
tar -tzf sar_weighted_final_backup.tar.gz | grep -E 'best\.pt|results\.csv|final_weighted_'
```

**Important:** Confirm the archive contains the expected weights and test files before terminating the instance. Use the original VisDrone stage-1 checkpoint as a pretraining starting point; it is **not** the Heridal-only baseline checkpoint.
