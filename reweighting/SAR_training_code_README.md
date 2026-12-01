# YOLOv5 SAR training code

This package contains the two custom launcher scripts used in the project:

- **train_domain_balanced.py** — the final weighted domain-sampling launcher (`--domain-alpha 0.5`) used for the multi-domain model. Place alongside the official YOLOv5 `train.py` (do not replace `train.py`).
- **train_sar.py** — the earlier plain training launcher, used to set up standard multi-domain experiments, without the domain-weighted sampling mechanism.

It does **not** include the original Ultralytics YOLOv5 repository, images, or model weights. Use the exact YOLOv5 Git commit saved in your project's backup, if available.

## Final weighted sampling training command

From the YOLOv5 repository root on the original AWS layout:

```bash
python train_domain_balanced.py \
  --weights runs/train/stage1_visdrone/weights/best.pt \
  --data /home/ubuntu/datasets/sar_person/configs/heridal_sea_ntic.yaml \
  --hyp data/hyps/hyp.scratch-high.yaml \
  --img 640 --batch 32 --epochs 400 --patience 50 \
  --cos-lr --workers 4 --seed 0 --device 0 \
  --domain-alpha 0.5 \
  --name stage2_heridal_sea_ntic_alpha05_gpu
```

## Inference / demo using final weights

No custom inference script was needed: use the YOLOv5 repository's built-in `detect.py`.

```bash
python detect.py \
  --weights /path/to/stage2_heridal_sea_ntic_alpha05_gpu/weights/best.pt \
  --source /path/to/demo_test_images/heridal/images \
  --img 640 --conf-thres 0.25 \
  --project runs/detect --name demo_heridal
```

Repeat for `seadronessee` and `ntic`. The same checkpoint can be tested on all three domains.

## Distinguish model checkpoints

- `stage1_visdrone/weights/best.pt`: VisDrone-pretrained *starting* weights, not the Heridal-only baseline.
- `stage2_heridal_sea_ntic_alpha05_gpu/weights/best.pt`: final weighted multi-domain fine-tuned model.
- Heridal-only baseline requires the separately fine-tuned Heridal-only model checkpoint.

## Files descriptions

| Script | Purpose | When Used |
|---|---|---|
| `prepare_sar_datasets.py` | Convert Heridal, SeaDronesSee, and NTIC into YOLOv5 format and create 70/20/10 splits | Initial dataset preparation |
| `update_heridal_only.py` | Replace Heridal with the updated dataset while preserving SeaDronesSee and NTIC | Dataset update |
| `train_domain_balanced.py` | Apply domain-weighted sampling and fine-tune YOLOv5 | Final training |
| Original YOLOv5 `train.py` | Perform model training using the weighted samples | Called by `train_domain_balanced.py` |


## Training Configuration
| Parameter | Configuration | Description |
|---|---|---|
| Model | YOLOv5 | Object detection architecture |
| Pretrained weights | `stage1_visdrone/weights/best.pt` | VisDrone-pretrained checkpoint |
| Training datasets | Heridal + SeaDronesSee + NTIC | Three search-and-rescue domains |
| Image size | 640 × 640 | Input image resolution |
| Batch size | 32 | Images per batch |
| Epochs | 400 | Maximum training epochs |
| Patience | 50 | Early stopping |
| Hyperparameters | `hyp.scratch-high.yaml` | YOLOv5 hyperparameter configuration |
| Learning rate scheduler | Cosine (`--cos-lr`) | Cosine learning rate schedule |
| Sampling method | Domain-weighted sampling | Sampling with replacement |
| Balancing strength | α = 0.5 | Partial domain balancing |
| Data loader workers | 4 | Parallel data-loading workers |
| Random seed | 0 | Reproducibility |
| GPU | NVIDIA A10G | AWS EC2 g5.2xlarge |
| Validation / test | Original distribution | No reweighting |
| Output | `stage2_heridal_sea_ntic_alpha05_gpu` | Training results and checkpoints |

