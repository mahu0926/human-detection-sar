# MoE + SAHI (top-1) on the shared test sets

Scoring: eval_moe.py's YOLOv5 val.py-style (P/R at max-F1 confidence, 101-point mAP).

| Test set | img | persons | P | R | mAP@50 | mAP@50:95 | sec/img | routed m/u/v |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Heridal_random test | 159 | 288 | 0.750 | 0.779 | 0.820 | 0.448 | 0.5093 | 0/0/159 |
| SeaDronesSee team test | 1047 | 4372 | 0.882 | 0.864 | 0.872 | 0.445 | 0.1003 | 1047/0/0 |
| NITC team test | 182 | 1367 | 0.980 | 0.987 | 0.992 | 0.800 | 0.0583 | 0/182/0 |
| Mean over domains | | | 0.871 | 0.877 | 0.894 | 0.565 | 0.2226 | |

Mis-routed images: 0

Weights:
- gate: /home/ec2-user/project/human-detection-sar/weights/gate_teamsplit.pt
- maritime: /home/ec2-user/project/human-detection-sar/weights/maritime_teamsplit.pt
- urban: /home/ec2-user/project/human-detection-sar/weights/nitc_expert_export/weights/best.pt
- vegetation: /home/ec2-user/project/human-detection-sar/weights/yolov5s_visdrone_heridal_tiles.pt (SAHI slice 640, overlap 0.2, conf 0.001, image_size 640)
