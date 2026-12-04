# MoE (top-1) on the shared test sets

Scoring: eval_moe.py's YOLOv5 val.py-style (P/R at max-F1 confidence, 101-point mAP).

| Test set | img | persons | P | R | mAP@50 | mAP@50:95 | sec/img | routed m/u/v |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Heridal_random test | 159 | 288 | 0.803 | 0.781 | 0.801 | 0.369 | 0.1086 | 0/0/159 |
| SeaDronesSee team test | 1047 | 4372 | 0.882 | 0.864 | 0.872 | 0.445 | 0.0998 | 1047/0/0 |
| NITC team test | 182 | 1367 | 0.980 | 0.987 | 0.992 | 0.800 | 0.0582 | 0/182/0 |
| Mean over domains | | | 0.888 | 0.878 | 0.888 | 0.538 | 0.0889 | |

Mis-routed images: 0

Weights:
- gate: /home/ec2-user/project/human-detection-sar/weights/gate_teamsplit.pt
- maritime: /home/ec2-user/project/human-detection-sar/weights/maritime_teamsplit.pt
- urban: /home/ec2-user/project/human-detection-sar/weights/nitc_expert_export/weights/best.pt
- vegetation: /home/ec2-user/project/human-detection-sar/weights/heridal_random_best.pt
