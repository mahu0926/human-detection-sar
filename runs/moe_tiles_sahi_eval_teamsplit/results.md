# MoE (top-1) on the shared test sets: maritime sahi, urban sahi, vegetation sahi

Scoring: eval_moe.py's YOLOv5 val.py-style (P/R at max-F1 confidence, 101-point mAP). TP/FP/FN at score >= 0.25, IoU >= 0.5.

| Test set | img | persons | P | R | mAP@50 | mAP@50:95 | sec/img | TP | FP | FN | routed m/u/v |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Heridal_random test | 159 | 288 | 0.750 | 0.779 | 0.820 | 0.448 | 0.5488 | 259 | 419 | 29 | 0/0/159 |
| SeaDronesSee team test | 1047 | 4372 | 0.822 | 0.862 | 0.837 | 0.407 | 0.3891 | 3943 | 2703 | 429 | 1047/0/0 |
| NITC team test | 182 | 1367 | 0.883 | 0.951 | 0.967 | 0.735 | 0.1418 | 1355 | 674 | 12 | 0/182/0 |
| Mean over domains (counts: total) | | | 0.818 | 0.864 | 0.875 | 0.530 | 0.3599 | 5557 | 3796 | 470 | |

Mis-routed images: 0

Weights:
- gate: /home/ec2-user/project/human-detection-sar/weights/gate_teamsplit.pt
- maritime: /home/ec2-user/project/human-detection-sar/weights/yolov5s_maritime_tiles.pt (SAHI slice 640, overlap 0.2, conf 0.001, image_size 640)
- urban: /home/ec2-user/project/human-detection-sar/weights/yolov5s_nitc_tiles.pt (SAHI slice 640, overlap 0.2, conf 0.001, image_size 640)
- vegetation: /home/ec2-user/project/human-detection-sar/weights/yolov5s_visdrone_heridal_tiles.pt (SAHI slice 640, overlap 0.2, conf 0.001, image_size 640)
