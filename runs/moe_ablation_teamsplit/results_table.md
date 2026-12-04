| Test set | Model | Precision | Recall | mAP@50 | mAP@50:95 |
|---|---|---|---|---|---|
| Heridal (vegetation)<br>159 img, 288 persons | All 3 experts + NMS | 0.782 | 0.670 | 0.712 | 0.329 |
|  | MoE (ours) | **0.803** | **0.781** | **0.801** | **0.369** |
| SeaDronesSee (maritime)<br>1,047 img, 4,372 persons | All 3 experts + NMS | 0.686 | 0.792 | 0.687 | 0.330 |
|  | MoE (ours) | **0.882** | **0.864** | **0.872** | **0.445** |
| NTIC (urban)<br>182 img, 1,367 persons | All 3 experts + NMS | 0.969 | 0.956 | 0.983 | 0.777 |
|  | MoE (ours) | **0.980** | **0.987** | **0.992** | **0.800** |
| Mean over domains | All 3 experts + NMS | | | 0.794 | 0.479 |
|  | MoE (ours) | | | **0.888** | **0.538** |
