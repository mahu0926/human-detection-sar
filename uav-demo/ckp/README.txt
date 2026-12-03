Put the trained checkpoints in this folder. File names are set in ../models.yaml.

  baseline.pt                  YOLOv5s  VisDrone -> Heridal              (report 3.2)
  multidomain_downsampled.pt   YOLOv5s  multi-domain, downsampled        (report 3.3)
  multidomain_weighted.pt      YOLOv5s  multi-domain, weighted sampling  (report 3.3)
  expert_maritime.pt           YOLOv5s  MoE expert, SeaDronesSee         (report 3.4)
  expert_urban.pt              YOLOv5s  MoE expert, NITC Person Rescue   (report 3.4)
  expert_vegetation.pt         YOLOv5s  MoE expert, Heridal              (report 3.4)
  expert_maritime_tile.pt      OPTIONAL - tile-trained experts, only for the SAHI ablation ("Mixture of Experts + SAHI"):
  expert_urban_tile.pt           the gate routes as usual, then that terrain's tile-trained expert runs on the tiles.
  expert_vegetation_tile.pt      expert_vegetation_tile.pt is the team repo's yolov5s_visdrone_heridal_tiles.pt (rename it);
                                 it is also the "Tile-trained + SAHI" panel (report section 5).
                                 The "Baseline + SAHI" / multi-domain + SAHI panels reuse their partner's weights.
  gate.pt                      MobileNetV3-Large terrain gate (3 classes: maritime, urban, vegetation)

YOLOv5 files: the usual best.pt / last.pt written by YOLOv5's train.py - just rename.
gate.pt: a torch state_dict (optionally wrapped in {"model_state_dict": ...} or
         {"state_dict": ...}) of torchvision mobilenet_v3_large whose classifier[3]
         is Linear(1280, 3); a fully pickled nn.Module also works.

Any file that is missing is replaced by clearly-labelled SYNTHETIC output
(unless you start with --strict). Files may also live elsewhere: run with
  python run.py --ckp-dir /path/to/folder
which looks for the same file names there.
