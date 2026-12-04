Put the trained checkpoints in this folder. File names are set in ../models.yaml.

  baseline.pt                  YOLOv5s  VisDrone -> Heridal              (report 3.2)
  multidomain_downsampled.pt   YOLOv5s  multi-domain, downsampled        (report 3.3)
  multidomain_weighted.pt      YOLOv5s  multi-domain, weighted sampling  (report 3.3)
  expert_maritime.pt           YOLOv5s  MoE expert, SeaDronesSee         (report 3.4)
  expert_urban.pt              YOLOv5s  MoE expert, NITC Person Rescue   (report 3.4)
  expert_vegetation.pt         YOLOv5s  MoE expert, Heridal              (report 3.4)
  expert_vegetation_tile.pt    OPTIONAL - the tile-trained Heridal model, only for the SAHI ablation ("Mixture of Experts + SAHI"):
                                 the gate routes as usual, then the routed expert runs on the tiles.  This file is the vegetation
                                 expert there; it is the team repo's yolov5s_visdrone_heridal_tiles.pt (rename it) and the
                                 report's tile-trained baseline (section 5).  MoE + SAHI uses expert_maritime.pt and
                                 expert_urban.pt (the same files as the plain MoE) for the other two terrains.
                                 The "Baseline + SAHI" / multi-domain + SAHI panels reuse their partner's weights.
  gate.pt                      Gate A (default): MobileNetV3-Large terrain gate (3 classes: maritime, urban, vegetation)
  semantic_gate.pt             OPTIONAL - Gate B: the team repo's weights/semantic_gate.pt (15 KB; a linear probe + text
                               embeddings on top of frozen CLIP ViT-B/32).  Needs  pip install open_clip_torch  and, the first
                               time, internet to fetch the CLIP weights (~350 MB, cached afterwards; or set gate_b.clip_weights
                               in models.yaml for an offline copy).  Selected with Routing -> Gate B in the page.

YOLOv5 files: the usual best.pt / last.pt written by YOLOv5's train.py - just rename.
gate.pt: a torch state_dict (optionally wrapped in {"model_state_dict": ...} or
         {"state_dict": ...}) of torchvision mobilenet_v3_large whose classifier[3]
         is Linear(1280, 3); a fully pickled nn.Module also works.

To check that these are the team repo's files (byte-identical), run from the demo folder:
  shasum -a 256 -c ckp/EXPECTED_SHA256.txt
(the repo file behind each name is listed in the README, section 2).

Any file that is missing is replaced by clearly-labelled SYNTHETIC output
(unless you start with --strict). Files may also live elsewhere: run with
  python run.py --ckp-dir /path/to/folder
which looks for the same file names there.
