"""Loads models.yaml and resolves checkpoint paths."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .sahi import SahiSettings

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path(os.environ.get("DEMO_CONFIG", ROOT / "models.yaml"))


def _env_flag(name: str) -> bool | None:
    v = os.environ.get(name)
    if v is None:
        return None
    return v.strip().lower() not in ("0", "false", "no", "off", "")


def resolve_ckpt(p: str | None) -> Path | None:
    """Resolve a checkpoint path from the config.

    If CKP_DIR is set, only the *file name* is used and looked up in that dir.
    """
    if not p:
        return None
    ckp_dir = os.environ.get("CKP_DIR")
    if ckp_dir:
        return (Path(ckp_dir).expanduser() / Path(p).name).resolve()
    path = Path(p).expanduser()
    return path if path.is_absolute() else (ROOT / path).resolve()


@dataclass
class ModelEntry:
    id: str
    type: str  # "yolo" | "moe"
    name: str
    subtitle: str
    checkpoint: Path | None
    benchmark: dict[str, dict[str, float]] = field(default_factory=dict)
    group: str = "main"          # "main" panels always run; "ablation" panels run on request (SAHI)
    base: str | None = None      # SAHI panels: id of the model whose detector runs on the tiles
    expert_set: str = "standard" # SAHI panel wrapping the MoE: "standard" experts or the "tile"-trained ones
    expert_mode: dict[str, str] = field(default_factory=dict)  # MoE + SAHI: terrain -> "plain" | "sahi" (missing = sahi)


@dataclass
class GateConfig:
    checkpoint: Path
    classes: list[str]
    threshold: float
    top2: bool
    merge_iou: float


@dataclass
class GateBConfig:
    """Gate B: frozen CLIP image encoder + the team's trained probe / text prompts (repo: --gate semantic)."""
    checkpoint: Path
    clip_weights: Path | None = None   # optional local copy of the CLIP weights (otherwise downloaded once, then cached)
    scale: float = 100.0               # CLIP logit scale of the zero-shot vote (the repo's default)


@dataclass
class Config:
    device: str
    half: bool
    img_size: int
    nms_iou: float
    detect_floor: float      # models return every box >= this (0.001 = the report's evaluation protocol)
    slider_min: float        # lowest value the UI confidence slider offers
    max_det: int             # max boxes per image per model (val.py default 300)
    allow_synthetic: bool
    yolov5_dir: Path
    gate: GateConfig
    experts: dict[str, Path]
    domains: dict[str, str]
    models: list[ModelEntry]
    sahi: SahiSettings = field(default_factory=SahiSettings)
    gate_b: GateBConfig | None = None
    experts_tile: dict[str, Path] = field(default_factory=dict)   # tile-trained experts (MoE + SAHI)
    ablation_note: str = ""
    reported_note: str = ""       # provenance of the 'Reported' rows, shown under the comparison table
    labels_dirs: list[Path] = field(default_factory=list)   # searched (recursively) for <image stem>.txt
    gt_class_ids: set[int] | None = None                     # None: every label line is a person


def load_config(path: Path = CONFIG_PATH) -> Config:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text())

    allow = bool(raw.get("allow_synthetic", True))
    env_allow = _env_flag("ALLOW_SYNTHETIC")
    if env_allow is not None:
        allow = env_allow

    yolov5_dir = Path(os.environ.get("YOLOV5_DIR") or raw.get("yolov5_dir", "third_party/yolov5")).expanduser()
    if not yolov5_dir.is_absolute():
        yolov5_dir = (ROOT / yolov5_dir).resolve()

    g = raw["gate"]
    gate = GateConfig(
        checkpoint=resolve_ckpt(g["checkpoint"]),  # type: ignore[arg-type]
        classes=list(g["classes"]),
        threshold=float(g.get("threshold", 0.75)),
        top2=bool(g.get("top2", True)),
        merge_iou=float(g.get("merge_iou", 0.5)),
    )

    gb = raw.get("gate_b") or {}
    gate_b = GateBConfig(
        checkpoint=resolve_ckpt(gb.get("checkpoint", "ckp/semantic_gate.pt")),  # type: ignore[arg-type]
        clip_weights=(Path(gb["clip_weights"]).expanduser() if gb.get("clip_weights") else None),
        scale=float(gb.get("scale", 100.0)),
    )

    experts = {k: resolve_ckpt(v) for k, v in raw["experts"].items()}
    missing_experts = [c for c in gate.classes if c not in experts]
    if missing_experts:
        raise ValueError(f"models.yaml: gate class(es) {missing_experts} have no entry under 'experts'")

    models = [
        ModelEntry(
            id=m["id"],
            type=m.get("type", "yolo"),
            name=m["name"],
            subtitle=m.get("subtitle", ""),
            checkpoint=resolve_ckpt(m.get("checkpoint")),
            benchmark=m.get("benchmark", {}),
            group=m.get("group", "main"),
            base=m.get("base"),
            expert_set=m.get("expert_set", "standard"),
            expert_mode={str(k): str(v) for k, v in (m.get("expert_mode") or {}).items()},
        )
        for m in raw["models"]
    ]
    # Older models.yaml files: a SAHI entry that points at the same checkpoint file as a main model
    # is that model's SAHI panel.
    by_ckpt = {str(m.checkpoint): m.id for m in models if m.type == "yolo" and m.checkpoint}
    for m in models:
        if m.type == "sahi" and not m.base and m.checkpoint and str(m.checkpoint) in by_ckpt:
            m.base = by_ckpt[str(m.checkpoint)]
            m.checkpoint = None
    experts_tile = {k: resolve_ckpt(v) for k, v in (raw.get("experts_tile") or {}).items()}
    for m in models:
        if m.expert_set not in ("standard", "tile"):
            raise ValueError(f"models.yaml: '{m.id}' expert_set must be 'standard' or 'tile'")
        if m.expert_set == "tile":
            lacking = [c for c in gate.classes if c not in experts_tile]
            if lacking:
                raise ValueError(f"models.yaml: '{m.id}' uses expert_set 'tile' but experts_tile has no entry for {lacking}")
    for m in models:
        bad = {k: v for k, v in m.expert_mode.items() if v not in ("plain", "sahi")}
        unknown = [k for k in m.expert_mode if k not in gate.classes]
        if bad:
            raise ValueError(f"models.yaml: '{m.id}' expert_mode values must be 'plain' or 'sahi': {bad}")
        if unknown:
            raise ValueError(f"models.yaml: '{m.id}' expert_mode names terrain(s) {unknown} that are not gate classes {gate.classes}")
    ids = {m.id for m in models}
    for m in models:
        if m.base and m.base not in ids:
            raise ValueError(f"models.yaml: '{m.id}' has base '{m.base}', which is not a model id")

    # Label folders: env LABELS_DIRS (os.pathsep separated) > yaml `labels_dirs` > demo_images/
    env_dirs = os.environ.get("LABELS_DIRS")
    dirs_raw = env_dirs.split(os.pathsep) if env_dirs else raw.get("labels_dirs", ["demo_images"])
    labels_dirs = []
    for d in dirs_raw:
        p = Path(d).expanduser()
        labels_dirs.append(p if p.is_absolute() else (ROOT / p).resolve())

    cls_ids = raw.get("gt_class_ids")

    return Config(
        device=str(os.environ.get("DEVICE") or raw.get("device", "auto")),
        half=bool(raw.get("half", False)),
        img_size=int(raw.get("img_size", 640)),
        nms_iou=float(raw.get("nms_iou", 0.6)),
        # `conf_floor` is the old name of slider_min; older models.yaml files keep working.
        detect_floor=float(os.environ.get("DETECT_FLOOR") or raw.get("detect_floor", 0.001)),
        slider_min=float(raw.get("slider_min", raw.get("conf_floor", 0.05))),
        max_det=int(raw.get("max_det", 300)),
        allow_synthetic=allow,
        yolov5_dir=yolov5_dir,
        gate=gate,
        gate_b=gate_b,
        experts=experts,  # type: ignore[arg-type]
        experts_tile=experts_tile,  # type: ignore[arg-type]
        domains=dict(raw.get("domains", {})),
        models=models,
        sahi=SahiSettings(**{k: v for k, v in (raw.get("sahi") or {}).items() if k in SahiSettings.__dataclass_fields__}),
        ablation_note=str(raw.get("ablation_note", "")),
        reported_note=str(raw.get("reported_note", "")),
        labels_dirs=labels_dirs,
        gt_class_ids={int(c) for c in cls_ids} if cls_ids else None,
    )
