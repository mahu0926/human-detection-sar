"""Loads every checkpoint listed in models.yaml and runs all panels on one image."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import metrics as M
from .config import Config
from .groundtruth import LabelIndex
from . import sahi as SAHI
from .imaging import Prepared, nms
from .synthetic import SyntheticGate, SyntheticSemanticGate, SyntheticYolo

log = logging.getLogger("demo.registry")


@dataclass
class Slot:
    """One checkpoint file and what became of it."""

    key: str                 # e.g. "baseline", "expert:maritime", "gate"
    path: Path | None
    status: str = "pending"  # loaded | synthetic | error
    message: str = ""
    warning: str = ""        # loaded, but something deserves a look (Gate B's CLIP self-check)
    obj: object = None       # YoloDetector | TerrainGate | Synthetic*
    load_ms: float = 0.0

    def public(self) -> dict:
        return {"key": self.key, "path": str(self.path) if self.path else None,
                "status": self.status, "message": self.message, "warning": self.warning}


class Registry:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.lock = threading.Lock()  # one inference at a time (shared GPU/MPS state)
        self.slots: dict[str, Slot] = {}
        self.device = "cpu"
        self.real_models_loaded = False
        self.labels = LabelIndex(cfg.labels_dirs)
        self._load_all()

    # ------------------------------------------------------------------ load
    def _load_all(self) -> None:
        cfg = self.cfg
        wanted: list[tuple[str, Path | None, str]] = []  # (key, path, kind)
        for m in cfg.models:
            if m.type == "yolo" or (m.type == "sahi" and m.checkpoint):
                wanted.append((m.id, m.checkpoint, "yolo"))
        for terrain, p in cfg.experts.items():
            wanted.append((f"expert:{terrain}", p, "yolo"))
        for terrain, p in cfg.experts_tile.items():
            wanted.append((f"expert_tile:{terrain}", p, "yolo"))
        wanted.append(("gate", cfg.gate.checkpoint, "gate"))
        if cfg.gate_b is not None:
            wanted.append(("gate_b", cfg.gate_b.checkpoint, "gate_b"))

        optional = {m.id for m in cfg.models if m.group == "ablation"}   # missing -> unavailable, not fatal
        optional |= {f"expert_tile:{t}" for t in cfg.experts_tile}
        optional.add("gate_b")                                           # opt-in gate: Gate A is the default
        any_present = any(p is not None and p.exists() for _, p, _ in wanted)
        if any_present:
            from .detectors import pick_device
            self.device = pick_device(cfg.device)
            log.info("device: %s", self.device)
        else:
            self.device = "none (synthetic)"

        cache: dict[Path, object] = {}  # same file used twice -> load once
        synth: dict[Path, object] = {}  # ... and one synthetic stand-in per file name too
        for key, path, kind in wanted:
            slot = Slot(key=key, path=path)
            self.slots[key] = slot
            t0 = time.perf_counter()
            if path is None or not path.exists():
                if not cfg.allow_synthetic and key in optional:
                    slot.status = "absent"
                    slot.message = ("optional checkpoint not found - Gate B is unavailable" if key == "gate_b"
                                    else "optional checkpoint not found - this SAHI panel is unavailable")
                    continue
                if not cfg.allow_synthetic:
                    raise SystemExit(
                        f"[strict mode] checkpoint missing for '{key}': {path}\n"
                        "Put the file there, or run without --strict to use synthetic output."
                    )
                slot.status = "synthetic"
                slot.message = "checkpoint file not found - showing SYNTHETIC output"
                if path is not None and path in synth:
                    slot.obj = synth[path]
                else:
                    slot.obj = self._synthetic(key, kind)
                    if path is not None:
                        synth[path] = slot.obj
                continue
            try:
                if path in cache:
                    slot.obj = cache[path]
                else:
                    slot.obj = self._real(kind, path)
                    cache[path] = slot.obj
                slot.status = "loaded"
                slot.warning = getattr(slot.obj, "warning", None) or ""
            except Exception as e:  # noqa: BLE001
                log.exception("failed to load %s (%s)", key, path)
                slot.status = "error"
                slot.message = f"{type(e).__name__}: {e}"
            slot.load_ms = (time.perf_counter() - t0) * 1000

        self.real_models_loaded = any(s.status == "loaded" for s in self.slots.values())
        self._print_summary()

    def _real(self, kind: str, path: Path):
        from .detectors import TerrainGate, YoloDetector

        c = self.cfg
        if kind == "gate":
            return TerrainGate(path, c.gate.classes, self.device)
        if kind == "gate_b":
            from .detectors import SemanticGate
            return SemanticGate(path, c.gate.classes, self.device, c.gate_b.scale, c.gate_b.clip_weights)
        return YoloDetector(path, self.device, c.half, c.img_size, c.nms_iou, c.yolov5_dir, c.max_det)

    def _synthetic(self, key: str, kind: str):
        classes = self.cfg.gate.classes
        if kind == "gate":
            return SyntheticGate(classes)
        if kind == "gate_b":
            return SyntheticSemanticGate(classes)
        if key.startswith(("expert:", "expert_tile:")):
            terrain = key.split(":", 1)[1]
            # a fake expert is great on its own terrain and poor elsewhere (Table 5)
            return SyntheticYolo(key, {t: (0.80 if t == terrain else 0.03) for t in classes}, classes)
        entry = next(m for m in self.cfg.models if m.id == key)
        return SyntheticYolo(key, entry.benchmark.get("map50", {}), classes)

    def _print_summary(self) -> None:
        print("\n  Checkpoints")
        print("  " + "-" * 70)
        for s in self.slots.values():
            mark = {"loaded": "OK        ", "synthetic": "SYNTHETIC ", "error": "ERROR     ", "absent": "absent    "}[s.status]
            where = str(s.path) if s.path else "-"
            print(f"  {mark} {s.key:<22} {where}")
            if s.status == "error":
                print(f"             -> {s.message}")
        print(f"  device: {self.device}\n")

    # ---------------------------------------------------------------- status
    def status(self) -> dict:
        cfg = self.cfg
        return {
            "device": self.device,
            "slider_min": cfg.slider_min,
            "labels_dirs": [str(d) for d in cfg.labels_dirs],
            "labels_indexed": len(self.labels),
            "allow_synthetic": cfg.allow_synthetic,
            "domains": cfg.domains,
            "gate": {"classes": cfg.gate.classes, "threshold": cfg.gate.threshold, "top2": cfg.gate.top2,
                     "merge_iou": cfg.gate.merge_iou},
            "gate_b": self._gate_b_status(),
            "slots": [s.public() for s in self.slots.values()],
            "models": [
                {"id": m.id, "type": m.type, "name": m.name, "subtitle": m.subtitle, "group": m.group,
                 "benchmark": m.benchmark, "base": m.base, "expert_set": m.expert_set, "expert_mode": m.expert_mode,
                 "status": self._model_status(m)}
                for m in cfg.models
            ],
            "sahi": {"slice_size": cfg.sahi.slice_size, "overlap": cfg.sahi.overlap,
                     "standard_pred": cfg.sahi.standard_pred, "postprocess": cfg.sahi.postprocess,
                     "match_metric": cfg.sahi.match_metric, "match_threshold": cfg.sahi.match_threshold,
                     "tile_nms_iou": cfg.sahi.tile_nms_iou, "tile_max_det": cfg.sahi.tile_max_det},
            "ablation_note": cfg.ablation_note,
            "reported_note": cfg.reported_note,
            # terrains whose MoE + SAHI expert is a different file from the plain MoE's (i.e. tile-trained)
            "tile_trained": [t for t in cfg.gate.classes if t in cfg.experts_tile and cfg.experts_tile[t] != cfg.experts.get(t)],
        }

    def _gate_b_status(self) -> dict:
        slot = self.slots.get("gate_b")
        if slot is None:
            return {"status": "absent", "message": "Gate B is not configured"}
        st = getattr(slot.obj, "state", slot.obj)           # real gate: .state ; synthetic stand-in: itself
        return {"status": slot.status, "message": slot.message, "warning": slot.warning,
                "alpha": getattr(st, "alpha", None), "tau": getattr(st, "tau", None)}

    def _entry(self, mid: str):
        return next(m for m in self.cfg.models if m.id == mid)

    def _slot_keys(self, m) -> list[str]:
        """The checkpoint slots a model needs."""
        if m.type == "sahi" and not m.checkpoint:          # wraps another model: needs what that one needs
            base = self._entry(m.base)
            return self._moe_keys(m.expert_set) if base.type == "moe" else self._slot_keys(base)
        if m.type == "moe":
            return self._moe_keys(m.expert_set)
        return [m.id]

    def _moe_keys(self, expert_set: str) -> list[str]:
        prefix = "expert_tile" if expert_set == "tile" else "expert"
        return ["gate"] + [f"{prefix}:{t}" for t in self.cfg.gate.classes]

    def _keys_for(self, m, route: str | None = None, gate_kind: str = "a") -> list[str]:
        """Slots a model needs for this request.  With a manual MoE route the gate is not used at all,
        so only the chosen terrain's expert matters; otherwise the gate slot is the chosen gate's (A or B)."""
        keys = self._slot_keys(m)
        if "gate" in keys:
            if route:
                keys = [k for k in keys if k != "gate" and k.endswith(f":{route}")]
            elif gate_kind == "b":
                keys = ["gate_b" if k == "gate" else k for k in keys]
        return keys

    def _model_status(self, m, route: str | None = None, gate_kind: str = "a") -> str:
        sts = [self.slots[k].status for k in self._keys_for(m, route, gate_kind)]
        if "error" in sts:
            return "error"
        if "absent" in sts:
            return "absent"
        if "synthetic" in sts:
            return "synthetic"
        return "loaded"

    # ------------------------------------------------------------------- run
    def run(self, prep: Prepared, gt: np.ndarray | None = None, gt_source: str | None = None,
            group: str = "main", only: list[str] | None = None, route: str | None = None,
            gate_kind: str = "a") -> dict:
        """Run the panels of one group: "main" (always shown) or "ablation" (SAHI, on request).

        `route` (a terrain name) skips the gate for the MoE panels: that terrain's expert is used directly.
        `gate_kind` picks the gate that routes them otherwise: "a" (MobileNetV3, the default) or "b" (CLIP).
        """
        cfg = self.cfg
        if route and route not in cfg.gate.classes:
            raise ValueError(f"route must be one of {cfg.gate.classes}")
        if gate_kind not in ("a", "b"):
            raise ValueError("gate_kind must be 'a' or 'b'")
        with self.lock:
            t0 = time.perf_counter()
            if self.real_models_loaded:
                prep.letterbox(cfg.img_size)  # shared pre-processing, timed separately
            pre_ms = (time.perf_counter() - t0) * 1000

            gate = self._run_gate(prep, gate_kind)
            if route:
                self._force_route(gate, route)
            results = []
            for m in cfg.models:
                if m.group != group or (only and m.id not in only):
                    continue
                if m.type == "moe":
                    results.append(self._run_moe(m, prep, gate, gt))
                elif m.type == "sahi":
                    results.append(self._run_sahi(m, prep, gate, gt))
                else:
                    results.append(self._run_yolo(m, prep, gate, gt))

        return {
            "image": {"name": prep.name, "width": prep.width, "height": prep.height},
            "detect_floor": cfg.detect_floor,
            "gt": None if gt is None else {
                "n": int(len(gt)), "source": gt_source,
                "boxes": [[round(float(v), 1) for v in b] for b in gt]},
            "group": group,
            "preprocess_ms": round(pre_ms, 1),
            "device": self.device,
            "gate": gate["public"],
            "results": results,
        }

    # -- gate
    @staticmethod
    def _force_route(gate: dict, route: str) -> None:
        """Manual routing: the MoE panels use `route` and ignore the gate (its probabilities are kept for
        display only, so the page can show what the gate alone would have chosen)."""
        pub = gate["public"]
        pub["gate_choice"] = pub["predicted"]
        gate["manual"] = pub["manual"] = route
        gate["routed"] = pub["routed"] = [route]
        gate["top2"] = pub["top2"] = False
        pub["uncertain"] = False

    def _run_gate(self, prep: Prepared, kind: str = "a") -> dict:
        """Run Gate A or Gate B and turn its answer into a routing decision (shared by every MoE panel).

        Gate A: unsure when max probability < threshold (report: 0.75).
        Gate B: unsure when the probe and the zero-shot vote disagree or the blend is below the checkpoint's tau.
        Either way: top-1 expert, plus the runner-up when unsure and top-2 is on; boxes merged with NMS."""
        key = "gate_b" if kind == "b" else "gate"
        slot = self.slots[key]
        classes = self.cfg.gate.classes
        out = {"ok": False, "probs": None, "ms": 0.0, "kind": kind, "key": key}
        info: dict = {}
        if slot.status not in ("error", "absent"):
            t = time.perf_counter()
            try:
                info = slot.obj.infer(prep)  # type: ignore[union-attr]
                probs = np.asarray(info["probs"], dtype=float)
                out.update(ok=True, probs=probs, ms=(time.perf_counter() - t) * 1000)
            except Exception as e:  # noqa: BLE001
                log.exception("gate %s inference failed", kind.upper())
                slot.message = f"{type(e).__name__}: {e}"
        order = list(np.argsort(-probs)) if out["ok"] else []
        gcfg = self.cfg.gate
        if kind == "b":
            threshold = info.get("tau")
            uncertain = bool(out["ok"] and info.get("unsure"))
        else:
            threshold = gcfg.threshold
            uncertain = bool(out["ok"] and probs[order[0]] < threshold)
        top2 = bool(gcfg.top2 and uncertain)
        routed = [classes[i] for i in (order[:2] if top2 else order[:1])] if out["ok"] else []
        out["order"], out["routed"], out["top2"] = order, routed, top2
        r4 = lambda v: [round(float(x), 4) for x in v]  # noqa: E731
        out["public"] = {
            "kind": kind,
            "status": slot.status,
            "message": slot.message,
            "classes": classes,
            "probs": r4(probs) if out["ok"] else None,
            "predicted": classes[order[0]] if out["ok"] else None,
            "threshold": threshold,
            "uncertain": uncertain,
            "top2": top2,
            "routed": routed,
            "ms": round(out["ms"], 1),
        }
        if kind == "b" and out["ok"]:
            out["public"].update(probe=r4(info["probe"]), zeroshot=r4(info["zeroshot"]),
                                 votes_disagree=bool(info["disagree"]), low_confidence=bool(info["low_confidence"]),
                                 alpha=info.get("alpha"))
        return out

    # -- plain YOLO panels
    def _run_yolo(self, m, prep: Prepared, gate: dict, gt: np.ndarray | None = None) -> dict:
        slot = self.slots[m.id]
        res = self._base_result(m, slot.status, slot.message)
        if slot.status in ("error", "absent"):
            return res
        t = time.perf_counter()
        try:
            dets = self._detect(slot.obj, prep, gate)
        except Exception as e:  # noqa: BLE001
            log.exception("inference failed for %s", m.id)
            res.update(status="error", message=f"{type(e).__name__}: {e}")
            return res
        res["ms"] = round((time.perf_counter() - t) * 1000, 1)
        res["detections"], res["metrics"] = self._fmt(dets, gt)
        return res

    # -- tiled inference (SAHI): a detector run on every tile of the full-resolution image (+ one whole-image pass)
    def _sahi_detect(self, det, prep: Prepared, gate: dict, terrain: str | None = None):
        s = self.cfg.sahi
        if getattr(det, "synthetic", False):                # stand-in: the same fake detector, the real tile grid
            tiles = SAHI.slice_bboxes(prep.height, prep.width, s.slice_size, s.slice_size, s.overlap, s.overlap)
            return self._detect(det, prep, gate, terrain), tiles
        dets, tiles = SAHI.predict(det, prep, self.cfg.detect_floor, s)
        return dets, tiles

    def _run_sahi(self, m, prep: Prepared, gate: dict, gt: np.ndarray | None = None) -> dict:
        route = gate.get("manual")
        status = self._model_status(m, route, gate["kind"])
        msg = "; ".join(f"{k}: {self.slots[k].message}" for k in self._keys_for(m, route, gate["kind"]) if self.slots[k].message)
        res = self._base_result(m, status, msg)
        if status in ("error", "absent"):
            return res
        base = self._entry(m.base) if m.base else None
        t = time.perf_counter()
        try:
            if base is not None and base.type == "moe":
                # same routing as the MoE panel: the gate looks at the whole image, then each routed expert runs as
                # `expert_mode` says: "sahi" = on tiles (+ whole-image pass), "plain" = one pass over the whole image
                # (the team's configs/moe_mixed_sahi.yaml: maritime plain, urban plain, vegetation SAHI)
                if not gate["ok"] and not route:
                    res.update(status="error", message=f"Gate {gate['kind'].upper()} failed: " + self.slots[gate["key"]].message)
                    return res
                prefix = "expert_tile" if m.expert_set == "tile" else "expert"
                parts, tiles, used = [], [], []
                for terrain in gate["routed"]:
                    slot = self.slots[f"{prefix}:{terrain}"]
                    mode = m.expert_mode.get(terrain, "sahi")
                    if mode == "plain":
                        d = self._detect(slot.obj, prep, gate, None)
                    else:
                        d, tiles = self._sahi_detect(slot.obj, prep, gate, None)
                    parts.append(d)
                    used.append({"terrain": terrain, "file": slot.path.name if slot.path else None, "status": slot.status,
                                 "mode": mode})
                dets = parts[0]
                if len(parts) == 2:
                    cat = np.concatenate(parts, 0)
                    keep = nms(cat[:, :4], cat[:, 4], self.cfg.gate.merge_iou) if len(cat) else np.zeros(0, int)
                    dets = cat[keep]
                res["moe"] = {"routed": gate["routed"], "top2": gate["top2"], "manual": route, "gate": gate["kind"],
                              "gate_ms": 0.0 if route else round(gate["ms"], 1),
                              "expert_set": m.expert_set, "experts": used}
            else:
                slot = self.slots[m.id if m.checkpoint else base.id]
                dets, tiles = self._sahi_detect(slot.obj, prep, gate)
        except Exception as e:  # noqa: BLE001
            log.exception("SAHI inference failed for %s", m.id)
            res.update(status="error", message=f"{type(e).__name__}: {e}")
            return res
        s = self.cfg.sahi
        res["ms"] = round((time.perf_counter() - t) * 1000
                          + (gate["ms"] if base is not None and base.type == "moe" and not route else 0), 1)
        res["detections"], res["metrics"] = self._fmt(dets, gt)
        res["sahi"] = {"n_tiles": len(tiles), "tiles": tiles,  # no tiles when every routed expert ran plain "slice_size": s.slice_size, "overlap": s.overlap,
                       "standard_pred": s.standard_pred, "postprocess": s.postprocess}
        return res

    # -- Mixture of experts
    def _run_moe(self, m, prep: Prepared, gate: dict, gt: np.ndarray | None = None) -> dict:
        route = gate.get("manual")
        status = self._model_status(m, route, gate["kind"])
        msg = "; ".join(f"{k}: {self.slots[k].message}" for k in self._keys_for(m, route, gate["kind"])
                        if self.slots[k].status in ("error", "absent"))
        res = self._base_result(m, status, msg)
        if status in ("error", "absent"):                       # e.g. Gate B selected but its checkpoint is not there
            return res
        if not gate["ok"] and not route:
            res.update(status="error", message=f"Gate {gate['kind'].upper()} failed: " + self.slots[gate["key"]].message)
            return res

        t = time.perf_counter()
        parts, expert_ms = [], {}
        try:
            for terrain in gate["routed"]:
                te = time.perf_counter()
                # hint=None: a synthetic stand-in judges the image itself, so a wrong manual choice shows its failure
                parts.append(self._detect(self.slots[f"expert:{terrain}"].obj, prep, gate, None))
                expert_ms[terrain] = round((time.perf_counter() - te) * 1000, 1)
        except Exception as e:  # noqa: BLE001
            log.exception("MoE expert inference failed")
            res.update(status="error", message=f"{type(e).__name__}: {e}")
            return res

        dets = parts[0]
        if len(parts) == 2:  # top-2: merge both experts' boxes with NMS (report: IoU 0.5)
            cat = np.concatenate(parts, 0)
            keep = nms(cat[:, :4], cat[:, 4], self.cfg.gate.merge_iou) if len(cat) else np.zeros(0, int)
            dets = cat[keep]

        gate_ms = 0.0 if route else gate["ms"]                    # a manual route does not run the gate
        res["ms"] = round(gate_ms + (time.perf_counter() - t) * 1000, 1)
        res["detections"], res["metrics"] = self._fmt(dets, gt)
        res["moe"] = {"routed": gate["routed"], "top2": gate["top2"], "manual": route, "gate": gate["kind"],
                      "gate_ms": round(gate_ms, 1), "expert_ms": expert_ms}
        return res

    # -- helpers
    def _detect(self, det, prep: Prepared, gate: dict, terrain_hint: str | None = None) -> np.ndarray:
        if getattr(det, "synthetic", False):
            hint = terrain_hint
            if hint is None and gate["ok"]:
                hint = self.cfg.gate.classes[gate["order"][0]]
            return det.detect(prep, self.cfg.detect_floor, hint)
        return det.detect(prep, self.cfg.detect_floor)

    @staticmethod
    def _base_result(m, status: str, message: str) -> dict:
        return {"id": m.id, "name": m.name, "subtitle": m.subtitle, "type": m.type, "group": m.group,
                "status": status, "synthetic": status == "synthetic", "message": message,
                "ms": None, "detections": []}

    @staticmethod
    def _fmt(dets: np.ndarray, gt: np.ndarray | None = None) -> tuple[list[dict], dict | None]:
        """Detections as JSON, highest score first.  With ground truth, every detection also
        carries `gt`: the index of the person it matched at IoU 0.5 (or -1 = false alarm), and
        the per-image AP values are returned as the second element."""
        if len(dets):
            dets = dets[np.argsort(-dets[:, 4], kind="stable")]
        out = [{"box": [round(float(v), 1) for v in d[:4]], "score": round(float(d[4]), 4)} for d in dets]
        if gt is None:
            return out, None
        ev = M.evaluate(dets[:, :4], gt)
        for item, g, kind in zip(out, ev["gt_idx"], ev["fp_kind"]):
            item["gt"] = int(g)
            if kind:
                item["fp"] = kind
        return out, {"ap50": ev["ap50"], "ap5095": ev["ap5095"]}

    # -- ground truth
    def ground_truth(self, prep: Prepared, attached: str | None = None) -> tuple[np.ndarray | None, str | None]:
        """(boxes in px, where they came from) - an attached label file wins over a file found by name."""
        cls = self.cfg.gt_class_ids
        if attached is not None:
            return M.parse_yolo_labels(attached, prep.width, prep.height, cls), "attached file"
        path = self.labels.find(Path(prep.name).stem)
        if path is None:
            return None, None
        text = path.read_text(errors="ignore")
        try:
            shown = str(path.relative_to(self.cfg.labels_dirs[0].parent)) if self.cfg.labels_dirs else str(path)
        except ValueError:
            shown = str(path)
        return M.parse_yolo_labels(text, prep.width, prep.height, cls), f"found {shown}"
