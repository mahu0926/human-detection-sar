"""FastAPI app: serves the static UI and the /api endpoints."""
from __future__ import annotations

import hashlib
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import ROOT, load_config
from .imaging import decode_image
from .registry import Registry
from .routing import parse_route

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("demo.api")

STATIC = ROOT / "static"
MAX_UPLOAD = 60 * 1024 * 1024  # bytes


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.registry = Registry(load_config())
    yield


app = FastAPI(title="UAV human-detection demo", lifespan=lifespan)


def build_id() -> str:
    """Short hash of everything in static/ - changes whenever the UI files change."""
    h = hashlib.sha1()
    for f in sorted(STATIC.rglob("*")):
        if f.is_file():
            h.update(f.relative_to(STATIC).as_posix().encode())
            h.update(f.read_bytes())
    return h.hexdigest()[:8]


@app.get("/api/status")
def status():
    return {**app.state.registry.status(), "version": __version__, "build": build_id()}


@app.post("/api/detect")
def detect(file: UploadFile = File(...), labels: Optional[UploadFile] = File(None), group: str = Form("main"), only: str = Form(""), route: str = Form("")):
    """Run every model on `file`.  Ground truth (for per-image metrics) is taken from the
    optional `labels` upload (YOLO .txt) or, failing that, a `<image stem>.txt` found under
    the configured label folders."""
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"Image larger than {MAX_UPLOAD // 2**20} MB")
    if not data:
        raise HTTPException(400, "Empty upload")
    try:
        prep = decode_image(data, Path(file.filename or "image").name)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e

    attached = None
    if labels is not None and labels.filename:
        raw = labels.file.read(2_000_001)
        if len(raw) > 2_000_000:
            raise HTTPException(413, "Label file larger than 2 MB")
        attached = raw.decode("utf-8", errors="ignore")

    reg = app.state.registry
    gt, source = reg.ground_truth(prep, attached)
    if group not in ("main", "ablation"):
        raise HTTPException(400, "group must be 'main' or 'ablation'")
    ids = [x.strip() for x in only.split(",") if x.strip()]
    try:
        route, gate_kind = parse_route(route, reg.cfg.gate.classes)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e
    log.info("detect %s | group=%s only=%s route=%s", prep.name, group, ",".join(ids) or "all",
             route or ("gate_b" if gate_kind == "b" else "auto (gate A)"))
    return JSONResponse(reg.run(prep, gt, source, group, ids or None, route or None, gate_kind))


@app.get("/")
def index():
    """The page itself is never cached, and it points at /static files by content hash
    (?v=...), so an updated app.js/style.css can never be shadowed by a stale browser copy."""
    build = build_id()
    html = (STATIC / "index.html").read_text()
    html = html.replace("/static/style.css", f"/static/style.css?v={build}").replace("/static/app.js", f"/static/app.js?v={build}")
    return HTMLResponse(html, headers={"Cache-Control": "no-store"})


class NoCacheStatic(StaticFiles):
    """Browsers must revalidate (ETag -> cheap 304) instead of reusing heuristically-fresh copies."""

    async def get_response(self, path, scope):
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


app.mount("/static", NoCacheStatic(directory=STATIC), name="static")
