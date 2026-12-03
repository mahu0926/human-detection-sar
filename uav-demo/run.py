#!/usr/bin/env python3
"""Start the demo server.

    python run.py                 # http://127.0.0.1:8000, missing checkpoints -> synthetic
    python run.py --strict        # refuse to start if any checkpoint is missing
    python run.py --host 0.0.0.0  # reachable from other machines (no auth!)
"""
import argparse
import os
import threading
import webbrowser


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    ap.add_argument("--strict", action="store_true", help="fail if a checkpoint is missing (no synthetic fallback)")
    ap.add_argument("--device", help="auto | cpu | cuda | mps (default: from models.yaml)")
    ap.add_argument("--ckp-dir", help="look for checkpoint file names in this folder instead of ckp/")
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()

    if a.strict:
        os.environ["ALLOW_SYNTHETIC"] = "0"
    if a.device:
        os.environ["DEVICE"] = a.device
    if a.ckp_dir:
        os.environ["CKP_DIR"] = a.ckp_dir

    import uvicorn

    if not a.no_browser and a.host in ("127.0.0.1", "localhost"):
        threading.Timer(2.0, lambda: webbrowser.open(f"http://127.0.0.1:{a.port}")).start()
    uvicorn.run("server.main:app", host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()
