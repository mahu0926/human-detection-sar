"""The `route` request field: which gate (or which terrain) decides the Mixture of Experts routing."""
from __future__ import annotations


def parse_route(raw: str, classes: list[str]) -> tuple[str, str]:
    """The `route` form field -> (manual terrain or "", gate "a" | "b").

    "" / "auto" / "gate" / "gate_a" = Gate A (the default) · "gate_b" = Gate B (CLIP) · a terrain = gate skipped."""
    r = (raw or "").strip().lower()
    if r in ("", "auto", "gate", "gate_a"):
        return "", "a"
    if r == "gate_b":
        return "", "b"
    if r in classes:
        return r, "a"
    raise ValueError(f"route must be 'auto' (Gate A), 'gate_b' or one of {classes}")
