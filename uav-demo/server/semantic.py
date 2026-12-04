"""Gate B maths: the CLIP "semantic" terrain gate, without torch or open_clip.

This is a transcription of the team repo's moe/semantic_gate.py (branch main): two votes are blended,

  * probe      softmax(features @ head_w.T + head_b)          a linear probe trained on CLIP image features
  * zero-shot  softmax(scale * features @ text_w.T)           similarity to text prompts ("an aerial photo of a forest")

  blend = alpha * probe + (1 - alpha) * zero-shot

and the gate is "unsure" when the two votes pick different terrains OR the blended confidence is below tau.
Everything here works on plain numpy arrays so it can be unit-tested with made-up features; the CLIP image
encoder itself lives in detectors.SemanticGate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ZERO_SHOT_SCALE = 100.0     # CLIP's logit scale; the repo's blend_probs default


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def blend_probs(feats: np.ndarray, head_w: np.ndarray, head_b: np.ndarray, text_w: np.ndarray,
                alpha: float, scale: float = ZERO_SHOT_SCALE) -> dict[str, np.ndarray]:
    """Probe, zero-shot and blended probabilities for L2-normalised features [N, D]."""
    p_probe = softmax_np(feats @ head_w.T + head_b)
    p_zero = softmax_np(scale * feats @ text_w.T)
    return {"probe": p_probe, "zeroshot": p_zero, "blend": alpha * p_probe + (1.0 - alpha) * p_zero}


def abstain_mask(p_probe: np.ndarray, p_zero: np.ndarray, p_blend: np.ndarray, tau: float) -> np.ndarray:
    """True where a single expert should not be trusted: the votes disagree or the blend is below tau."""
    disagree = p_probe.argmax(-1) != p_zero.argmax(-1)
    unsure = p_blend.max(-1) < tau
    return disagree | unsure


@dataclass
class GateBState:
    head_w: np.ndarray        # [C, D]
    head_b: np.ndarray        # [C]
    text_w: np.ndarray        # [C, D] mean text embedding per class (precomputed when the gate was trained)
    alpha: float              # weight of the probe in the blend
    tau: float                # blended confidence below this -> unsure
    class_names: list[str]
    clip_model: str = "ViT-B-32"
    clip_pretrained: str = "openai"

    def __post_init__(self) -> None:
        c, d = self.head_w.shape
        if self.head_b.shape != (c,) or self.text_w.shape != (c, d) or len(self.class_names) != c:
            raise ValueError(
                f"inconsistent Gate B checkpoint: head_w {self.head_w.shape}, head_b {self.head_b.shape}, "
                f"text_w {self.text_w.shape}, {len(self.class_names)} class names")


def state_from_checkpoint(ckpt: dict) -> GateBState:
    """Build the state from the dict torch.load returns for the repo's weights/semantic_gate.pt."""
    def arr(key: str) -> np.ndarray:
        if key not in ckpt:
            raise ValueError(f"Gate B checkpoint has no '{key}' (keys: {sorted(ckpt)[:8]}); expected the "
                             "team repo's weights/semantic_gate.pt")
        v = ckpt[key]
        return np.asarray(v.detach().cpu().numpy() if hasattr(v, "detach") else v, dtype=np.float32)

    return GateBState(
        head_w=arr("head_w"), head_b=arr("head_b"), text_w=arr("text_w"),
        alpha=float(ckpt["alpha"]), tau=float(ckpt["tau"]),
        class_names=[str(c) for c in ckpt["class_names"]],
        clip_model=str(ckpt.get("clip_model", "ViT-B-32")),
        clip_pretrained=str(ckpt.get("clip_pretrained", "openai")),
    )


def decide(feats: np.ndarray, state: GateBState, scale: float = ZERO_SHOT_SCALE) -> dict:
    """One image's normalised feature vector [D] -> the gate's verdict (all arrays are in class order)."""
    p = blend_probs(feats[None, :].astype(np.float64), state.head_w.astype(np.float64), state.head_b.astype(np.float64),
                    state.text_w.astype(np.float64), state.alpha, scale)
    probe, zero, blend = p["probe"][0], p["zeroshot"][0], p["blend"][0]
    disagree = bool(probe.argmax() != zero.argmax())
    low = bool(blend.max() < state.tau)
    return {"probs": blend, "probe": probe, "zeroshot": zero, "unsure": disagree or low,
            "disagree": disagree, "low_confidence": low, "tau": state.tau, "alpha": state.alpha}
