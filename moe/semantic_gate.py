"""Semantic terrain gate: frozen CLIP features, a linear head and zero-shot prompts.

Why: the fine-tuned MobileNet gate learns which *dataset* an image came from
(camera height, viewing angle, scale), because each terrain is one dataset. CLIP
was never trained on our datasets, so its features describe what is in the
picture (water, trees, buildings). Only a 3-way linear head is trained on top.

Two votes are blended:
  * probe      logistic regression on CLIP image features (trained on our data)
  * zero-shot  similarity to text prompts such as "an aerial photo of a forest"
               (no training, so it cannot pick up dataset shortcuts)

The gate flags an image as "unsure" when the votes disagree or the blended confidence is
low, so the caller can run its two best experts instead of trusting a single one.

Class order matches config.yaml: 0 maritime, 1 urban, 2 vegetation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from moe.cache import prepare_gate_image

CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"

PROMPTS = {
    "maritime": [
        "an aerial photo of open sea water",
        "a drone photo of the ocean with a small boat",
        "a top-down drone view of a lake or sea",
        "an aerial photo of calm water with swimmers",
    ],
    "urban": [
        "an aerial photo of a city street with cars and buildings",
        "a drone photo of a building rooftop",
        "an aerial view of an urban area with roads and houses",
        "a drone photo of a campus with buildings and pavement",
    ],
    "vegetation": [
        "an aerial photo of a forest",
        "a drone photo of trees and bushes on open land",
        "a top-down aerial photo of dry grassland and shrubs",
        "a photo looking down at a forest trail between trees",
    ],
}


def load_clip(device: torch.device):
    import open_clip

    model, _train_pre, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained=CLIP_PRETRAINED
    )
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    model.to(device).eval()
    return model, preprocess, tokenizer


@torch.no_grad()
def text_weights(model, tokenizer, device: torch.device, class_names: list[str]) -> torch.Tensor:
    """One normalised text embedding per class (mean of its prompts), shape [C, D]."""
    rows = []
    for name in class_names:
        tokens = tokenizer(PROMPTS[name]).to(device)
        emb = F.normalize(model.encode_text(tokens).float(), dim=-1).mean(0)
        rows.append(F.normalize(emb, dim=-1))
    return torch.stack(rows).cpu()


@torch.no_grad()
def encode_tensor(model, batch: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Normalised CLIP image features for an already-preprocessed batch."""
    feats = model.encode_image(batch.to(device)).float()
    return F.normalize(feats, dim=-1).cpu()


def softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def blend_probs(
    feats: np.ndarray,
    head_w: np.ndarray,
    head_b: np.ndarray,
    text_w: np.ndarray,
    alpha: float,
    scale: float = 100.0,
) -> dict[str, np.ndarray]:
    """Return probe, zero-shot and blended probabilities for normalised features [N, D]."""
    p_probe = softmax_np(feats @ head_w.T + head_b)
    p_zero = softmax_np(scale * feats @ text_w.T)
    p_blend = alpha * p_probe + (1.0 - alpha) * p_zero
    return {"probe": p_probe, "zeroshot": p_zero, "blend": p_blend}


def abstain_mask(p_probe: np.ndarray, p_zero: np.ndarray, p_blend: np.ndarray, tau: float) -> np.ndarray:
    """True where the caller should not trust a single expert."""
    disagree = p_probe.argmax(-1) != p_zero.argmax(-1)
    unsure = p_blend.max(-1) < tau
    return disagree | unsure


@dataclass
class SemanticGateState:
    head_w: np.ndarray
    head_b: np.ndarray
    text_w: np.ndarray
    alpha: float
    tau: float
    class_names: list[str]


def save_gate(path: str | Path, state: SemanticGateState, extra: dict | None = None) -> None:
    payload = {
        "head_w": torch.tensor(state.head_w),
        "head_b": torch.tensor(state.head_b),
        "text_w": torch.tensor(state.text_w),
        "alpha": state.alpha,
        "tau": state.tau,
        "class_names": state.class_names,
        "clip_model": CLIP_MODEL,
        "clip_pretrained": CLIP_PRETRAINED,
        "prompts": PROMPTS,
    }
    payload.update(extra or {})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))


def load_gate_state(path: str | Path) -> SemanticGateState:
    try:
        ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(str(path), map_location="cpu")
    return SemanticGateState(
        head_w=ckpt["head_w"].numpy(),
        head_b=ckpt["head_b"].numpy(),
        text_w=ckpt["text_w"].numpy(),
        alpha=float(ckpt["alpha"]),
        tau=float(ckpt["tau"]),
        class_names=list(ckpt["class_names"]),
    )


class SemanticGate:
    """Inference wrapper: PIL image -> terrain probabilities and an abstain flag."""

    def __init__(self, weights: str | Path, device: torch.device):
        self.device = device
        self.state = load_gate_state(weights)
        self.model, self.preprocess, _ = load_clip(device)

    @torch.no_grad()
    def predict(self, image: Image.Image) -> dict:
        # Same geometry as training: shrink to 320px short side, then CLIP centre crop.
        tensor = self.preprocess(prepare_gate_image(image)).unsqueeze(0)
        feats = encode_tensor(self.model, tensor, self.device).numpy()
        s = self.state
        probs = blend_probs(feats, s.head_w, s.head_b, s.text_w, s.alpha)
        abstain = abstain_mask(probs["probe"], probs["zeroshot"], probs["blend"], s.tau)
        return {
            "probs": probs["blend"][0],
            "probe": probs["probe"][0],
            "zeroshot": probs["zeroshot"][0],
            "abstain": bool(abstain[0]),
            "label": s.class_names[int(probs["blend"][0].argmax())],
        }
