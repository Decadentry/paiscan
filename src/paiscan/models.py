"""Build the PAI classifiers and run them on batches of windows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .weights import MODEL_SPECS, fetch_weights


@dataclass
class PAIModel:
    """A five-class PAI classifier (classes PAI 1..5) with its input size."""

    key: str
    net: torch.nn.Module
    input_size: int

    @torch.no_grad()
    def predict(self, batch: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        """Return (probabilities [n, 5], pooled pre-logit features [n, d]) for a normalised batch."""
        self.net.eval()
        feats = self.net.forward_features(batch)
        pooled = self.net.forward_head(feats, pre_logits=True)
        logits = self.net.get_classifier()(pooled)
        probs = torch.softmax(logits, dim=1)
        return probs.cpu().numpy().astype(np.float64), pooled.cpu().numpy().astype(np.float32)


def build(timm_name: str, state_dict: dict | None = None, num_classes: int = 5) -> torch.nn.Module:
    """Create a timm network; load ``state_dict`` strictly when given."""
    import timm

    net = timm.create_model(timm_name, pretrained=False, num_classes=num_classes)
    if state_dict is not None:
        if "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        net.load_state_dict(state_dict, strict=True)
    net.eval()
    return net


def load_released(key: str, cache_dir: str | Path | None = None, path: str | Path | None = None) -> PAIModel:
    """Load one released checkpoint (downloaded and SHA-256 verified unless ``path`` is given)."""
    spec = MODEL_SPECS[key]
    p = Path(path) if path else fetch_weights(key, cache_dir)
    sd = torch.load(p, map_location="cpu", weights_only=True)
    return PAIModel(key, build(spec.timm_name, sd), spec.input_size)


def load_ensemble(cache_dir: str | Path | None = None) -> list[PAIModel]:
    """All three released models (the paper's equal-weight soft-voting ensemble members)."""
    return [load_released(k, cache_dir) for k in MODEL_SPECS]
