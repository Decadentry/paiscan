"""Download and verify the open PAI-meets-AI weights (MIT licence, Torgersen et al.).

The weights are not redistributed by paiscan. They are fetched from the authors' Hugging Face
repository at a pinned revision and checked against SHA-256 digests recorded here.
Checkpoints are loaded with ``torch.load(..., weights_only=True)`` (no arbitrary unpickling).
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

HF_REPO = "geraldOslo/pai-meets-ai"
HF_REVISION = "8583abe40dc269a059ec2d19521284da03d831e6"


@dataclass(frozen=True)
class ModelSpec:
    """One released architecture."""

    key: str
    filename: str
    timm_name: str
    input_size: int
    sha256: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "resnet50": ModelSpec(
        "resnet50",
        "resnet50_best.pth",
        "resnet50",
        224,
        "91b9f3bd50bc78b87f9c45b29754d0087e5b543984cdbc09467364b1f9ec2404",
    ),
    "efficientnet_b3": ModelSpec(
        "efficientnet_b3",
        "efficientnet-b3_best.pth",
        "efficientnet_b3",
        300,
        "df4b608c4bb32dd5201b883a27053ddca7f2a5f21e998fb81e86692cdec068ac",
    ),
    "convnext_tiny": ModelSpec(
        "convnext_tiny",
        "convnext-tiny_best.pth",
        "convnext_tiny",
        224,
        "2179a3434289074c339c655d6ae4ff9a979b0a64ae15368ae0a91a40696c5da2",
    ),
}


def default_cache_dir() -> Path:
    """Weights cache: $PAISCAN_CACHE or ~/.cache/paiscan."""
    return Path(os.environ.get("PAISCAN_CACHE", Path.home() / ".cache" / "paiscan"))


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    """Hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def weights_url(spec: ModelSpec, revision: str = HF_REVISION) -> str:
    """Direct download URL on the Hugging Face hub."""
    return f"https://huggingface.co/{HF_REPO}/resolve/{revision}/{spec.filename}"


def fetch_weights(key: str, cache_dir: str | Path | None = None, verify: bool = True) -> Path:
    """Return a local path to verified weights for ``key``, downloading them if needed."""
    if key not in MODEL_SPECS:
        raise KeyError(f"unknown model {key!r}; choose from {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[key]
    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / spec.filename
    if path.exists() and verify and sha256_file(path) != spec.sha256:
        bad = path.with_suffix(".corrupt")
        path.replace(bad)
        raise ValueError(
            f"cached {path.name} failed the SHA-256 check and was moved to {bad.name}; run again to re-download"
        )
    if not path.exists():
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(weights_url(spec), tmp)  # noqa: S310 (fixed https URL)
        if verify and sha256_file(tmp) != spec.sha256:
            tmp.unlink()
            raise ValueError(f"downloaded {spec.filename} failed the SHA-256 check (deleted); try again later")
        tmp.replace(path)
    return path
