"""Download the public Lesion_Dataset (periapical radiographs, healthy vs lesion).

Can Z. Lesion_Dataset: Periapical Radiographs for Lesion Classification (v1.0). Zenodo, 2026.
https://doi.org/10.5281/zenodo.18824283. Licence: CC BY 4.0. Images from Ankara, Turkiye (1,295 patients).
paiscan never redistributes the images; this script fetches them for local use. Please cite the dataset.

Usage: python scripts/download_lesion_dataset.py [--out data/lesion]
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/18824283/files/Lesion_Dataset.zip?download=1"
SIZE = 481742036
SHA256 = "08046630a3a8ed1d08e2e37fcafdac5608c0033eac317e2e7b19f70a897ec64b"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/lesion")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    z = out / "Lesion_Dataset.zip"
    if not z.exists() or z.stat().st_size != SIZE:
        print(f"Downloading {URL} (~480 MB, CC BY 4.0) ...")
        urllib.request.urlretrieve(URL, z)  # noqa: S310
    with zipfile.ZipFile(z) as zf:
        for m in zf.namelist():
            target = (out / m).resolve()
            if not target.is_relative_to(out.resolve()):
                raise RuntimeError(f"unsafe path in archive: {m}")
        zf.extractall(out)
    h = hashlib.sha256()
    with open(z, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    h = h.hexdigest()
    if h != SHA256:
        print(f"warning: zip sha256 {h} differs from the version paiscan was evaluated on ({SHA256})")
    print(f"Extracted to {out} (zip sha256 {h}). Licence CC BY 4.0: cite doi:10.5281/zenodo.18824283.")


if __name__ == "__main__":
    main()
