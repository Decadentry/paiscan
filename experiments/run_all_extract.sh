#!/usr/bin/env bash
# Cache model outputs for all analyses (about 2-3 h on 2 CPU cores). Resumable.
set -euo pipefail
D=${1:-data/lesion}
python experiments/extract.py --data "$D" --out data/cache/whole_all --mode whole --sample all --features
python experiments/extract.py --data "$D" --out data/cache/scan052_pp --mode scan --pixel-size 0.052 --sample perpatient --features
python experiments/extract.py --data "$D" --out data/cache/scan040_pp300 --mode scan --pixel-size 0.040 --sample perpatient --n 300
python experiments/extract.py --data "$D" --out data/cache/scan070_pp150 --mode scan --pixel-size 0.070 --sample perpatient --n 150
python experiments/extract.py --data "$D" --out data/cache/scan052_imagenet_pp150 --mode scan --pixel-size 0.052 --normalization imagenet --sample perpatient --n 150
