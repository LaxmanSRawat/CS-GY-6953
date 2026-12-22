#!/bin/bash
# Build hpc/p3_hpc_bundle.zip on the Mac: the code, configs, tests, HPC scripts and the two starting models the
# fine-tunes need (NeDO's cloth weights, our liquid-crystal nedo_full_s0), under cs6953_p3/. No other runs.
# Upload it to /scratch/$USER with the OOD Files page and unpack it there:
#   cd /scratch/$USER && unzip -oq p3_hpc_bundle.zip && cd cs6953_p3
# Unzipping again over an older copy replaces the code and leaves runs/hair and results/ alone.
set -euo pipefail
P3="$(cd "$(dirname "$0")/.." && pwd)"
CLOTH=external/nedo/checkpoints/2026-12-05.pt
LC=runs/nedo/nedo_full_s0/model.pt
[ -f "$P3/$CLOTH" ] || { echo "missing $CLOTH: git clone --depth 1 https://github.com/zhojyu/nedo external/nedo"; exit 1; }
[ -f "$P3/$LC" ] || { echo "missing $LC"; exit 1; }
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
B="$stage/cs6953_p3"
mkdir -p "$B/hpc" "$B/$(dirname "$CLOTH")" "$B/$(dirname "$LC")"
cp -R "$P3/nedo_lc" "$P3/configs" "$P3/tests" "$P3/requirements.txt" "$P3/LICENSE-NeDO" "$B/"
cp "$P3"/hpc/*.sh "$B/hpc/"
rm -f "$B/hpc/make_bundle.sh"
cp "$P3/$CLOTH" "$B/$CLOTH"
cp "$P3/$LC" "$P3/$(dirname "$LC")/config.yaml" "$B/$(dirname "$LC")/"
find "$stage" -name __pycache__ -prune -exec rm -rf {} + -o -name .DS_Store -delete
rm -f "$P3/hpc/p3_hpc_bundle.zip"
(cd "$stage" && zip -qr "$P3/hpc/p3_hpc_bundle.zip" cs6953_p3)
echo "wrote $P3/hpc/p3_hpc_bundle.zip ($(du -h "$P3/hpc/p3_hpc_bundle.zip" | cut -f1))"
