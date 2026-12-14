#!/bin/bash
# Build hpc/p2_hpc_bundle.zip on the Mac: the code, data, queue and HPC scripts under cs6953_p2/, no runs.
# Upload it to /scratch/$USER with the OOD Files page and unpack it there:
#   cd /scratch/$USER && unzip -oq p2_hpc_bundle.zip && cd cs6953_p2
# Unzipping again over an older copy replaces the code and the queue and leaves runs/ and results/ alone.
set -euo pipefail
P2="$(cd "$(dirname "$0")/.." && pwd)"
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/cs6953_p2/hpc"
cp -R "$P2/src" "$P2/data" "$P2/fresh" "$P2/requirements.txt" "$stage/cs6953_p2/"   # fresh/: evaluation-only sets (F01)
cp "$P2"/hpc/*.sh "$P2"/hpc/*.py "$P2/hpc/queue.txt" "$stage/cs6953_p2/hpc/"
rm -f "$stage/cs6953_p2/hpc/make_bundle.sh"
# Starting adapters named by pending "--init-adapter runs/<run>/adapter" lines (about 2 MB each), at the same path,
# so continuation runs work even if scratch no longer holds that run; the copy is identical to what training saved.
for a in $(grep -vE '^\s*(#|$)' "$P2/hpc/queue.txt" | grep -oE -- '--init-adapter [^ ]+' | awk '{print $2}' | sort -u); do
    [ -f "$P2/$a/adapter_model.safetensors" ] || { echo "missing $a (needed by the queue)"; exit 1; }
    mkdir -p "$stage/cs6953_p2/$a" && cp "$P2/$a"/adapter_config.json "$P2/$a"/adapter_model.safetensors "$stage/cs6953_p2/$a/"
done
find "$stage" -name __pycache__ -prune -exec rm -rf {} + -o -name .DS_Store -delete
rm -f "$P2/hpc/p2_hpc_bundle.zip"
(cd "$stage" && zip -qr "$P2/hpc/p2_hpc_bundle.zip" cs6953_p2)
echo "wrote $P2/hpc/p2_hpc_bundle.zip ($(du -h "$P2/hpc/p2_hpc_bundle.zip" | cut -f1)); pending in the queue:"
grep -vE '^\s*(#|$)' "$P2/hpc/queue.txt" | awk '{print "  " $1}'
