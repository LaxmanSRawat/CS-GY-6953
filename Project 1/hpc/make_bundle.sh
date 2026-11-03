#!/bin/bash
# Build hpc/cifar_hpc_bundle.zip for the OOD file browser. It unpacks to ~/cifar-resnet on the cluster.
#   bash hpc/make_bundle.sh          # code + notebook only (a few KB)
#   bash hpc/make_bundle.sh --data   # also the 147 MB data pack (first upload only)
set -euo pipefail
P1="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$P1/hpc/build"
OUT="$P1/hpc/cifar_hpc_bundle.zip"
rm -rf "$BUILD" "$OUT"
mkdir -p "$BUILD/cifar-resnet/data"
"$P1/../.venv/bin/python" "$P1/hpc/make_notebook.py" > /dev/null
cp -R "$P1/src" "$BUILD/cifar-resnet/"
cp "$P1/hpc/cifar_hpc.ipynb" "$BUILD/cifar-resnet/"
cp "$P1/data/sample_submission.csv" "$BUILD/cifar-resnet/data/"
[ "${1:-}" = "--data" ] && cp "$P1/data/cifar_pack.npz" "$BUILD/cifar-resnet/data/"
(cd "$BUILD" && COPYFILE_DISABLE=1 zip -qrX "$OUT" cifar-resnet -x '*.DS_Store' '*__pycache__*')
rm -rf "$BUILD"
ls -lh "$OUT"
