#!/bin/bash
# Sequential queue for the VPS (2 vCPU, 11 GB, CPU only). One run at a time, low priority.
# Order: optimizer, ablation core, energy control, history3 last (the first to drop if time is short).
cd "$(dirname "$0")/.." || exit 1
LOG=logs/vps_queue.log; mkdir -p logs
ts() { while IFS= read -r l; do echo "$(date +%F\ %H:%M:%S) $l"; done; }
{
echo "##### QUEUE START"
for i in 24 25 26 27 28 29  12 13 14 18 19 20 21 22 23  30 31 32  15 16 17; do
  avail=$(awk "/MemAvailable/{print int(\$2/1024)}" /proc/meminfo)
  disk=$(df --output=avail -BG / | tail -1 | tr -dc 0-9)
  if [ "$avail" -lt 2000 ] || [ "$disk" -lt 5 ]; then echo "##### STOP low resources: ${avail}MB mem, ${disk}GB disk"; exit 2; fi
  echo "##### INDEX $i (mem ${avail}MB, disk ${disk}GB)"
  OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python -u -m nedo_lc.sweep --index $i --device cpu 2>&1
  echo "##### INDEX $i rc=$?"
done
echo "##### QUEUE DONE"
} 2>&1 | ts | tee -a "$LOG"
