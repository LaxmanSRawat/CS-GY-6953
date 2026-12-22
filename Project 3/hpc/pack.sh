#!/bin/bash
#SBATCH --job-name=p3-hair
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32GB
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --output=logs/p3-hair-%j.out
# The whole hair job, in order; every part skips what is already finished, so it can simply be started again:
#   1. train the 9 hair runs (configs/experiments.yaml, hair), LANES at once on this GPU; unfinished runs resume
#   2. score them: benchmark, simulations at stiffness 300 and 1000, and trajectories for the video, side by side
#   3. pack runs/hair, results/hair and the logs into results/p3_hair_<job>.tar.gz for download
# Started by 'bash hpc/submit.sh run' (inside a GPU session) or 'submit' (sbatch).
set -uo pipefail
source "${P3_HPC_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}/config.sh"
cd "$P3_DIR"
mkdir -p "$HPC_DIR/logs" results/hair
export PYTHONUNBUFFERED=1
job="${SLURM_JOB_ID:-local}"
echo "=== $(date -u +%FT%TZ) job $job on $(hostname), $LANES lanes"
nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total --format=csv,noheader \
    -l 60 > "$HPC_DIR/logs/gpu-$job.csv" 2> /dev/null &
gpu_log=$!
trap 'kill $gpu_log 2> /dev/null' EXIT

"$PY" -m nedo_lc.sweep --experiment hair --jobs "$LANES" --device cuda --report-every 600 || { echo "training FAILED"; exit 1; }
echo "=== $(date -u +%FT%TZ) training finished"

score() {   # name, then the hair_eval arguments; skipped once results/hair/<name>/DONE exists
    local name=$1; shift
    [ -f "results/hair/$name/DONE" ] && { echo "skip $name (done)"; return 0; }
    mkdir -p "results/hair/$name"
    OMP_NUM_THREADS=3 "$PY" -m nedo_lc.hair_eval "$@" --out "results/hair/$name" --device cuda \
        > "results/hair/$name/stdout.log" 2>&1 && touch "results/hair/$name/DONE"
}
ALL=$(ls -d runs/hair/*_s[0-9] | tr '\n' ' ')
SEED0=$(ls -d runs/hair/*_s0 | tr '\n' ' ')
score bench bench --runs $ALL --settings main soft stiff_x10 long dense --fixes & jobs_=($!)
score sim_h300 sim --runs $ALL --settings h300 --budgets 20 60 --safeguard & jobs_+=($!)
score sim_h1000 sim --runs $ALL --settings h1000 --budgets 20 60 --safeguard & jobs_+=($!)
score video sim --runs $SEED0 --settings h300 --budgets 20 --steps 240 --batch 2 --save-trajectory & jobs_+=($!)
wait "${jobs_[@]}"     # only the scoring jobs: a bare 'wait' would also wait for the GPU logger, which never ends
failed=$(for d in bench sim_h300 sim_h1000 video; do [ -f "results/hair/$d/DONE" ] || echo "$d"; done | tr '\n' ' ')
echo "=== $(date -u +%FT%TZ) scoring finished${failed:+; FAILED: $failed (see results/hair/<name>/stdout.log)}"

f="results/p3_hair_$job.tar.gz"
tar czf "$f" --exclude=checkpoint.pt runs/hair results/hair hpc/logs
echo "results: $P3_DIR/$f ($(du -h "$f" | cut -f1)); on the Mac: tar xzf p3_hair_$job.tar.gz -C \"Project 3\""
[ -z "$failed" ]
