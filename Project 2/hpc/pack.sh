#!/bin/bash
# Project 2: run the queue in hpc/queue.txt on ONE GPU, LANES runs at a time (default 4), then pack the results.
# Start it with submit.sh: 'run' inside an A100 Jupyter session (recommended), or 'submit' for sbatch.
#
# Why several runs per GPU: GRPO on a 0.5B model spends most of its time generating tokens one at a time in small
# batches, which leaves an A100 mostly idle (HW3 Q3: one LoRA lane on Qwen-0.5B kept it 20% busy, four lanes 69%).
# Runs sharing the GPU by time-slicing finish in about the time of the slowest alone (Project 4 S1, HW3 Q2: 88%).
# One job also needs one node boot, and burst boots often fail (Project 4, H1), so one job beats several.
#   1. check the GPU, then start the first LANES pending runs of the queue
#   2. whenever a run ends, start the next pending one, so the GPU never waits for the slowest run
#   3. write runs/<id>/DONE for every run that finished, report GPU sharing, and pack all runs (without the
#      trainer/ checkpoints) into results/p2_runs_<job>.tar.gz for download
# A restart (requeue, a new session) skips runs with DONE and resumes unfinished training from its last checkpoint.
#SBATCH --job-name=p2-grpo
#SBATCH --account=cs_gy_6923-2026fa
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=72G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --comment="gpu_mps=yes"
#SBATCH --output=logs/%x-%j.out
set -uo pipefail

# Under sbatch this file runs from a spool copy, so take the folder from the submitter
export P2_HPC_DIR="${P2_HPC_DIR:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}}"
source "$P2_HPC_DIR/config.sh"
JOB="${SLURM_JOB_ID:-local}"
LOGS="$HPC_DIR/logs"
now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
cd "$P2_DIR" || exit 1
mkdir -p "$LOGS" runs results
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" USE_HUB_KERNELS=NO TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
# Less fragmentation when several processes share the GPU (session 2 peaked at 39.2 of 40 GB with 5 lanes)
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export P2_LANES="$LANES"
ncpu=$(nproc 2> /dev/null || getconf _NPROCESSORS_ONLN)
threads=$(( ncpu / LANES )); [ "$threads" -ge 1 ] || threads=1
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads
echo "=== $(now) job $JOB on $(hostname), restart ${SLURM_RESTART_COUNT:-0}, $LANES lanes, $threads CPU threads each"

SAMPLER=""
if command -v nvidia-smi > /dev/null 2>&1; then
    nvidia-smi -L
    # Training on the CPU next to an idle GPU would be slow and gets the session reclaimed, so stop here instead
    "$PY" -c "import torch, sys; ok = torch.cuda.is_available(); print('torch', torch.__version__, 'CUDA build', torch.version.cuda, 'sees GPU:', ok); sys.exit(0 if ok else 1)" \
        || { echo "torch cannot use this GPU (driver too old for this torch build?); not running"; exit 1; }
    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total \
        --format=csv,noheader,nounits -l 5 >> "$LOGS/gpu-$JOB.csv" &
    SAMPLER=$!
elif [ "${P2_ALLOW_NO_GPU:-0}" != 1 ]; then
    echo "no GPU here (set P2_ALLOW_NO_GPU=1 only for a local smoke test)"; exit 1
fi
trap '[ -n "$SAMPLER" ] && kill "$SAMPLER" 2> /dev/null; true' EXIT

# The runs load the model offline. Check that once here instead of letting every lane fail with the same error
# (HPC session 1, 2026-12-03: all six runs died on "Check your internet connection" in a few seconds).
PREFLIGHT='import os, sys; sys.path.insert(0, "src"); import common as C
from transformers import AutoTokenizer, AutoModelForCausalLM
AutoTokenizer.from_pretrained(C.BASE_MODEL); AutoModelForCausalLM.from_pretrained(C.BASE_MODEL)
print("model loads offline from", os.environ["HF_HOME"])'
if ! "$PY" -c "$PREFLIGHT" > "$LOGS/preflight-$JOB.log" 2>&1; then
    echo "$(now) the model does not load offline from HF_HOME=$HF_HOME; trying to download it once"
    HF_HUB_OFFLINE=0 "$PY" -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-0.5B-Instruct'))" \
        >> "$LOGS/preflight-$JOB.log" 2>&1 || true
    if ! "$PY" -c "$PREFLIGHT" >> "$LOGS/preflight-$JOB.log" 2>&1; then
        echo "$(now) still not loadable, so no run was started. Last lines of $LOGS/preflight-$JOB.log:"
        grep -E "Error|error|offline" "$LOGS/preflight-$JOB.log" | tail -n 4 | sed 's/^/    /'
        echo "Run 'bash hpc/submit.sh fetch' in a session with internet access (a CPU session), then 'run' again."
        exit 1
    fi
fi
tail -n 1 "$LOGS/preflight-$JOB.log"

# Read the queue (plain arrays, so the script also runs under the Mac's bash 3.2 for smoke tests)
ids=(); kinds=(); argv=(); tries=()
while read -r id kind rest; do
    case "$id" in ''|\#*) continue ;; esac
    case "$kind" in train|eval|sft) ;; *) echo "queue: bad kind '$kind' for $id"; exit 1 ;; esac
    if [ -f "runs/$id/DONE" ]; then echo "skip $id (DONE)"; continue; fi
    ids+=("$id"); kinds+=("$kind"); argv+=("$rest"); tries+=(0)
done < "$QUEUE"
n=${#ids[@]}
echo "=== $(now) $n pending runs: ${ids[*]:-none}"

lanes_now=$LANES   # lowered by one after a CUDA out-of-memory failure (session 3: 5 lanes of v3/v4 runs ran out)
last_shrink=0
MAX_OOM_RETRIES=2

start_run() {   # start queue entry $1 in the background; sets STARTED_PID
    local i=$1 id=${ids[$1]} script
    case "${kinds[$i]}" in
        eval) script=src/evaluate.py ;;
        sft) script=src/sft.py ;;
        *) script=src/train_grpo.py ;;
    esac
    mkdir -p "runs/$id"
    echo "=== $(now) job $JOB, $lanes_now lanes" >> "runs/$id/stdout.log"
    # shellcheck disable=SC2086  # the queue's arguments are meant to word-split
    P2_LANES=$lanes_now "$PY" "$script" ${argv[$i]} --out "runs/$id" >> "runs/$id/stdout.log" 2>&1 &
    STARTED_PID=$!
    echo "$(now) started $id ($script ${argv[$i]}) pid $STARTED_PID, $lanes_now lanes"
}

ran_out_of_memory() {   # did the latest attempt in runs/$1/stdout.log die of CUDA OOM?
    awk '/^=== .* job /{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "runs/$1/stdout.log" | grep -q "OutOfMemoryError"
}

slot_pid=(); slot_idx=(); failed=(); next=0
for ((s = 0; s < LANES; s++)); do slot_pid[s]=""; done
while :; do
    # 1. collect the runs that ended
    for ((s = 0; s < LANES; s++)); do
        p=${slot_pid[s]}
        [ -n "$p" ] && kill -0 "$p" 2> /dev/null && continue
        [ -z "$p" ] && continue
        i=${slot_idx[s]}; id=${ids[$i]}; slot_pid[s]=""
        if wait "$p"; then
            touch "runs/$id/DONE"; echo "$(now) $id finished"
        elif ran_out_of_memory "$id" && [ "${tries[$i]}" -lt "$MAX_OOM_RETRIES" ]; then
            # Put it back at the end of the queue (training resumes from its last checkpoint) and run one lane
            # fewer from now on. Several runs dying at once count as one shrink (at most one per 2 minutes).
            ids+=("$id"); kinds+=("${kinds[$i]}"); argv+=("${argv[$i]}"); tries+=($(( ${tries[$i]} + 1 ))); n=$((n + 1))
            t=$(date +%s)
            if [ "$lanes_now" -gt 1 ] && [ $((t - last_shrink)) -gt 120 ]; then
                lanes_now=$((lanes_now - 1)); last_shrink=$t
            fi
            echo "$(now) $id ran out of GPU memory; queued again (retry ${tries[$((n - 1))]} of $MAX_OOM_RETRIES), now $lanes_now lanes"
        else
            failed+=("$id"); echo "$(now) $id FAILED; last lines of runs/$id/stdout.log:"
            tail -n 8 "runs/$id/stdout.log" | sed 's/^/    /'
        fi
    done
    # 2. fill free lanes with pending runs, up to the current lane count
    busy=0
    for ((s = 0; s < LANES; s++)); do [ -n "${slot_pid[s]}" ] && busy=$((busy + 1)); done
    for ((s = 0; s < LANES; s++)); do
        [ "$busy" -lt "$lanes_now" ] && [ "$next" -lt "$n" ] || break
        [ -n "${slot_pid[s]}" ] && continue
        start_run "$next"; slot_pid[s]=$STARTED_PID; slot_idx[s]=$next; next=$((next + 1)); busy=$((busy + 1))
    done
    [ "$busy" -eq 0 ] && [ "$next" -ge "$n" ] && break
    sleep 5
done

[ -n "$SAMPLER" ] && kill "$SAMPLER" 2> /dev/null
SAMPLER=""
"$PY" "$HPC_DIR/report_gpu.py" "$LOGS/gpu-$JOB.csv" ${ids[@]+"${ids[@]}"} | tee "$LOGS/gpu-report-$JOB.txt"
bash "$HPC_DIR/submit.sh" results "$JOB"
if [ ${#failed[@]} -gt 0 ]; then echo "=== $(now) FAILED: ${failed[*]}. Fix and run again; finished runs are skipped."; exit 1; fi
echo "=== $(now) all runs finished"
