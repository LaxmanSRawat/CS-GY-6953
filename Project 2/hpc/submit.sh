#!/bin/bash
# Project 2 on NYU HPC (ood-burst). Upload p2_hpc_bundle.zip (from hpc/make_bundle.sh on the Mac) to /scratch/$USER
# with the OOD Files page, then from a terminal inside an OOD Jupyter session:
#   cd /scratch/$USER && unzip -oq p2_hpc_bundle.zip && cd cs6953_p2
#
# In a CPU session (n2c48m24, 1 hour), so no GPU bills while things download:
#   bash hpc/submit.sh setup      once: Python venv on scratch from requirements.txt (a few minutes)
#   bash hpc/submit.sh fetch      once: Qwen2.5-0.5B-Instruct into $HF_HOME on scratch (about 1 GB)
#   bash hpc/submit.sh check      environment, model, the queue's pending runs, sbatch dry run, GPU usage
#
# Then run the queue (hpc/queue.txt), LANES runs at once on one A100, one of two ways:
#   bash hpc/submit.sh run [--keep]   in an A100 Jupyter session (c12m85-a100-1): starts pack.sh under nohup on
#                                 this session's own GPU, which is what worked in Project 4 and HW3 after fresh-node
#                                 sbatch jobs failed to boot. When the pack succeeds, the session is cancelled so the
#                                 GPU stops billing (--keep leaves it open). Closing the browser tab is safe. If the
#                                 session ends early, open a new one and 'run' again: finished runs are skipped and
#                                 unfinished training resumes from its last checkpoint.
#   bash hpc/submit.sh submit     from the CPU session: sbatch with requeue. Check 'sacct -D -j <id>' after 15 min;
#                                 repeated REQUEUED rows with no log mean the node never booted: cancel, use 'run'.
#   bash hpc/submit.sh status     the last line of every queued run, the GPU, and your jobs
#   bash hpc/submit.sh results    pack runs/ (without trainer/ checkpoints) into results/ for download (pack.sh
#                                 does this at the end; use it to fetch finished runs while others still train)
#   bash hpc/submit.sh stop       stop the pack and every run it started, in this session
# Set P2_LANES (default 4) or P2_QUEUE in the environment to change the lane count or the queue file.
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"
cd "$P2_DIR"
mkdir -p "$HPC_DIR/logs" results

pick_python() {   # a Python 3.10+ already on this machine: next to Jupyter, behind an existing venv, or on PATH
    local cands=() j line cfg home
    if j=$(command -v jupyter 2> /dev/null); then
        line=$(head -1 "$j")
        line=${line#\#!}
        set -- $line
        [ "$(basename "${1:-}")" = env ] && shift
        [ -n "${1:-}" ] && cands+=("$1")
    fi
    for cfg in "$SCRATCH_ROOT"/*/pyvenv.cfg; do     # e.g. HW3's clip_env or hw3_env
        [ -f "$cfg" ] || continue
        home=$(sed -n 's/^home *= *//p' "$cfg")
        [ -n "$home" ] && cands+=("$home/python3")
    done
    cands+=(python3.13 python3.12 python3.11 python3.10 python3)
    for c in "${cands[@]}"; do
        command -v "$c" > /dev/null 2>&1 || continue
        if "$c" -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 10))' 2> /dev/null; then
            echo "$c"
            return 0
        fi
    done
    return 1
}

clear_slurm_env() {   # a Jupyter terminal is itself inside a Slurm job; its variables would leak into sbatch
    while read -r v; do [ "$v" = SLURM_CONF ] || unset "$v"; done < <(env | grep -oE '^(SLURM|SBATCH)_[A-Za-z0-9_]+' || true)
}

pending() {   # the queue's run ids without DONE
    while read -r id kind rest; do
        case "$id" in ''|\#*) continue ;; esac
        [ -f "runs/$id/DONE" ] || echo "$id"
    done < "$QUEUE"
}

case "${1:-}" in
    setup)
        export TMPDIR="$SCRATCH_ROOT/tmp"     # torch's wheels are several GB; the node's /tmp may be small
        mkdir -p "$TMPDIR"
        if [ ! -x "$PY" ]; then
            if base=$(pick_python); then
                echo "creating $ENV_DIR with $base ($("$base" --version))"
                "$base" -m venv "$ENV_DIR"
            else
                # No usable Python on the node (burst's python3 is too old): fetch uv, a single static binary,
                # and let it install a standalone Python 3.12 on scratch. Nothing outside $UV_DIR is touched.
                echo "no Python 3.10+ on this node; installing uv and Python 3.12 under $UV_DIR"
                mkdir -p "$UV_DIR"
                if [ ! -x "$UV_DIR/uv" ]; then
                    curl -LsSf "https://github.com/astral-sh/uv/releases/latest/download/uv-$(uname -m)-unknown-linux-gnu.tar.gz" \
                        | tar xz -C "$UV_DIR" --strip-components=1
                fi
                UV_PYTHON_INSTALL_DIR="$UV_DIR/python" UV_CACHE_DIR="$UV_DIR/cache" \
                    "$UV_DIR/uv" venv --seed --python 3.12 "$ENV_DIR"
            fi
        fi
        echo "installing requirements.txt into $ENV_DIR (torch with its CUDA libraries is several GB)"
        if [ -x "$UV_DIR/uv" ]; then      # uv downloads in parallel; much faster than pip
            UV_CACHE_DIR="$UV_DIR/cache" "$UV_DIR/uv" pip install --python "$PY" -r requirements.txt
        else
            "$PY" -m pip install --upgrade pip
            "$PY" -m pip install --no-cache-dir --progress-bar on -r requirements.txt
        fi
        "$PY" -c "import sys, torch, transformers, peft, trl; print('python', sys.version.split()[0], '| torch', torch.__version__, '| CUDA build', torch.version.cuda, '| transformers', transformers.__version__, '| peft', peft.__version__, '| trl', trl.__version__)"
        ;;
    fetch)
        HF_HUB_OFFLINE=0 "$PY" -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-0.5B-Instruct'))"
        ;;
    check)
        echo "host $(hostname)   scratch $SCRATCH_ROOT   env $ENV_DIR   HF_HOME $HF_HOME   lanes $LANES"
        df -h "$SCRATCH_ROOT" | tail -1
        "$PY" -c "import torch, transformers, peft, trl; print('torch', torch.__version__, '| GPU here:', torch.cuda.is_available(), '| transformers', transformers.__version__, '| peft', peft.__version__, '| trl', trl.__version__)"
        HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO "$PY" -c "
import sys; sys.path.insert(0, 'src')
import common as C
from transformers import AutoTokenizer, AutoConfig
AutoTokenizer.from_pretrained(C.BASE_MODEL); AutoConfig.from_pretrained(C.BASE_MODEL)
print('model cached:', C.BASE_MODEL, '| data:', {s: len(C.load_split(s)) for s in ('train', 'validation', 'test')})
" || echo "model NOT cached: run 'bash hpc/submit.sh fetch'"
        echo "pending runs: $(pending | tr '\n' ' ')"
        echo "--- sbatch dry run (nothing is queued)"
        (clear_slurm_env; cd "$HPC_DIR" && sbatch --test-only -A "$ACCOUNT" -p "$PARTITION" pack.sh 2>&1 | tail -1) || true
        echo "--- usage on $ACCOUNT"
        sshare -A "$ACCOUNT" -u "$USER" -o Account,User,RawUsage,GrpTRESMins%40 2>&1 | head -5 || true
        ;;
    run)
        [ -n "${SLURM_JOB_ID:-}" ] || { echo "not inside a Slurm session: open an A100 Jupyter session on OOD"; exit 1; }
        nvidia-smi -L > /dev/null 2>&1 || { echo "no GPU here: open an A100 Jupyter session for 'run'"; exit 1; }
        if pgrep -u "$USER" -f "hpc/pack.sh" > /dev/null; then echo "a pack is already running here"; exit 1; fi
        [ -n "$(pending)" ] || { echo "nothing pending in $QUEUE"; exit 1; }
        end=1
        [ "${2:-}" = --keep ] && end=0
        out="$HPC_DIR/logs/p2-grpo-$SLURM_JOB_ID.out"
        # The session is ended only after a successful pack. After a failure it stays open, so the logs can be read
        # and the run restarted (root may still reclaim it after about 20 idle minutes).
        P2_HPC_DIR="$HPC_DIR" nohup bash -c '
            bash "$1/pack.sh"
            rc=$?
            echo "$(date -u +%FT%TZ) pack exit code $rc"
            if [ "$rc" = 0 ] && [ "$2" = 1 ]; then echo "ending session $3 so the GPU stops billing"; scancel "$3"; fi
            [ "$rc" = 0 ] || echo "pack FAILED, session left open: see the lines above and runs/<id>/stdout.log"
        ' _ "$HPC_DIR" "$end" "$SLURM_JOB_ID" >> "$out" 2>&1 &
        echo "running the queue ($(pending | tr '\n' ' ')) with $LANES lanes in session $SLURM_JOB_ID (pid $!)"
        echo "session ends after success: $([ $end = 1 ] && echo yes || echo no)"
        echo "Follow:    tail -f $out"
        echo "Progress:  bash hpc/submit.sh status"
        echo "Stop:      bash hpc/submit.sh stop"
        ;;
    submit)
        clear_slurm_env
        cd "$HPC_DIR"
        sbatch --test-only -A "$ACCOUNT" -p "$PARTITION" pack.sh 2>&1 | tail -1
        j=$(sbatch --parsable -A "$ACCOUNT" -p "$PARTITION" --export=ALL,P2_HPC_DIR="$HPC_DIR" pack.sh)
        echo "job $j: follow with  tail -f $HPC_DIR/logs/p2-grpo-$j.out"
        echo "Boot check after 15 min:  sacct -D -j $j   (repeated REQUEUED rows with no log: scancel -n p2-grpo, use 'run')"
        echo "Cancel:  scancel -n p2-grpo   (never scancel -u, which also ends this Jupyter session)"
        ;;
    status)
        while read -r id kind rest; do
            case "$id" in ''|\#*) continue ;; esac
            printf '%-20s ' "$id"
            log="runs/$id/stdout.log"
            if [ -f "runs/$id/DONE" ]; then echo "DONE"
            elif [ ! -f "$log" ]; then echo "not started"
            elif ! last=$(awk '/^=== .* job /{buf=""} {buf=buf $0 "\n"} END{printf "%s", buf}' "$log") || [ -z "$last" ]; then echo "?"
            elif ! job=$(printf '%b' "$last" | head -n 1 | sed -n 's/^=== [0-9-]*T\([0-9][0-9]:[0-9][0-9]\)[^ ]* job \([^,]*\),.*/job \2 at \1 UTC/p') || false; then :
            elif pgrep -u "$USER" -f -- "--out runs/$id\$" > /dev/null 2>&1 || pgrep -u "$USER" -f -- "--out runs/$id " > /dev/null 2>&1; then
                echo "running: $(printf '%b' "$last" | grep -E '^\[progress\]|^(validation|test):' | tail -n 1 | cut -c1-120)"
            elif printf '%b' "$last" | grep -q Traceback; then   # the exception, not the help text printed after it
                echo "FAILED in $job: $(printf '%b' "$last" | grep -E '^[A-Za-z_.]*(Error|Exception)\b' | tail -n 1 | cut -c1-160)"
            else echo "stopped in $job: $(printf '%b' "$last" | tr '\r' '\n' | grep -v '^\s*$' | tail -n 1 | cut -c1-140)"; fi
        done < "$QUEUE"
        f=$(ls -t "$HPC_DIR"/logs/gpu-*.csv 2> /dev/null | head -1 || true)
        [ -n "$f" ] && echo "GPU (time, util %, mem util %, MiB used, MiB total): $(tail -n 1 "$f")"
        pgrep -u "$USER" -f "hpc/pack.sh" > /dev/null && echo "pack: running" || echo "pack: not running"
        squeue -u "$USER" 2> /dev/null || true
        ;;
    results)
        tag="${2:-$(date -u +%m%d-%H%M)}"
        f="results/p2_runs_$tag.tar.gz"
        runs=$(cd runs && ls -d */ 2> /dev/null | grep -v '^_' | tr -d / | sed 's|^|runs/|' | tr '\n' ' ' || true)
        logs=$(ls hpc/logs/*.out hpc/logs/gpu-* 2> /dev/null | tr '\n' ' ' || true)
        # shellcheck disable=SC2086
        tar czf "$f" --exclude=trainer $runs $logs
        echo "results: $P2_DIR/$f ($(du -h "$f" | cut -f1)); on the Mac: tar xzf p2_runs_$tag.tar.gz -C \"Project 2\""
        ;;
    stop)
        pkill -u "$USER" -f "hpc/pack.sh" || true
        pkill -u "$USER" -f "src/train_grpo.py" || true
        pkill -u "$USER" -f "src/evaluate.py" || true
        pkill -u "$USER" -f "src/sft.py" || true
        echo "stopped; unfinished training resumes from its last checkpoint on the next 'run'"
        ;;
    *)
        sed -n '2,26p' "$0"
        exit 1
        ;;
esac
