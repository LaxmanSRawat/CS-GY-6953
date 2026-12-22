#!/bin/bash
# Project 3 hair runs on NYU HPC (ood-burst). Upload p3_hpc_bundle.zip (from hpc/make_bundle.sh on the Mac) to
# /scratch/$USER with the OOD Files page, then from a terminal inside an OOD Jupyter session:
#   cd /scratch/$USER && unzip -oq p3_hpc_bundle.zip && cd cs6953_p3
#
# In a CPU session (n2c48m24, 1 hour), so no GPU bills while things download:
#   bash hpc/submit.sh setup      once: Python venv on scratch with torch, pyyaml, matplotlib, pytest (a few minutes)
#   bash hpc/submit.sh check      environment, tests, the hair runs still to do, sbatch dry run, usage
#
# Then, in an A100 (c12m85-a100-1) or L4 (g2-standard-12) Jupyter session:
#   bash hpc/submit.sh run [--keep]   starts hpc/pack.sh under nohup on this session's GPU: trains the 9 hair runs,
#                                 scores them and packs the results. When it succeeds the session is cancelled so
#                                 the GPU stops billing (--keep leaves it open). Closing the browser tab is safe. If
#                                 the session ends early, open a new one and 'run' again: finished runs are skipped
#                                 and unfinished ones resume from their last checkpoint (every 2,000 steps).
#   bash hpc/submit.sh submit     the fallback, from the CPU session: sbatch with requeue. Check 'sacct -D -j <id>'
#                                 after 15 min; repeated REQUEUED rows with no log mean the node never booted.
#   bash hpc/submit.sh status     the last progress line of every hair run and scoring step, the GPU, your jobs
#   bash hpc/submit.sh results    pack what is finished so far into results/ for download
#   bash hpc/submit.sh stop       stop the pack and every run it started, in this session
set -euo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"
cd "$P3_DIR"
mkdir -p "$HPC_DIR/logs" results

pick_python() {   # a Python 3.10+ already on this machine: next to Jupyter, or on PATH
    local cands=() j line
    if j=$(command -v jupyter 2> /dev/null); then
        line=$(head -1 "$j")
        line=${line#\#!}
        set -- $line
        [ "$(basename "${1:-}")" = env ] && shift
        [ -n "${1:-}" ] && cands+=("$1")
    fi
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

todo() {   # hair runs without a final model
    "$PY" -m nedo_lc.sweep --list --experiment hair | awk '{print $2}' | while read -r r; do
        [ -f "runs/$r/model.pt" ] || echo "$r"
    done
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
                # No usable Python on the node: fetch uv, a single static binary, and let it install a standalone
                # Python 3.12 on scratch. Nothing outside $UV_DIR is touched.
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
        echo "installing torch (2.9 or newer, for Muon), pyyaml, matplotlib, pytest into $ENV_DIR"
        if [ -x "$UV_DIR/uv" ]; then
            UV_CACHE_DIR="$UV_DIR/cache" "$UV_DIR/uv" pip install --python "$PY" "torch>=2.9" pyyaml matplotlib pytest
        else
            "$PY" -m pip install --upgrade pip
            "$PY" -m pip install --no-cache-dir --progress-bar on "torch>=2.9" pyyaml matplotlib pytest
        fi
        "$PY" -c "import sys, torch; print('python', sys.version.split()[0], '| torch', torch.__version__, '| CUDA build', torch.version.cuda, '| Muon', hasattr(torch.optim, 'Muon'))"
        ;;
    check)
        echo "host $(hostname)   scratch $SCRATCH_ROOT   env $ENV_DIR   lanes $LANES"
        df -h "$SCRATCH_ROOT" | tail -1
        "$PY" -c "import torch; print('torch', torch.__version__, '| GPU here:', torch.cuda.is_available(), '| Muon', hasattr(torch.optim, 'Muon'))"
        "$PY" -m pytest -q tests/test_hair.py 2>&1 | tail -1
        echo "hair runs to do: $(todo | tr '\n' ' ')"
        echo "--- sbatch dry run (nothing is queued)"
        (clear_slurm_env; cd "$HPC_DIR" && sbatch --test-only -A "$ACCOUNT" -p "$PARTITION" pack.sh 2>&1 | tail -1) || true
        echo "--- usage on $ACCOUNT"
        sshare -A "$ACCOUNT" -u "$USER" -o Account,User,RawUsage,GrpTRESMins%40 2>&1 | head -5 || true
        ;;
    run)
        [ -n "${SLURM_JOB_ID:-}" ] || { echo "not inside a Slurm session: open a GPU Jupyter session on OOD"; exit 1; }
        nvidia-smi -L > /dev/null 2>&1 || { echo "no GPU here: open an A100 or L4 Jupyter session for 'run'"; exit 1; }
        if pgrep -u "$USER" -f "hpc/pack.sh" > /dev/null; then echo "a pack is already running here"; exit 1; fi
        end=1
        [ "${2:-}" = --keep ] && end=0
        out="$HPC_DIR/logs/p3-hair-$SLURM_JOB_ID.out"
        # The session is ended only after a successful pack; after a failure it stays open so the logs can be read.
        P3_HPC_DIR="$HPC_DIR" nohup bash -c '
            bash "$1/pack.sh"
            rc=$?
            echo "$(date -u +%FT%TZ) pack exit code $rc"
            if [ "$rc" = 0 ] && [ "$2" = 1 ]; then echo "ending session $3 so the GPU stops billing"; scancel "$3"; fi
            [ "$rc" = 0 ] || echo "pack FAILED, session left open: see the lines above and runs/hair/<run>.log"
        ' _ "$HPC_DIR" "$end" "$SLURM_JOB_ID" >> "$out" 2>&1 &
        echo "running the hair job in session $SLURM_JOB_ID (pid $!); still to train: $(todo | tr '\n' ' ')"
        echo "session ends after success: $([ $end = 1 ] && echo yes || echo no)"
        echo "Follow:    tail -f $out"
        echo "Progress:  bash hpc/submit.sh status"
        echo "Stop:      bash hpc/submit.sh stop"
        ;;
    submit)
        clear_slurm_env
        cd "$HPC_DIR"
        sbatch --test-only -A "$ACCOUNT" -p "$PARTITION" pack.sh 2>&1 | tail -1
        j=$(sbatch --parsable -A "$ACCOUNT" -p "$PARTITION" --export=ALL,P3_HPC_DIR="$HPC_DIR" pack.sh)
        echo "job $j: follow with  tail -f $HPC_DIR/logs/p3-hair-$j.out"
        echo "Boot check after 15 min:  sacct -D -j $j   (repeated REQUEUED rows with no log: scancel -n p3-hair, use 'run')"
        echo "Cancel:  scancel -n p3-hair   (never scancel -u, which also ends this Jupyter session)"
        ;;
    status)
        for log in runs/hair/*.log; do
            [ -f "$log" ] || { echo "no hair run started yet"; break; }
            r=$(basename "$log" .log)
            if [ -f "runs/hair/$r/model.pt" ]; then echo "$r: DONE"
            else echo "$r: $(grep -E '^(step=|resumed|Traceback|[A-Za-z]*Error)' "$log" | tail -1 | cut -c1-200)"; fi
        done
        for d in bench sim_h300 sim_h1000 video; do
            [ -d "results/hair/$d" ] || continue
            [ -f "results/hair/$d/DONE" ] && echo "score $d: DONE" || echo "score $d: $(tail -1 "results/hair/$d/stdout.log" 2> /dev/null | cut -c1-160)"
        done
        f=$(ls -t "$HPC_DIR"/logs/gpu-*.csv 2> /dev/null | head -1 || true)
        [ -n "$f" ] && echo "GPU (time, util %, mem util %, MiB used, MiB total): $(tail -n 1 "$f")"
        pgrep -u "$USER" -f "hpc/pack.sh" > /dev/null && echo "pack: running" || echo "pack: not running"
        squeue -u "$USER" 2> /dev/null || true
        ;;
    results)
        f="results/p3_hair_$(date -u +%m%d-%H%M).tar.gz"
        tar czf "$f" --exclude=checkpoint.pt runs/hair $( [ -d results/hair ] && echo results/hair ) hpc/logs
        echo "results: $P3_DIR/$f ($(du -h "$f" | cut -f1)); on the Mac: tar xzf $(basename "$f") -C \"Project 3\""
        ;;
    stop)
        pkill -u "$USER" -f "hpc/pack.sh" || true
        pkill -u "$USER" -f "nedo_lc.sweep" || true
        pkill -u "$USER" -f "nedo_lc.hair_eval" || true
        echo "stopped; unfinished training resumes from its last checkpoint on the next 'run'"
        ;;
    *)
        sed -n '2,24p' "$0"
        exit 1
        ;;
esac
