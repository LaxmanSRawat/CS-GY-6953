# Shared settings for the Project 2 HPC scripts, sourced by submit.sh and pack.sh.
# The bundle unzips to /scratch/$USER/cs6953_p2 (any folder works; paths follow this file's location).
HPC_DIR="${P2_HPC_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
P2_DIR="$(dirname "$HPC_DIR")"
ACCOUNT="${P2_ACCOUNT:-cs_gy_6923-2026fa}"        # the account accepted for this course (Project 1, 2026-11-04; HW3)
PARTITION="${P2_PARTITION:-c12m85-a100-1}"        # one A100 40 GB, 12 vCPUs
SCRATCH_ROOT="${SCRATCH:-/scratch/$USER}"
ENV_DIR="${P2_ENV:-$SCRATCH_ROOT/p2_env}"         # Python venv made by 'submit.sh setup'
PY="${P2_PY:-$ENV_DIR/bin/python}"
UV_DIR="$SCRATCH_ROOT/uv"                         # uv and its standalone Python (HW3 installed it), if the node has no 3.10+
QUEUE="${P2_QUEUE:-$HPC_DIR/queue.txt}"           # the runs to do, one per line
LANES="${P2_LANES:-4}"                            # runs sharing the GPU at once (5 runs with v3 prompts ran out of 40 GB)
export HF_HOME="${HF_HOME:-$SCRATCH_ROOT/hf_cache}"   # model weights on scratch (shared with HW3 Q3)
