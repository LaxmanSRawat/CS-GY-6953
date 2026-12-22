# Shared settings for the Project 3 hair scripts on NYU HPC, sourced by submit.sh and pack.sh.
# The bundle unzips to /scratch/$USER/cs6953_p3 (any folder works; paths follow this file's location).
HPC_DIR="${P3_HPC_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
P3_DIR="$(dirname "$HPC_DIR")"
ACCOUNT="${P3_ACCOUNT:-cs_gy_6923-2026fa}"       # the account accepted for this course (Project 1, 2026-11-04)
PARTITION="${P3_PARTITION:-c12m85-a100-1}"       # one A100 40 GB, 12 vCPUs; g2-standard-12 is an L4
SCRATCH_ROOT="${SCRATCH:-/scratch/$USER}"
ENV_DIR="${P3_ENV:-$SCRATCH_ROOT/p3_env}"        # Python venv made by 'submit.sh setup'
PY="${P3_PY:-$ENV_DIR/bin/python}"
UV_DIR="$SCRATCH_ROOT/uv"                        # uv and its standalone Python, if the node has no Python 3.10+
LANES="${P3_LANES:-9}"                           # hair runs trained at once on one GPU (the 9 runs are small)
