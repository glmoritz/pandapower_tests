#!/bin/bash
# Training job for the LABIC cluster.  Submit FROM THE PROJECT FOLDER in your home:
#
#   cd ~/duilio-rl
#   sbatch labic/train.sbatch --stage 1 --steps 2000000 --name my_run
#
# Test first on the debug queue (2 CPUs, 3 GB, max 4 h):
#   sbatch --partition=debug --cpus-per-task=2 --mem=3G --time=00:20:00 \
#          labic/train.sbatch --stage 1 --steps 20000 --evals 1 --name test
#
# Our training runs on CPUs (the power flow is the slow part), so we use the
# l40s queue WITHOUT --gres: no GPU is reserved and none is needed.
#SBATCH --job-name=duilio-rl
#SBATCH --partition=l40s
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
IMAGE="${DUILIO_IMAGE:-$HOME/images/duilio-rl.sif}"
echo "node $(hostname), ${SLURM_CPUS_PER_TASK} CPUs, image ${IMAGE}, args: $*"

apptainer exec --env PYTHONNOUSERSITE=1 --pwd "$SLURM_SUBMIT_DIR" --bind "$SLURM_SUBMIT_DIR" "$IMAGE" \
    python3 -m students_rl.train --envs "$SLURM_CPUS_PER_TASK" "$@"
