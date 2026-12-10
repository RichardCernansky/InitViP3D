#!/bin/bash
#SBATCH --job-name=livip3d-latency
#SBATCH --partition=gpu_short
#SBATCH --account=perun26012552
#SBATCH --qos=perun26012552
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=env/logs/latency_%j.out
#
# Params and per-frame latency (tools/benchmark_latency_params.py) of every
# model in its MODELS list, one after another on one GPU: first val frame
# replayed (--fixed-input), non-deterministic voxelization. Submit from the
# repo root:
#
#   sbatch env/benchmark_latency.sbatch
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
source env/requirements/activate.sh

echo "host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date

PYTHONPATH=. python tools/benchmark_latency_params.py \
    --fixed-input \
    --cfg-options model.pts_voxel_layer.deterministic=False \
    --out work_dirs/latency_multipoint_voxelnext_nondet.json

date
