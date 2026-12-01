#!/bin/bash
#SBATCH --job-name=livip3d-profile
#SBATCH --partition=gpu_short
#SBATCH --account=perun26012552
#SBATCH --qos=perun26012552
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=env/logs/profile_%j.out
#
# Per-stage latency breakdown (tools/profile_stages.py) of the models in the
# latency table, with the LiDAR branch split into voxelization, pillar encoder,
# scatter to BEV, 2D backbone and neck, and the camera branch timed as a whole.
# The runs go one after another on the same GPU so their numbers compare.
# Submit from the repo root:
#
#   sbatch env/profile_voxelize.sbatch
#
# The profiler synchronises the GPU around every timed stage, so its totals sit
# a little above the latency table; compare the stages, not the totals.
set -euo pipefail

REPO=${SLURM_SUBMIT_DIR:-$(pwd)}
cd "$REPO"
source env/requirements/activate.sh

W=work_dirs/perun/non-augmented
S1_5=$W/s1_lidar_only_b8_nsweep5_strided
S1_10=$W/s1_lidar_only_b8
S2=$W/s2_smca_noguide_b8

echo "host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
date

run() {  # label work_dir checkpoint [profiler args...]
    local label=$1 dir=$2 ckpt=$3
    shift 3
    echo
    echo "################ $label"
    # the config mmdet dumped next to the weights, so the model matches them
    python tools/profile_stages.py --config "$(ls "$dir"/*.py | head -1)" \
        --checkpoint "$dir/$ckpt" --num-warmup 30 --num-timed 200 "$@" \
        || echo "!!!!!!!! $label FAILED"
}

# the latency table's protocol: the first val frame, replayed
run "S1 LiDAR only, 5 sweeps (strided) | fixed frame"  "$S1_5"  epoch_13.pth --fixed-input
run "S1 LiDAR only, 10 sweeps | fixed frame"           "$S1_10" epoch_14.pth --fixed-input
run "S2 + SMCA camera | fixed frame"                   "$S2"    epoch_5.pth  --fixed-input

# the atomic (non-deterministic) voxelization, for its timing only: it keeps
# different points in crowded pillars than the models were trained with
run "S1 LiDAR only, 5 sweeps (strided) | fixed frame | deterministic=False" "$S1_5" epoch_13.pth \
    --fixed-input --cfg-options model.pts_voxel_layer.deterministic=False
run "S1 LiDAR only, 10 sweeps | fixed frame | deterministic=False" "$S1_10" epoch_14.pth \
    --fixed-input --cfg-options model.pts_voxel_layer.deterministic=False

# real val frames, to check that the replayed frame is not an unusual one
run "S1 LiDAR only, 5 sweeps (strided) | val frames"   "$S1_5"  epoch_13.pth
run "S1 LiDAR only, 10 sweeps | val frames"            "$S1_10" epoch_14.pth

date
