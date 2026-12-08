#!/bin/bash
# Inventory for the brain-state video: where the voxel/vertex BOLD, masks,
# confounds, censor files and per-TR state labels are. Read-only.
#
#   cd /project/6008063/tamires/DecomposingfMRI
#   sbatch tools/state_video/find_data.sbatch
#   # then send back slurm_logs/state_video_inventory_<jobid>.out
#
# Optional: ATLAS, WINDOW_S, STATES override the defaults (the final model).
#SBATCH --job-name=state_video_inventory
#SBATCH --account=rpp-aevans-ab
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=slurm_logs/state_video_inventory_%j.out
#SBATCH --error=slurm_logs/state_video_inventory_%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"

_ENV_SH="slurm/env.sh"
[[ -f "$_ENV_SH" ]] && source "$_ENV_SH"

if [[ -n "${FMRIDECOMP_SIF:-}" ]]; then
  module load apptainer 2>/dev/null || module load apptainer/1.3.5
  BINDS="${FMRIDECOMP_BINDS:-/project,/scratch,/home}"
  RUN=(apptainer exec --bind "${BINDS}" --pwd "${PWD}" "${FMRIDECOMP_SIF}" python)
else
  module load python/3.11 scipy-stack
  source "${FMRIDECOMP_VENV:-$HOME/venvs/fmridecomp}/bin/activate"
  RUN=(python)
fi

"${RUN[@]}" tools/state_video/find_data.py \
  config/ds002837.yaml config/cneuromod_friends.yaml config/camcan.yaml config/hcp7t.yaml \
  --atlas "${ATLAS:-yeo7}" --window-s "${WINDOW_S:--1}" --states "${STATES:-ThresholdCluster_umap3_8}"

# Disk quota, so the video job is sized against what is free.
diskusage_report 2>/dev/null || quota -s 2>/dev/null || true
