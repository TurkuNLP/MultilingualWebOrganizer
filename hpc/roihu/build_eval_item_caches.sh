#!/bin/bash
#SBATCH --job-name=build_eval_item_caches
#SBATCH --account=project_2020507
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH -o ../../logs/%x_%j.out
#SBATCH -e ../../logs/%x_%j.err

# Build the per-item caches of the WO-mix evaluation notebooks (notebooks/pretraining_evals_*.ipynb)
# for every checkpoint of both runs of every language, with
# scripts/model_evaluation/build_eval_item_caches.py. Building them reads all --log_samples files
# (about 90 GB), which is slow over the sshfs mount; afterwards the notebooks only read the caches.
# How to run on Roihu (submit from this directory so relative log paths resolve):
#   cd /scratch/project_2020507/users/tarkkaot/MultilingualWebOrganizer/hpc/roihu
#   sbatch build_eval_item_caches.sh                    # all languages
#   sbatch build_eval_item_caches.sh --languages fin    # build_eval_item_caches.py arguments
#
# CPU only: runs on the (x86) CPU nodes with the python-data module (the script needs numpy and
# the standard library). Submit from a Roihu-CPU login node. Memory: each worker holds one
# checkpoint's rows (at most a few hundred MB). Expected time: well under the hour, mostly reading.

set -euo pipefail

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"

module purge
module load python-data

base_dir="/scratch/project_2020507/users/tarkkaot/MultilingualWebOrganizer"
cd "$base_dir"
python scripts/model_evaluation/build_eval_item_caches.py --workers "${SLURM_CPUS_PER_TASK:-8}" "$@"
echo "Finished at $(date)"
