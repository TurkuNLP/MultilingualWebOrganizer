#!/bin/bash
#SBATCH --job-name=extract_near_other
#SBATCH --account=project_2020507
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -o ../../logs/%x_%j.out
#SBATCH -e ../../logs/%x_%j.err

# Rank Other in the topic and format label distributions of every document of a split of
# hplt-finetune, and extract the documents where the labeller was unsure (top label's
# probability below 0.5) and Other was the second or third most probable label, with
# scripts/data_analysis/extract_near_other_documents.py. Read by
# notebooks/near_other_documents.ipynb.
# How to run on Roihu (submit from a Roihu-CPU login node, from this directory so relative
# log paths resolve):
#   cd /scratch/project_2020507/users/tarkkaot/MultilingualWebOrganizer/hpc/roihu
#   sbatch extract_near_other_documents.sh [extract_near_other_documents.py args]
# e.g. to replace an earlier output:
#   sbatch extract_near_other_documents.sh --overwrite
#
# Output: results/statistics/near_other/ (ranks.parquet: every document's top three labels
# and Other's probability and rank; documents.parquet: the selected documents with their
# texts; metadata.json), unless --output_dir is given.
# CPU only: runs on the (x86) CPU nodes with the python-data module, which has numpy and
# pyarrow (all the script needs besides the standard library). Single process: the time
# goes into reading the datasets (about 25 GB of the topic dataset, plus the IDs and labels
# of the format dataset); expected a few minutes. The validation split (73k documents) took
# 1.5 minutes over sshfs.

set -euo pipefail

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"

module purge
module load python-data

base_dir="/scratch/project_2020507/users/tarkkaot/MultilingualWebOrganizer"
python_script="$base_dir/scripts/data_analysis/extract_near_other_documents.py"

echo "Arguments: $*"

# A later --output_dir or --split in the arguments replaces the default.
python "$python_script" \
    --topic_dataset "$base_dir/results/datasets/topic/hplt-finetune" \
    --format_dataset "$base_dir/results/datasets/format/hplt-finetune" \
    --output_dir "$base_dir/results/statistics/near_other" \
    "$@"

echo "Finished at $(date)"
