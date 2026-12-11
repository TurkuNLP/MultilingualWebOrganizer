#!/bin/bash
#SBATCH --job-name=language_domain_confidence
#SBATCH --account=project_2020507
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -o ../../logs/%x_%j.out
#SBATCH -e ../../logs/%x_%j.err

# Summarise website domains and Qwen's confidence per language for one HPLT collection with
# scripts/data_analysis/language_domain_confidence.py, for
# notebooks/clean_language_label_differences.ipynb (sections on domains and confidence).
# Reads the train, validation and test splits of the topic and format hplt-finetune datasets
# (the text column only for its length).
# How to run on Roihu (submit from a Roihu-CPU login node, from this directory):
#   cd /scratch/project_2020507/users/tarkkaot/MultilingualWebOrganizer/hpc/roihu
#   sbatch language_domain_confidence.sh [source] [language_domain_confidence.py args]
# e.g. the clean collection (the default):
#   sbatch language_domain_confidence.sh clean_random
#
# Output: results/statistics/language_domain_confidence/<source>/
#   (domain_label_sums.parquet, documents.parquet, summary.json)
# CPU only: the python-data module (numpy, pyarrow) on the x86 CPU nodes.

set -euo pipefail

source="${1:-clean_random}"
shift || true

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"

module purge
module load python-data

base_dir="/scratch/project_2020507/users/tarkkaot/MultilingualWebOrganizer"
output_dir="$base_dir/results/statistics/language_domain_confidence/$source"
echo "source=$source output_dir=$output_dir"

python "$base_dir/scripts/data_analysis/language_domain_confidence.py" \
    --topic_dataset "$base_dir/results/datasets/topic/hplt-finetune" \
    --format_dataset "$base_dir/results/datasets/format/hplt-finetune" \
    --source "$source" \
    --output_dir "$output_dir" \
    "$@"
echo "Done at $(date)"
