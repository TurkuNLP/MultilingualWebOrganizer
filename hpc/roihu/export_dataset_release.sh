#!/bin/bash
#SBATCH --job-name=export_dataset_release
#SBATCH --account=project_2020507
#SBATCH --partition=small
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -o ../../logs/%x_%j.out
#SBATCH -e ../../logs/%x_%j.err

# Export the HPLT-WebOrganizer training data (topic + format hplt-finetune datasets) as the
# Hugging Face dataset release, with scripts/data_processing/export_dataset_release.py:
# data/<language code>/<split>.parquet, removed_duplicates.tsv and the dataset card as README.md.
# Validation and test pages that duplicate a training page are left out (listed in
# removed_duplicates.tsv); "Bad example" is released as "Incoherent".
# How to run on Roihu (submit from this directory so relative log paths resolve):
#   cd /scratch/project_2020507/users/tarkkaot/MultilingualWebOrganizer/hpc/roihu
#   sbatch export_dataset_release.sh [export_dataset_release.py args]
# A quick test on the validation split (73k pages):
#   sbatch --partition=test --time=00:15:00 export_dataset_release.sh --splits validation \
#       --output_dir ../../results/datasets/release/test-validation \
#       --summary ../../results/statistics/dataset_release/test-validation.json
#
# Output: results/datasets/release/HPLT-WebOrganizer-data/ (about 9 GB) and the summary
# results/statistics/dataset_release/summary.json, unless --output_dir / --summary are given.
# The script refuses to overwrite: remove an earlier output folder (and any .partial folder
# left by a failed run) first.
# CPU only: runs on the (x86) CPU nodes with the python-data module, which has numpy and pyarrow
# (all the script needs besides the standard library). Submit from a Roihu-CPU login node.
# Memory: one language's rows at a time plus the 7.3M page IDs, a few GB.
# Expected time: about 10-30 minutes, mostly reading 25 GB of Arrow files and compressing the text.

set -euo pipefail

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"

module purge
module load python-data

base_dir="/scratch/project_2020507/users/tarkkaot/MultilingualWebOrganizer"
python_script="$base_dir/scripts/data_processing/export_dataset_release.py"
output_dir="$base_dir/results/datasets/release/HPLT-WebOrganizer-data"
summary="$base_dir/results/statistics/dataset_release/summary.json"
readme="$base_dir/docs/HuggingFace/hplt_weborganizer_data_hf_readme.md"

echo "Arguments: $*"
python -c "import pyarrow, numpy; print('pyarrow', pyarrow.__version__, 'numpy', numpy.__version__)"

# Relative paths in the arguments are relative to this directory (hpc/roihu). A later
# --output_dir, --summary or --readme in the arguments replaces the default.
python "$python_script" \
    --output_dir "$output_dir" \
    --summary "$summary" \
    --readme "$readme" \
    "$@"
