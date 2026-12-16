#!/bin/bash
#SBATCH --job-name=check_mixture_data
#SBATCH --account=project_462001516
#SBATCH --partition=small
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -o ../../logs/%x_%j.out
#SBATCH -e ../../logs/%x_%j.err

# Check the tokenized training data of a mixture (made by build_mixture_data.sh) against
# the planned mixture: counts the tokens of every topic x format pair from the Megatron .idx
# files and the selection's .labels.tsv files, and fails if the training split (99% of the
# documents) holds fewer tokens than the mixture's train_tokens. See
# scripts/data_analysis/check_mixture_data.py.
#
# How to run on LUMI (submit from this directory so relative log paths resolve):
#   cd /scratch/project_462001516/users/tarkkaot/MultilingualWebOrganizer/hpc/lumi
#   sbatch check_mixture_data.sh deu_Latn [mixture]
#   MIXTURE_CORPUS=clean-noisy sbatch check_mixture_data.sh eus_Latn both-2B-e6
# mixture defaults to "both". MIXTURE_CORPUS is the corpus the mixture was computed over, as
# in build_mixture_data.sh (default: HPLT_COLLECTION, default clean); a corpus of several
# collections is checked over the data of all of them.
#
# Output: results/mixtures/hplt-4.0-<corpus>/<language>/<mixture>.tokens.json; the planned and
# realized topic and format token shares are printed as tables in the job's .err log.
# Single-threaded; it reads the labels files (~7 GB for German) once.

set -euo pipefail

usage="usage: sbatch check_mixture_data.sh <language, e.g. deu_Latn> [mixture]"
language="${1:?$usage}"
[[ "$language" =~ ^[a-z]{3}_[A-Z][a-z]{3}$ ]] || { echo "Not an HPLT language code: '$language'; $usage" >&2; exit 1; }
mixture_name="${2:-both}"

source /scratch/project_462001516/users/tarkkaot/MultilingualWebOrganizer/hpc/lumi/classify_hplt_common.sh

corpus="${MIXTURE_CORPUS:-$collection}"
mixture="$base_dir/results/mixtures/hplt-4.0-$corpus/$language/$mixture_name.json"
data_root="$base_dir/data/megatron/oellm-v1-256k/hplt-4.0-$corpus-$mixture_name"
# The data directories, laid out as build_mixture_data.sh writes them: one per collection of
# the corpus when it has several.
IFS=- read -r -a corpus_collections <<< "$corpus"
megatron_dirs=()
selection_dirs=()
for c in "${corpus_collections[@]}"; do
    [[ "$c" =~ ^(clean|noisy|poor)$ ]] || { echo "Unknown collection '$c' in MIXTURE_CORPUS '$corpus'" >&2; exit 1; }
    if (( ${#corpus_collections[@]} == 1 )); then
        subdir="$language"
    else
        subdir="$language/$c"
    fi
    megatron_dirs+=("$data_root/$subdir")
    selection_dirs+=("$data_root/selection/$subdir")
done
[[ -f "$mixture" ]] || { echo "No mixture $mixture" >&2; exit 1; }

echo "Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date)"
echo "Language: $language; mixture: $mixture; data: ${megatron_dirs[*]}"

load_container_modules

srun singularity run -B /scratch/project_462001516 "$SIF" python \
    "$base_dir/scripts/data_analysis/check_mixture_data.py" \
    --mixture "$mixture" \
    --megatron_dir "${megatron_dirs[@]}" \
    --selection_dir "${selection_dirs[@]}" \
    --output "$base_dir/results/mixtures/hplt-4.0-$corpus/$language/$mixture_name.tokens.json"

echo "Done at $(date)"
