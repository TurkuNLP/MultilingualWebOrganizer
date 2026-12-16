#!/bin/bash
#SBATCH --job-name=build_mixture_data_serial
#SBATCH --account=project_462001516
#SBATCH --partition=debug
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=80G
#SBATCH -o ../../logs/%x_%j.out
#SBATCH -e ../../logs/%x_%j.err

# Run build_mixture_data.sh's array tasks one after another in a single job, for small
# languages whose whole build takes minutes: the debug partition allows one job per user, so
# an array cannot use it. Goes through every mixture given, and for each through every
# collection of MIXTURE_CORPUS (e.g. clean-noisy: clean, then noisy) and every file of the
# collection. A task whose output is complete exits at once, so when the job hits the time
# limit, submit it again with the same command: it continues where it stopped (a task cut off
# mid-way is redone). The job's log ends with "All tasks complete" when nothing is left.
#
# How to run on LUMI (submit from this directory so relative log paths resolve):
#   cd /scratch/project_462001516/users/tarkkaot/MultilingualWebOrganizer/hpc/lumi
#   MIXTURE_CORPUS=clean-noisy sbatch build_mixture_data_serial.sh eus_Latn both-2B-e6 all
# Do not run it while an array of build_mixture_data.sh for the same mixture and language
# runs (or may start): two tasks writing the same file would spoil each other's output.
#
# Output: as build_mixture_data.sh.

set -euo pipefail

base_dir="/scratch/project_462001516/users/tarkkaot/MultilingualWebOrganizer"
build_script="$base_dir/hpc/lumi/build_mixture_data.sh"

usage="usage: MIXTURE_CORPUS=<corpus> sbatch build_mixture_data_serial.sh <language> <mixture> [<mixture> ...]"
language="${1:?$usage}"
shift
(( $# > 0 )) || { echo "$usage" >&2; exit 1; }
mixtures=("$@")
corpus="${MIXTURE_CORPUS:?set MIXTURE_CORPUS, e.g. clean or clean-noisy; $usage}"
IFS=- read -r -a collections <<< "$corpus"

echo "Job ${SLURM_JOB_ID:?submit with sbatch} on $(hostname) at $(date)"
echo "Language: $language; mixtures: ${mixtures[*]}; corpus: $corpus"

for mixture in "${mixtures[@]}"; do
    for collection in "${collections[@]}"; do
        # The list mode prints one "index file" line per array task to stdout and checks that
        # the mixture and the classifier output exist.
        tasks="$(HPLT_COLLECTION="$collection" MIXTURE_CORPUS="$corpus" bash "$build_script" list "$language" "$mixture" 2>/dev/null | wc -l)" || true
        if (( tasks == 0 )); then
            # Run it again to show the error.
            HPLT_COLLECTION="$collection" MIXTURE_CORPUS="$corpus" bash "$build_script" list "$language" "$mixture" >/dev/null
            echo "No tasks for $language $mixture ($collection)" >&2
            exit 1
        fi
        for (( task = 0; task < tasks; task++ )); do
            echo "=== $mixture $collection task $task/$((tasks - 1)) at $(date)"
            HPLT_COLLECTION="$collection" MIXTURE_CORPUS="$corpus" \
                SLURM_ARRAY_JOB_ID="$SLURM_JOB_ID" SLURM_ARRAY_TASK_ID="$task" \
                bash "$build_script" "$language" "$mixture"
        done
    done
done

echo "All tasks complete at $(date)"
