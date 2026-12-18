#!/bin/bash
# Keep the gpumedium queue filled with the WO-mix extra and no-leak evaluation arrays.
#
# Not a batch job: run it on a login node, e.g. in tmux. It submits the arrays listed
# below in order, each as soon as the user's gpumedium jobs (array tasks counted one by
# one, as Slurm counts them against the limit) leave room for all of its tasks under the
# per-user limit of 100 submitted jobs, and exits after the last one. Slurm's own limit of
# 50 running jobs per user decides how many run at once, so the arrays are not throttled.
# Every submission and its job ID go to logs/fill_eval_queue_<time>.log.
#
# Usage:
#   DRY_RUN=1 bash fill_eval_queue.sh   # print the plan, submit nothing
#   bash fill_eval_queue.sh
#
# Optional environment variables:
#   MAX_SUBMITTED  (default 100)  POLL_SECONDS (default 120)  MAX_FAILURES (default 10)

set -euo pipefail

repo="/scratch/project_2020507/users/tarkkaot/MultilingualWebOrganizer"
results="$repo/results"
max_submitted="${MAX_SUBMITTED:-100}"
poll_seconds="${POLL_SECONDS:-120}"
max_failures="${MAX_FAILURES:-10}"
dry_run="${DRY_RUN:-0}"
logfile="$repo/logs/fill_eval_queue_$(date +%Y%m%d_%H%M%S).log"

eus_env="MODELS_ROOT=$results/models/pretraining/0.1B-WO-mix OUTPUT_ROOT=$results/evals/pretraining/0.1B-WO-mix"

# tasks | environment | sbatch options and script arguments (no spaces inside any item)
submissions=(
    "48|SUITE=extra|--array=0-47 --time=01:00:00 eval_pretrained_lm.sh deu deu_Latn/all deu_Latn_base/all"
    "48|SUITE=noleak|--array=0-47 --time=00:30:00 eval_pretrained_lm.sh deu deu_Latn/all deu_Latn_base/all"
    "48|SUITE=extra|--array=0-47 --time=01:00:00 eval_pretrained_lm.sh spa spa_Latn/all spa_Latn_base/all"
    "48|SUITE=noleak|--array=0-47 --time=00:30:00 eval_pretrained_lm.sh spa spa_Latn/all spa_Latn_base/all"
    "48|SUITE=extra|--array=0-47 --time=01:00:00 eval_pretrained_lm.sh hun hun_Latn/all hun_Latn_base/all"
    "48|SUITE=noleak|--array=0-47 --time=00:30:00 eval_pretrained_lm.sh hun hun_Latn/all hun_Latn_base/all"
    "24|SUITE=extra|--array=0-23 --time=00:30:00 eval_pretrained_lm.sh fin fin_Latn/all fin_Latn_base/all"
    "24|SUITE=noleak|--array=0-23 --time=00:30:00 eval_pretrained_lm.sh fin fin_Latn/all fin_Latn_base/all"
    "32|SUITE=noleak $eus_env|--array=0-31 --time=00:30:00 eval_pretrained_lm.sh eus eus_Latn/all eus_Latn_base/all"
    "32|SUITE=extra $eus_env|--array=0-31 --time=01:00:00 eval_pretrained_lm.sh eus eus_Latn/all eus_Latn_base/all"
)

# sbatch passes the environment on to the job, so a leftover LIMIT would turn every array
# into a test run, and a leftover MODELS_ROOT/OUTPUT_ROOT would point all languages at one model size.
for name in LIMIT SUITE MODELS_ROOT OUTPUT_ROOT; do
    if [[ -n "${!name:-}" ]]; then
        echo "$name is set in this shell ($name=${!name}); unset it first: unset $name" >&2
        exit 1
    fi
done

# eval_pretrained_lm.sh writes its logs relative to the submission directory (../../logs).
cd "$repo/hpc/roihu"

log() {
    echo "$(date '+%F %T') $*" | tee -a "$logfile"
}

if [[ "$dry_run" == 1 ]]; then
    for entry in "${submissions[@]}"; do
        IFS='|' read -r size envs args <<<"$entry"
        echo "[$size tasks] env $envs sbatch --parsable $args"
    done
    exit 0
fi

log "Host $(hostname); ${#submissions[@]} arrays to submit; limit $max_submitted jobs; polling every ${poll_seconds}s"
i=0
failures=0
while (( i < ${#submissions[@]} )); do
    IFS='|' read -r size envs args <<<"${submissions[$i]}"
    if ! queue=$(squeue --me --array --noheader --partition=gpumedium --format=%i); then
        log "squeue failed; retrying in ${poll_seconds}s"
        sleep "$poll_seconds"
        continue
    fi
    queued=$(grep -c . <<<"$queue" || true)
    if (( queued + size > max_submitted )); then
        sleep "$poll_seconds"
        continue
    fi
    # $envs and $args are split into words on purpose (see the list above).
    # shellcheck disable=SC2086
    if output=$(env $envs sbatch --parsable $args 2>&1); then
        log "Submitted $((i + 1))/${#submissions[@]} as job $output ($queued jobs queued before): $envs sbatch $args"
        i=$((i + 1))
        failures=0
    else
        failures=$((failures + 1))
        log "sbatch failed ($failures/$max_failures): $output"
        if (( failures >= max_failures )); then
            log "Giving up; $((i)) of ${#submissions[@]} arrays submitted"
            exit 1
        fi
    fi
    sleep "$poll_seconds"
done
log "All ${#submissions[@]} arrays submitted."
