#!/bin/bash
#SBATCH --job-name=eval_pretrained_lm
#SBATCH --account=project_2020507
#SBATCH --partition=gpumedium
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 --cpus-per-task=72
#SBATCH --gres=gpu:gh200:1
#SBATCH -o ../../logs/eval_pretrained_lm_%A_%a.out
#SBATCH -e ../../logs/eval_pretrained_lm_%A_%a.err

# Evaluate pretrained HF checkpoints with lm-evaluation-harness (hf backend) on
# a fixed set of standard downstream tasks for one language. German and Spanish
# have the same tasks. Hungarian, Finnish and Basque lack some of them (no
# XNLI, Global MMLU or LAMBADA, Basque excepted for XNLI) and get INCLUDE and,
# for Basque, XStoryCloze instead; Finnish uses FIN-bench v2's GoldenSwag and
# ARC-Challenge because Okapi has no Finnish. See the task sets below.
#
# Usage (submit from this directory so relative log paths resolve):
#   sbatch eval_pretrained_lm.sh <deu|spa|hun|fin|eus> <checkpoint> [<checkpoint> ...]
#
# A <checkpoint> is one of
#   <run>             the final (highest-numbered) checkpoint of the run
#   <run>/iter_NNNN   one checkpoint
#   <run>/all         every checkpoint of the run
# where <run> is a directory under $MODELS_ROOT with HF checkpoints at
# <run>/hf/iter_NNNN/. e.g.
#   sbatch eval_pretrained_lm.sh deu deu_Latn deu_Latn_base
#   sbatch eval_pretrained_lm.sh spa spa_Latn spa_Latn_base
#
# As a job array, task i evaluates only the i-th checkpoint of the expanded
# list, and the array must have exactly one task per checkpoint (checked), e.g.
# every checkpoint of both German runs (24 + 24), at most 16 at a time:
#   sbatch --array=0-47%16 --time=01:00:00 eval_pretrained_lm.sh deu deu_Latn/all deu_Latn_base/all
# The list is printed at the start of every task's log.
#
# Results go to $OUTPUT_ROOT/<lang>/<run>/<iter_NNNN>/{fewshot5,zeroshot}/.
# A setting that already has a full result there is skipped, so a resubmitted
# array only redoes what is missing. Test runs (LIMIT set) go to
# $OUTPUT_ROOT/tests/limit<LIMIT>/... instead, so they never mix with full results.
#
# SUITE=extra runs the tasks added after the main evaluation (see "Extra task
# sets" below) and writes them to {fewshot5_extra,zeroshot_extra}/ instead, so
# the main results stay untouched; adding tasks to an existing setting would not
# run them, because the setting already has a full result. e.g.
#   SUITE=extra sbatch --array=0-47%16 --time=01:00:00 eval_pretrained_lm.sh deu deu_Latn/all deu_Latn_base/all
#
# SUITE=noleak reruns, into fewshot5_noleak/, the 5-shot tasks whose evaluated item
# could appear among its own few-shot examples (see "No-leak task sets" below).
#
# Optional environment variables:
#   MODELS_ROOT  (default: results/models/pretraining/0.4B-WO-mix)
#   OUTPUT_ROOT  (default: results/evals/pretraining/0.4B-WO-mix)
#   SUITE        main (default), extra or noleak
#   LIMIT        documents per task, for a quick test, e.g.
#                LIMIT=20 sbatch --partition=gputest --time=00:15:00 eval_pretrained_lm.sh deu deu_Latn

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "Submit with sbatch (see the comment at the top of $0)." >&2
    exit 1
fi
if [[ $# -lt 2 ]]; then
    echo "usage: sbatch $0 <deu|spa|hun|fin|eus> <checkpoint> [<checkpoint> ...]" >&2
    exit 1
fi

language="$1"
shift
specs=("$@")

base_dir="/scratch/project_2020507/users/tarkkaot/MultilingualWebOrganizer"
env_dir="$base_dir/environments/roihu"
models_root="${MODELS_ROOT:-$base_dir/results/models/pretraining/0.4B-WO-mix}"
output_root="${OUTPUT_ROOT:-$base_dir/results/evals/pretraining/0.4B-WO-mix}"
# Task configs that our lm-eval checkout lacks (FIN-bench v2), see its README.md.
include_path="$base_dir/scripts/model_evaluation/lm_eval_tasks"

# Task sets. The 5-shot tasks are scored by log-likelihood of each choice.
#   hellaswag_xx               Okapi HellaSwag (machine-translated), report acc_norm
#   arc_xx                     Okapi ARC-Challenge (machine-translated), report acc_norm
#   group_goldenswag_multi_cf_fbv2, group_arc_challenge_fi_multi_cf_fbv2
#                              Finnish only: FIN-bench v2 GoldenSwag (1,000 items, corrected
#                              machine translation) and ARC-Challenge (human translation),
#                              each with five Finnish prompts (subtasks _p0 ... _p4); report acc_norm
#   xnli_xx                    XNLI, 3-way NLI, report acc (xnli_eu: HiTZ's Basque XNLI,
#                              evaluated on its 5,010-item test split)
#   belebele_*                 Belebele reading comprehension, letter answers, report acc
#   global_piqa_parallel_*     Global PIQA, parallel split (100 items, noisy), report acc_norm
#   global_mmlu_full_xx        Global MMLU (full), letter answers; expect near chance at 0.4B
#   include_base_44_*          INCLUDE: local exam questions (500-551 items for hun/fin/eus),
#                              letter answers, report acc; expect near chance at 0.4B
# The zero-shot tasks are standardly run without examples:
#   multiblimp_*               MultiBLiMP grammatical minimal pairs (its config pins 0-shot;
#                              only 273 pairs for Basque, 845 for Hungarian)
#   lambada_openai_mt_xx       LAMBADA (machine-translated), last-word prediction
#   xstorycloze_eu             XStoryCloze (Basque), choosing a story's ending; the closest
#                              Basque stand-in for LAMBADA, report acc
#
# Extra task sets (SUITE=extra), added for maximum coverage and to score the
# knowledge tasks by answer text; a language without extra 0-shot tasks skips that setting:
#   m_mmlu_{hu,eu}             Okapi MMLU (machine-translated, 57 subjects in doc["id"]), letter
#                              answers: the MMLU stand-in where Global MMLU has no data
#   xstorycloze_es             XStoryCloze (Spanish), 0-shot as for Basque
#   *_cloze                    Cloze versions of Global MMLU, INCLUDE and Okapi MMLU: the question,
#                              then the word for "answer", scored on each option's text; report
#                              acc_norm. Configs in $include_path/cloze/, generated by
#                              scripts/model_evaluation/generate_cloze_tasks.py
#
# No-leak task sets (SUITE=noleak, 5-shot only). These tasks draw their examples from
# the split they evaluate without setting fewshot_split, and our lm-eval leaves the
# evaluated item out of its own examples only when fewshot_split equals test_split,
# so an item could see itself with its answer. The *_noleak copies set fewshot_split
# and are otherwise identical: INCLUDE (letter answers), Global PIQA and, for Finnish,
# FIN-bench v2 GoldenSwag and ARC. They replace the originals from the main suite;
# German and Spanish INCLUDE run only here. Configs in $include_path/noleak/,
# generated by scripts/model_evaluation/generate_noleak_tasks.py
case "$language" in
    deu)
        fewshot_tasks="hellaswag_de,arc_de,xnli_de,belebele_deu_Latn,global_piqa_parallel_cloze_deu_latn,global_mmlu_full_de"
        zeroshot_tasks="multiblimp_deu,lambada_openai_mt_de"
        extra_fewshot_tasks="global_mmlu_full_de_cloze,include_base_44_german_cloze"
        extra_zeroshot_tasks=""
        noleak_fewshot_tasks="include_base_44_german_noleak,global_piqa_parallel_cloze_deu_latn_noleak"
        ;;
    spa)
        # Global PIQA has three Spanish variants; use the one from Spain.
        fewshot_tasks="hellaswag_es,arc_es,xnli_es,belebele_spa_Latn,global_piqa_parallel_cloze_spa_latn_spai,global_mmlu_full_es"
        zeroshot_tasks="multiblimp_spa,lambada_openai_mt_es"
        extra_fewshot_tasks="global_mmlu_full_es_cloze,include_base_44_spanish_cloze"
        extra_zeroshot_tasks="xstorycloze_es"
        noleak_fewshot_tasks="include_base_44_spanish_noleak,global_piqa_parallel_cloze_spa_latn_spai_noleak"
        ;;
    hun)
        fewshot_tasks="hellaswag_hu,arc_hu,belebele_hun_Latn,global_piqa_parallel_cloze_hun_latn,include_base_44_hungarian"
        zeroshot_tasks="multiblimp_hun"
        extra_fewshot_tasks="m_mmlu_hu,m_mmlu_hu_cloze,include_base_44_hungarian_cloze"
        extra_zeroshot_tasks=""
        noleak_fewshot_tasks="include_base_44_hungarian_noleak,global_piqa_parallel_cloze_hun_latn_noleak"
        ;;
    fin)
        fewshot_tasks="group_goldenswag_multi_cf_fbv2,group_arc_challenge_fi_multi_cf_fbv2,belebele_fin_Latn,global_piqa_parallel_cloze_fin_latn,include_base_44_finnish"
        zeroshot_tasks="multiblimp_fin"
        # No MMLU in Finnish in our lm-eval checkout.
        extra_fewshot_tasks="include_base_44_finnish_cloze"
        extra_zeroshot_tasks=""
        noleak_fewshot_tasks="group_goldenswag_multi_cf_fbv2_noleak,group_arc_challenge_fi_multi_cf_fbv2_noleak,global_piqa_parallel_cloze_fin_latn_noleak,include_base_44_finnish_noleak"
        ;;
    eus)
        fewshot_tasks="hellaswag_eu,arc_eu,xnli_eu,belebele_eus_Latn,global_piqa_parallel_cloze_eus_latn,include_base_44_basque"
        zeroshot_tasks="multiblimp_eus,xstorycloze_eu"
        extra_fewshot_tasks="m_mmlu_eu,m_mmlu_eu_cloze,include_base_44_basque_cloze"
        extra_zeroshot_tasks=""
        noleak_fewshot_tasks="include_base_44_basque_noleak,global_piqa_parallel_cloze_eus_latn_noleak"
        ;;
    *)
        echo "Unknown language '$language' (expected deu, spa, hun, fin or eus)" >&2
        exit 1
        ;;
esac
suite="${SUITE:-main}"
case "$suite" in
    main)
        fewshot_setting="fewshot5"
        zeroshot_setting="zeroshot"
        ;;
    extra)
        fewshot_tasks="$extra_fewshot_tasks"
        zeroshot_tasks="$extra_zeroshot_tasks"
        fewshot_setting="fewshot5_extra"
        zeroshot_setting="zeroshot_extra"
        ;;
    noleak)
        fewshot_tasks="$noleak_fewshot_tasks"
        zeroshot_tasks=""
        fewshot_setting="fewshot5_noleak"
        zeroshot_setting="zeroshot_noleak"
        ;;
    *)
        echo "Unknown SUITE '$suite' (expected main, extra or noleak)" >&2
        exit 1
        ;;
esac
if [[ ! -d "$include_path" ]]; then
    echo "Missing task directory $include_path" >&2
    exit 1
fi

# Expand the specs into checkpoint directories before anything else, so a typo
# or an incomplete checkpoint fails before any GPU time is spent.
check_checkpoint() {
    local checkpoint="$1"
    if [[ ! -f "$checkpoint/config.json" || ! -f "$checkpoint/model.safetensors" ]]; then
        echo "Incomplete HF checkpoint (config.json or model.safetensors missing): $checkpoint" >&2
        exit 1
    fi
}

checkpoint_runs=()    # run name of each checkpoint
checkpoint_iters=()   # iter_NNNN of each checkpoint
for spec in "${specs[@]}"; do
    run="${spec%%/*}"
    which=""
    [[ "$spec" == */* ]] && which="${spec#*/}"
    # iter_[0-9]* leaves out conversions still being written (iter_N.partial).
    mapfile -t available < <(find "$models_root/$run/hf" -mindepth 1 -maxdepth 1 -type d -name 'iter_[0-9]*' ! -name '*.partial' -printf '%f\n' 2>/dev/null | sort)
    if [[ ${#available[@]} -eq 0 ]]; then
        echo "No checkpoints at $models_root/$run/hf/iter_*/" >&2
        exit 1
    fi
    case "$which" in
        "")    selected=("${available[-1]}") ;;
        all)   selected=("${available[@]}") ;;
        iter_*)
            if [[ ! -d "$models_root/$run/hf/$which" ]]; then
                echo "No checkpoint $models_root/$run/hf/$which" >&2
                exit 1
            fi
            selected=("$which") ;;
        *)
            echo "Bad checkpoint '$spec' (expected <run>, <run>/iter_NNNN or <run>/all)" >&2
            exit 1 ;;
    esac
    for iter in "${selected[@]}"; do
        check_checkpoint "$models_root/$run/hf/$iter"
        checkpoint_runs+=("$run")
        checkpoint_iters+=("$iter")
    done
done

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "Checkpoints (${#checkpoint_runs[@]}):"
for i in "${!checkpoint_runs[@]}"; do
    echo "  $i ${checkpoint_runs[$i]}/${checkpoint_iters[$i]}"
done

# In a job array, evaluate only this task's checkpoint.
indices=("${!checkpoint_runs[@]}")
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    if [[ "${SLURM_ARRAY_TASK_MIN}" -ne 0 || "${SLURM_ARRAY_TASK_MAX}" -ne $(( ${#checkpoint_runs[@]} - 1 )) ]]; then
        echo "The array is ${SLURM_ARRAY_TASK_MIN}-${SLURM_ARRAY_TASK_MAX}, but there are ${#checkpoint_runs[@]} checkpoints: submit with --array=0-$(( ${#checkpoint_runs[@]} - 1 ))" >&2
        exit 1
    fi
    indices=("$SLURM_ARRAY_TASK_ID")
    echo "Array task $SLURM_ARRAY_TASK_ID: ${checkpoint_runs[$SLURM_ARRAY_TASK_ID]}/${checkpoint_iters[$SLURM_ARRAY_TASK_ID]}"
fi

limit_args=()
results_root="$output_root"
if [[ -n "${LIMIT:-}" ]]; then
    limit_args=(--limit "$LIMIT")
    results_root="$output_root/tests/limit$LIMIT"
fi

echo "Language: $language"
echo "Suite: $suite (settings $fewshot_setting, $zeroshot_setting)"
echo "5-shot tasks: ${fewshot_tasks:-(none)}"
echo "0-shot tasks: ${zeroshot_tasks:-(none)}"
echo "Output root: $results_root"
if [[ -n "${LIMIT:-}" ]]; then
    echo "LIMIT=$LIMIT (test run, not a full evaluation)"
fi

# True if a setting already has a full result (lm-eval writes
# <output_path>/<model>/results_<time>.json and records "limit": null for a full run).
has_full_result() {
    local output_path="$1"
    [[ -z "${LIMIT:-}" ]] || return 1
    local files
    files=$(compgen -G "$output_path/*/results_*.json" || true)
    [[ -n "$files" ]] && grep -q '"limit": null' $files
}

# True if a setting has nothing left to run: no tasks, or a full result.
setting_done() {
    local tasks="$1" output_path="$2"
    [[ -z "$tasks" ]] || has_full_result "$output_path"
}

# Skip the environment setup entirely if everything this task would run is done.
todo=0
for i in "${indices[@]}"; do
    out_dir="$results_root/$language/${checkpoint_runs[$i]}/${checkpoint_iters[$i]}"
    setting_done "$fewshot_tasks" "$out_dir/$fewshot_setting" && setting_done "$zeroshot_tasks" "$out_dir/$zeroshot_setting" || todo=1
done
if [[ $todo -eq 0 ]]; then
    echo "All selected checkpoints already have full results; nothing to do."
    exit 0
fi

# env.sh loads the module and activates the venv by a path relative to its own
# directory. Module and venv scripts may read unset variables, so relax -u.
cd "$env_dir"
set +u
source env.sh
set -u
cd "$base_dir"

module list
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import importlib.metadata as m; print('lm-eval', m.version('lm_eval'), '| torch', m.version('torch'), '| transformers', m.version('transformers'), '| datasets', m.version('datasets'))"

run_lm_eval() {
    local model_path="$1" tasks="$2" num_fewshot="$3" output_path="$4"
    if [[ -z "$tasks" ]]; then
        echo "=== $model_path | $num_fewshot-shot: no tasks in this suite, skipping"
        return
    fi
    if has_full_result "$output_path"; then
        echo "=== $model_path | $num_fewshot-shot: already done in $output_path, skipping"
        return
    fi
    echo "=== $model_path | $num_fewshot-shot -> $output_path ($(date))"
    # BOS handling follows the tokenizer's default (add_bos_token=true here).
    srun --ntasks=1 lm-eval run \
        --model hf \
        --model_args "pretrained=$model_path,dtype=bfloat16" \
        --tasks "$tasks" \
        --include_path "$include_path" \
        --num_fewshot "$num_fewshot" \
        --batch_size auto \
        --seed 1234 \
        --output_path "$output_path" \
        --log_samples \
        "${limit_args[@]}"
}

for i in "${indices[@]}"; do
    run="${checkpoint_runs[$i]}"
    iter="${checkpoint_iters[$i]}"
    model_path="$models_root/$run/hf/$iter"
    out_dir="$results_root/$language/$run/$iter"
    mkdir -p "$out_dir"
    run_lm_eval "$model_path" "$fewshot_tasks" 5 "$out_dir/$fewshot_setting"
    run_lm_eval "$model_path" "$zeroshot_tasks" 0 "$out_dir/$zeroshot_setting"
done

echo "Done at $(date)"
