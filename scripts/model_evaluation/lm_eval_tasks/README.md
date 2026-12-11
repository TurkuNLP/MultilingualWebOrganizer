# Extra lm-evaluation-harness tasks

Task configs that are not in our lm-evaluation-harness checkout
(`environments/roihu/lm-evaluation-harness`). `hpc/roihu/eval_pretrained_lm.sh`
passes this directory to lm-eval with `--include_path`.

## `finbench_v2/`

FIN-bench v2 (Kytöniemi et al. 2025, <https://arxiv.org/abs/2512.13330>), the
cloze-formulation (`cf`) variants of two tasks, used for Finnish in place of the
Okapi HellaSwag and ARC-Challenge that the other languages use (Okapi has no
Finnish):

| Group | Tasks | Data | Items |
|---|---|---|---|
| `group_goldenswag_multi_cf_fbv2` | `goldenswag_ht_fi_cf_fbv2_p0` … `_p4` | `TurkuNLP/finbenchv2-goldenswag-fi-ht` (GoldenSwag, machine-translated and corrected by hand) | 1,000 |
| `group_arc_challenge_fi_multi_cf_fbv2` | `arc_challenge_fi_cf_fbv2_p0` … `_p4` | `TurkuNLP/finbenchv2-arc-c-fi-ht` (ARC-Challenge, human-translated) | 1,172 |

`p0`–`p4` are five Finnish prompt wordings of the same items; the group reports
their mean, weighted by size. Both datasets have a single split, so lm-eval
draws few-shot examples from it and leaves out the item being evaluated (the
same as Belebele and INCLUDE).

Copied unchanged from `lm_eval/tasks/finbench_v2/{goldenswag,arc_c}/cf/` of
<https://github.com/LumiOpen/lm-evaluation-harness> at commit
`0ea9a84d2329407526fdd2a76cd0c7d1569688e1` (2026-12-08). The multiple-choice
(`mcf`, letter answer) variants and the other FIN-bench v2 tasks were not copied.
