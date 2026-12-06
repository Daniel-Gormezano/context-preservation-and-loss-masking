# Context Integrity: pilot results

**Status:** completed.

Configured coverage: **5/5 training runs** and **5/5 run/split evaluations**. A descriptive table from a subset does not complete the planned study.

These are **pilot runs**, not the final research study. They establish only what was executed at this scale; they do not establish a general benefit of a method.

## Exact final-answer accuracy

Accuracy is the mean across matched training seeds, each evaluated on the same intact held-out prompts. A valid final `Answer:` line is required; fractions and decimals are compared exactly.

| Split | Condition | Seeds | Cases per seed | Accuracy | 95% interval |
|---|---|---:|---:|---:|---:|
| dev | A | 1 | 60 | 0.00% | [0.00, 0.00]% |
| dev | B | 1 | 60 | 0.00% | [0.00, 0.00]% |
| dev | C | 1 | 60 | 0.00% | [0.00, 0.00]% |
| dev | D | 1 | 60 | 0.00% | [0.00, 0.00]% |
| dev | E | 1 | 60 | 0.00% | [0.00, 0.00]% |

## Paired contrasts

The primary contrasts are **C-A** (preserving whole examples versus fixed cuts) and **E-D** (dependency-based versus matched random masking). Positive differences favor the first condition. Other contrasts are secondary.

| Split | Contrast | Priority | Difference (pp) | 95% interval (pp) |
|---|---|---|---:|---:|
| dev | C-A | primary | +0.00 | [+0.00, +0.00] |
| dev | E-D | primary | +0.00 | [+0.00, +0.00] |
| dev | B-A | secondary | +0.00 | [+0.00, +0.00] |
| dev | E-A | secondary | +0.00 | [+0.00, +0.00] |
| dev | C-E | secondary | +0.00 | [+0.00, +0.00] |

## What the recorded results establish

- On `dev`, **C-A** is +0.00 percentage points; its descriptive 95% interval includes zero. This is an observed contrast for the evaluated model, data, and training budget.
- On `dev`, **E-D** is +0.00 percentage points; its descriptive 95% interval includes zero. This is an observed contrast for the evaluated model, data, and training budget.

All recorded exact-answer accuracies are zero. This floor prevents a useful ranking of the interventions. Format-validity and intermediate-step scores in the exported tables help diagnose whether the model failed to generate the required structure or failed the calculations.

## Uncertainty and claim boundaries

The paired bootstrap resamples training seeds and template clusters, then examples within selected templates. Both conditions use identical resampled cases and seeds. Intervals are percentile intervals and are **not adjusted for multiple comparisons**. With one seed they measure only test-sample uncertainty conditional on that training run; with one template they cannot estimate variation across template families.

Evaluation always supplies the complete problem prompt. These results measure adaptation to intact tasks; they do not demonstrate calibrated abstention on incomplete prompts, broad mathematical reasoning, or performance on real student work. Numerical dependency annotations are defined by the synthetic generator. Packing, supervised-label exposure, and compute costs must be interpreted together.

## Training exposure checks

Counter verification status: **verified**. For a common epoch budget, source tokens and optimizer updates must match across conditions. A/B/C retain the same solution labels; D/E intentionally retain fewer labels, and their counts must match each other exactly. Each run is also compared with its recorded per-condition, per-epoch expectations. Padding, processed tensor slots, and wall time may differ; those differences are reported rather than treated as equal compute.

## Execution notes

- At least one interval is conditional on a single training seed and cannot quantify training-seed variability.
- Some generation allowances were capped by context capacity. Prompts remained intact; counts are recorded per run.

## Artifact index

- [Per-seed metrics](per_seed_metrics.csv)
- [Aggregate metrics](aggregate_metrics.csv)
- [Paired effects](paired_effects.csv)
- [Family/difficulty breakdown](strata_metrics.csv)
- [All scored predictions](predictions.csv)
- [Measured training exposure and cost](training_costs.csv)
- [Exposure invariants](exposure_checks.csv)
- [Missing planned training runs](missing_run_cells.csv)
- [Missing planned evaluations](missing_eval_cells.csv)
- [Machine-readable analysis](analysis_summary.json)
- [accuracy_by_condition.png](accuracy_by_condition.png)
- [accuracy_by_condition.pdf](accuracy_by_condition.pdf)
- [paired_effects.png](paired_effects.png)
- [paired_effects.pdf](paired_effects.pdf)
- [training_costs.png](training_costs.png)
- [training_costs.pdf](training_costs.pdf)
