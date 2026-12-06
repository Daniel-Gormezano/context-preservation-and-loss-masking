# Pilot preparation audit

**This is preprocessing evidence, not a trained-model result.** The following exact counts come from the complete saved corpus and its passing audit.

Context window: **256 tokens**. Every condition retains **85,710 source tokens per pass** across **600 training examples**.

| Condition | Unsupported numeric tokens | Fraction | Fragmented examples | Active solution labels | Masked numeric labels | Padding |
|---|---:|---:|---:|---:|---:|---:|
| A | 1,886 | 20.90% | 315 | 43,702 | 0 | 0.54% |
| B | 1,681 | 18.62% | 282 | 43,702 | 0 | 3.93% |
| C | 0 | 0.00% | 0 | 43,702 | 0 | 25.08% |
| D | 1,886 | 20.90% | 315 | 41,816 | 1,886 | 0.54% |
| E | 1,886 | 20.90% | 315 | 41,816 | 1,886 | 0.54% |

## Interpretation

C preserves complete worked examples. E leaves A's input construction unchanged and removes loss terms for annotated unsupported numerical targets. D removes a matched quantity of numerical supervision within the recorded strata, without using support status to choose the targets. D and E therefore have identical aggregate label counts, but need not mask the same targets.

The unsupported-token rate describes the input context before loss masking. It remains the same in A, D, and E; an equal structural rate does not mean their loss functions are the same. The active-label column records the intended supervision difference. Padding and processed tensor slots are reported separately from source exposure.

These counts verify that the intended experimental treatments exist and expose their cost. They do not show whether a trained model benefits. That conclusion requires completed matched-seed evaluations and the paired analysis.

## Files

- [Condition counts](preparation_audit.csv)
- [Individual audit checks](preparation_checks.csv)
- [Matched masking strata](mask_strata.csv)
- [Machine-readable evidence](preparation_audit.json)
- [preparation_audit.png](preparation_audit.png)
- [preparation_audit.pdf](preparation_audit.pdf)
