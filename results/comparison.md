# DisasterSignal Evaluation

Educational prototype. Not for emergency use.

## Per-task model comparison

| Task | Baseline accuracy | BiLSTM accuracy | Δ accuracy | Baseline F1 (macro) | BiLSTM F1 (macro) | Δ F1 | Test rows |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 — Disaster detection | 0.8810 | 0.8752 | -0.0058 | 0.8793 | 0.8742 | -0.0051 | 10059 |
| 2 — Disaster type | 0.9548 | 0.9544 | -0.0004 | 0.9560 | 0.9554 | -0.0007 | 5304 |
| 3 — Humanitarian support | 0.8798 | 0.8641 | -0.0157 | 0.8642 | 0.8448 | -0.0194 | 4384 |

## End-to-end cascade on the Task 3 test split

Both models are evaluated on the same deterministic held-out Task 3 rows. Task 1 truth is disaster for every row; Task 2 truth is flood (1) or earthquake (2); Task 3 truth is the humanitarian-support class.

| Model | Task 1 accuracy | Task 2 accuracy (reached) | Task 3 accuracy (reached) | End-to-end accuracy | Reached Task 3 | Review suggested |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.9366 | 0.9988 | 0.9010 | 0.8431 | 0.9359 | 0.2395 |
| bilstm | 0.9065 | 0.9980 | 0.9033 | 0.8171 | 0.9056 | 0.1777 |

## Notes

- The confidence threshold is an experimental human-review flag, not a validated safety threshold.
- Cascade accuracy requires all three stages to be correct on the same message.
- Per-class tables and confusion matrices are in `models/*_metrics.json` and `results/evaluation.json`.
