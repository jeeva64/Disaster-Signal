# Results

**Educational prototype. Not for emergency use.**

This directory contains measured evaluation outputs. No metric in this repository is estimated or invented.

## Files

| Path | Description |
|---|---|
| `figures/baseline_taskN_confusion_matrix.png` | Held-out confusion matrix for the TF-IDF + Logistic Regression model |
| `figures/bilstm_taskN_confusion_matrix.png` | Held-out confusion matrix for the BiLSTM |
| `figures/bilstm_taskN_history.png` | Training/validation loss and accuracy curves |
| `figures/streamlit_screenshot.png` | Real browser capture of the running Streamlit cascade demo |
| `evaluation.json` | Model comparison plus full cascade evaluation on the Task 3 test split |
| `comparison.md` | Human-readable summary generated from `evaluation.json` |
| `baseline_results.json` | Per-task baseline summary written by notebook 03 |
| `deep_learning_results.json` | BiLSTM summary written by notebook 04 |

Training metrics are also stored beside the models in `models/*_metrics.json`.

## Cascade evaluation

`src/evaluate.py` rebuilds the deterministic Task 3 test split (`random_state=42`, 20% held out, stratified by humanitarian class) and runs both model families through the same hierarchy:

1. Task 1 must predict disaster.
2. Task 2 must predict flood or earthquake.
3. Task 3 predicts the humanitarian support class.

End-to-end accuracy requires all three stages to be correct on the same message. Stage accuracies are reported only over messages that actually reach that stage.

The 0.70 confidence threshold used for the human-review flag is experimental and is **not** a validated safety threshold.

## Reproduce

```bash
python src/evaluate.py
```
