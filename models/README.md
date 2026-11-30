# Models

This directory stores trained artifacts and their measured metrics.

**Educational prototype. Not for emergency use.**

## Files

| File | Description |
|---|---|
| `baseline_task1.pkl` | TF-IDF + Logistic Regression, disaster vs non-disaster |
| `baseline_task2.pkl` | TF-IDF + Logistic Regression, non-disaster / flood / earthquake |
| `baseline_task3.pkl` | TF-IDF + Logistic Regression, 5 humanitarian support classes |
| `baseline_taskN_metrics.json` | Held-out metrics, per-class scores, confusion matrix, CV scores, timing |
| `bilstm_taskN.keras` | Best BiLSTM checkpoint by validation loss |
| `bilstm_taskN_final.keras` | BiLSTM weights restored from the best epoch (used by inference) |
| `vectorize_config_taskN.json` | Vocabulary and sequence-length metadata for the BiLSTM |
| `training_log_taskN.csv` | Per-epoch Keras training log |
| `bilstm_taskN_metrics.json` | Held-out metrics, per-class scores, confusion matrix, timing |

Large binary model files are intentionally **not committed**. The JSON metrics are committed so reported results can be audited without retraining.

## Label order

- Task 1: `Non-disaster` (0), `Disaster` (1)
- Task 2: `Non-disaster` (0), `Flood` (1), `Earthquake` (2)
- Task 3: `Other useful information` (0), `Donations and volunteering` (1), `Sympathy and support` (2), `Food and Medicine` (3), `Infrastructure and utilities` (4)

Task 3 labels are mapped explicitly in this documented order; alphabetical `LabelEncoder` order is not used.

## Reproduce

```bash
python src/train_baseline.py --task 1
python src/train_baseline.py --task 2
python src/train_baseline.py --task 3

python src/train_deep_learning.py --task 1
python src/train_deep_learning.py --task 2
python src/train_deep_learning.py --task 3
```

TensorFlow must run in WSL2 on this machine because Windows Smart App Control blocks TF DLLs.
