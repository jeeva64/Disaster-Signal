"""
Evaluation and model comparison for DisasterSignal.

Loads the saved metrics, compares TF-IDF + Logistic Regression against the
BiLSTM, and measures the complete three-stage cascade on the Task 3 test split.
All reported values are computed from the saved models and dataset; nothing is
hard-coded.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from data_loader import DataLoader
from predict import (
    CascadePredictor,
    DEFAULT_MODEL_DIR,
    DEFAULT_REVIEW_THRESHOLD,
    TASK_CONFIGS,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / 'dataset' / 'dataset'
DEFAULT_RESULTS_DIR = PROJECT_ROOT / 'results'
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_saved_metrics(model_dir: Path) -> Dict[str, Dict[int, Dict]]:
    """Load the metrics JSON files written by the two training scripts."""
    metrics = {}
    for model_type in ('baseline', 'bilstm'):
        metrics[model_type] = {}
        for task in (1, 2, 3):
            path = model_dir / f'{model_type}_task{task}_metrics.json'
            with open(path, 'r', encoding='utf-8') as f:
                metrics[model_type][task] = json.load(f)
    return metrics


def build_comparison(metrics: Dict[str, Dict[int, Dict]]) -> List[Dict]:
    """Build a per-task accuracy/F1 comparison table."""
    rows = []
    for task in (1, 2, 3):
        base = metrics['baseline'][task]
        dl = metrics['bilstm'][task]
        rows.append({
            'task': task,
            'task_name': TASK_CONFIGS[task]['name'],
            'baseline_accuracy': base['accuracy'],
            'bilstm_accuracy': dl['accuracy'],
            'accuracy_delta': dl['accuracy'] - base['accuracy'],
            'baseline_f1_macro': base['f1_macro'],
            'bilstm_f1_macro': dl['f1_macro'],
            'f1_macro_delta': dl['f1_macro'] - base['f1_macro'],
            'baseline_f1_weighted': base['f1_weighted'],
            'bilstm_f1_weighted': dl['f1_weighted'],
            'baseline_n_test': int(base['n_test']),
            'bilstm_n_test': int(dl['n_test']),
        })
    return rows


def load_task3_test_split(data_dir: Path):
    """
    Recreate the deterministic Task 3 test split used by both trainers.

    Task 3 rows are all disasters and include Target=1 (flood) or Target=2
    (earthquake), so they can be used to measure the complete cascade.
    """
    loader = DataLoader(str(data_dir))
    df = loader.load_task3_data(combine=True).copy()

    label_to_idx = {
        name: i for i, name in enumerate(TASK_CONFIGS[3]['class_names'])
    }
    y3_float = np.asarray(df['Help'].map(label_to_idx).to_numpy(), dtype=float)
    if np.isnan(y3_float).any():
        raise ValueError('Unexpected Task 3 Help label')
    y3 = y3_float.astype(int)

    indices = np.arange(len(df))
    _, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y3,
    )
    test = df.iloc[test_idx].reset_index(drop=True)
    return (
        test['Tweet_text'].tolist(),
        np.ones(len(test), dtype=int),  # Task 1 truth: every Task 3 tweet is a disaster
        test['Target'].to_numpy(dtype=int),  # Task 2 truth: 1=flood, 2=earthquake
        y3[test_idx],
    )


def confusion_pairs(y_true: np.ndarray, y_pred: np.ndarray, class_names: List[str], top_n: int = 5):
    """Return the most common non-diagonal confusion pairs."""
    pairs = []
    for true_idx, pred_idx in zip(y_true, y_pred):
        if true_idx != pred_idx:
            key = (int(true_idx), int(pred_idx))
            pairs.append(key)
    counts = pd.Series(pairs).value_counts().head(top_n)
    return [
        {
            'true': class_names[true_idx],
            'predicted': class_names[pred_idx],
            'count': int(count),
        }
        for (true_idx, pred_idx), count in counts.items()
    ]


def sample_errors(
    texts: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    n: int = 3,
):
    """Return a few short misclassified messages for qualitative review."""
    rows = []
    for i in np.flatnonzero(y_true != y_pred)[:n]:
        rows.append({
            'text': texts[i][:200],
            'true': class_names[int(y_true[i])],
            'predicted': class_names[int(y_pred[i])],
        })
    return rows


def evaluate_cascade(
    predictor: CascadePredictor,
    model_type: str,
    texts: List[str],
    y1: np.ndarray,
    y2: np.ndarray,
    y3: np.ndarray,
) -> Dict:
    """Measure stage accuracy and end-to-end cascade accuracy."""
    batch = predictor.run_cascade_batch(
        texts, model_type=model_type, review_threshold=DEFAULT_REVIEW_THRESHOLD
    )

    task1_pred = batch['task1_pred']
    task2_pred = batch['task2_pred']
    task3_pred = batch['task3_pred']
    reached_task2 = batch['reached_task2']
    reached_task3 = batch['reached_task3']

    task2_idx = np.flatnonzero(reached_task2)
    task3_idx = np.flatnonzero(reached_task3)

    task2_true = y2[task2_idx]
    task2_guesses = task2_pred[task2_idx]
    task3_true = y3[task3_idx]
    task3_guesses = task3_pred[task3_idx]

    end_to_end_correct = (
        (task1_pred == 1)
        & (task2_pred == y2)
        & (task3_pred == y3)
    )

    task3_names = TASK_CONFIGS[3]['class_names']

    return {
        'model_type': model_type,
        'n_samples': len(texts),
        'task1_accuracy_all_disasters': float(np.mean(task1_pred == 1)),
        'task2_accuracy_given_reached': (
            float(np.mean(task2_guesses == task2_true)) if len(task2_idx) else None
        ),
        'task3_accuracy_given_reached': (
            float(np.mean(task3_guesses == task3_true)) if len(task3_idx) else None
        ),
        'end_to_end_accuracy': float(np.mean(end_to_end_correct)),
        'reached_task2_rate': float(np.mean(reached_task2)),
        'reached_task3_rate': float(np.mean(reached_task3)),
        'false_non_disaster_rate': float(np.mean(task1_pred != 1)),
        'review_suggested_rate': float(np.mean(batch['review_suggested'])),
        'task2_confusion_matrix': confusion_matrix(
            task2_true, task2_guesses, labels=[1, 2]
        ).tolist(),
        'task3_confusion_matrix': confusion_matrix(
            task3_true, task3_guesses, labels=list(range(5))
        ).tolist() if len(task3_idx) else None,
        'task2_top_confusions': confusion_pairs(
            task2_true, task2_guesses, ['Non-disaster', 'Flood', 'Earthquake']
        ),
        'task3_top_confusions': confusion_pairs(
            task3_true, task3_guesses, task3_names
        ),
        'task1_error_samples': sample_errors(
            texts, y1, task1_pred, TASK_CONFIGS[1]['class_names']
        ),
        'task2_error_samples': sample_errors(
            [texts[i] for i in task2_idx],
            task2_true,
            task2_guesses,
            ['Non-disaster', 'Flood', 'Earthquake'],
        ),
        'task3_error_samples': sample_errors(
            [texts[i] for i in task3_idx], task3_true, task3_guesses, task3_names
        ),
    }


def write_markdown_report(results: Dict, path: Path):
    """Write a human-readable comparison report."""
    lines = [
        '# DisasterSignal Evaluation',
        '',
        'Educational prototype. Not for emergency use.',
        '',
        '## Per-task model comparison',
        '',
        '| Task | Baseline accuracy | BiLSTM accuracy | Δ accuracy | Baseline F1 (macro) | BiLSTM F1 (macro) | Δ F1 | Test rows |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for row in results['comparison']:
        lines.append(
            f"| {row['task']} — {row['task_name']} "
            f"| {row['baseline_accuracy']:.4f} | {row['bilstm_accuracy']:.4f} "
            f"| {row['accuracy_delta']:+.4f} "
            f"| {row['baseline_f1_macro']:.4f} | {row['bilstm_f1_macro']:.4f} "
            f"| {row['f1_macro_delta']:+.4f} | {row['baseline_n_test']} |"
        )

    lines += [
        '',
        '## End-to-end cascade on the Task 3 test split',
        '',
        'Both models are evaluated on the same deterministic held-out Task 3 rows. '
        'Task 1 truth is disaster for every row; Task 2 truth is flood (1) or '
        'earthquake (2); Task 3 truth is the humanitarian-support class.',
        '',
        '| Model | Task 1 accuracy | Task 2 accuracy (reached) | Task 3 accuracy (reached) | End-to-end accuracy | Reached Task 3 | Review suggested |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for item in results['cascade']:
        lines.append(
            f"| {item['model_type']} "
            f"| {item['task1_accuracy_all_disasters']:.4f} "
            f"| {item['task2_accuracy_given_reached']:.4f} "
            f"| {item['task3_accuracy_given_reached']:.4f} "
            f"| {item['end_to_end_accuracy']:.4f} "
            f"| {item['reached_task3_rate']:.4f} "
            f"| {item['review_suggested_rate']:.4f} |"
        )

    lines += [
        '',
        '## Notes',
        '',
        '- The confidence threshold is an experimental human-review flag, not a validated safety threshold.',
        '- Cascade accuracy requires all three stages to be correct on the same message.',
        '- Per-class tables and confusion matrices are in `models/*_metrics.json` and `results/evaluation.json`.',
        '',
    ]
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description='Evaluate DisasterSignal models')
    parser.add_argument('--model-dir', type=str, default=str(DEFAULT_MODEL_DIR))
    parser.add_argument('--data-dir', type=str, default=str(DEFAULT_DATA_DIR))
    parser.add_argument('--output-dir', type=str, default=str(DEFAULT_RESULTS_DIR))
    args = parser.parse_args()

    model_dir = Path(args.model_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print('Loading saved metrics...')
    metrics = load_saved_metrics(model_dir)
    comparison = build_comparison(metrics)

    print('Loading models and rebuilding the deterministic Task 3 test split...')
    predictor = CascadePredictor(model_dir=model_dir)
    texts, y1, y2, y3 = load_task3_test_split(Path(args.data_dir))

    cascade = []
    for model_type in ('baseline', 'bilstm'):
        print(f"Evaluating {model_type} cascade on {len(texts)} messages...")
        cascade.append(evaluate_cascade(predictor, model_type, texts, y1, y2, y3))

    results = {
        'comparison': comparison,
        'cascade': cascade,
        'evaluation_settings': {
            'random_state': RANDOM_STATE,
            'test_size': TEST_SIZE,
            'review_threshold': DEFAULT_REVIEW_THRESHOLD,
        },
    }

    with open(output_dir / 'evaluation.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    write_markdown_report(results, output_dir / 'comparison.md')

    print('\nPer-task comparison:')
    for row in comparison:
        print(
            f"  Task {row['task']} {row['task_name']}: "
            f"baseline={row['baseline_f1_macro']:.4f} F1, "
            f"BiLSTM={row['bilstm_f1_macro']:.4f} F1"
        )
    print('\nCascade:')
    for item in cascade:
        print(
            f"  {item['model_type']}: end-to-end={item['end_to_end_accuracy']:.4f}, "
            f"reached Task 3={item['reached_task3_rate']:.4f}"
        )
    print(f"\nSaved {output_dir / 'evaluation.json'} and {output_dir / 'comparison.md'}")


if __name__ == '__main__':
    main()
