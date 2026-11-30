"""
Traditional ML Baseline: TF-IDF + Logistic Regression

Implements baseline models for all 3 tasks:
- Task 1: Binary classification (disaster vs non-disaster)
- Task 2: 3-class classification (non-disaster, flood, earthquake)
- Task 3: 5-class classification (humanitarian support categories)
"""

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.append(str(Path(__file__).parent))
from data_loader import DataLoader, FILE_TO_TASK
from preprocessing import TextPreprocessor


# Task configurations
TASK_CONFIGS = {
    1: {
        'name': 'disaster_detection',
        'label_col': 'Target',
        'num_classes': 2,
        'class_names': ['Non-disaster', 'Disaster'],
        'files': ['TweetMasterData.csv', 'INDIANTWEETMASTER.csv'],
        'combine': True,
    },
    2: {
        'name': 'disaster_type',
        'label_col': 'Target',
        'num_classes': 3,
        'class_names': ['Non-disaster', 'Flood', 'Earthquake'],
        'files': ['TWEETDATASET( CLASS 0,1 AND 2).csv', 'INDIANTWEETDATASET.csv'],
        'combine': True,
    },
    3: {
        'name': 'humanitarian_support',
        'label_col': 'Help',
        'num_classes': 5,
        'class_names': [
            'Other useful information',
            'Donations and volunteering',
            'Sympathy and support',
            'Food and Medicine',
            'Infrastructure and utilities'
        ],
        'files': ['NEPALEARTHQUAKE.csv', 'INDIANEARTHQUAKE.csv', 'INDIANFLOOD.csv'],
        'combine': True,
    }
}


# Repository paths (independent of the working directory)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / 'dataset' / 'dataset'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'models'
DEFAULT_RESULTS_DIR = PROJECT_ROOT / 'results'


def load_task_data(task: int, data_dir: str = str(DEFAULT_DATA_DIR)) -> Tuple[pd.DataFrame, pd.Series]:
    """Load, deduplicate, and preprocess data for a specific task."""
    loader = DataLoader(data_dir)
    config = TASK_CONFIGS[task]

    if task == 1:
        df = loader.load_task1_data(combine=config['combine'])
    elif task == 2:
        df = loader.load_task2_data(combine=config['combine'])
    elif task == 3:
        df = loader.load_task3_data(combine=config['combine'])
    else:
        raise ValueError(f"Invalid task: {task}")

    # Preprocess text
    preprocessor = TextPreprocessor()
    df = df.copy()
    df['processed_text'] = df['Tweet_text'].apply(preprocessor.preprocess)

    label_col = config['label_col']
    y = df[label_col]

    # Map Task 3 strings to the documented class order. LabelEncoder sorts
    # alphabetically, which would silently misalign per-class metrics.
    if task == 3:
        label_to_idx = {name: i for i, name in enumerate(config['class_names'])}
        unknown = set(y.unique()) - set(label_to_idx)
        if unknown:
            raise ValueError(f"Unexpected Task 3 labels: {unknown}")
        y = y.map(label_to_idx).astype(int)

    # pandas 3 returns Arrow-backed arrays; sklearn needs plain NumPy arrays
    return df, np.asarray(y.tolist(), dtype=int)


def create_tfidf_pipeline(
    max_features: int = 20000,
    ngram_range: Tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
    C: float = 1.0,
    class_weight: str = 'balanced',
    random_state: int = 42
) -> Pipeline:
    """Create TF-IDF + Logistic Regression pipeline."""
    tfidf = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=True,
        strip_accents='unicode'
    )
    
    clf = LogisticRegression(
        C=C,
        class_weight=class_weight,
        random_state=random_state,
        max_iter=1000,
        solver='lbfgs',
        n_jobs=-1
    )
    
    return Pipeline([
        ('tfidf', tfidf),
        ('clf', clf)
    ])


def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    class_names: Optional[List[str]] = None
) -> Dict:
    """Compute comprehensive evaluation metrics."""
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }
    
    # Per-class metrics
    if class_names:
        report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
        metrics['per_class'] = {}
        for cls in class_names:
            if cls in report:
                metrics['per_class'][cls] = {
                    'precision': report[cls]['precision'],
                    'recall': report[cls]['recall'],
                    'f1': report[cls]['f1-score'],
                    'support': report[cls]['support']
                }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    metrics['confusion_matrix'] = cm.tolist()
    
    return metrics


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None
):
    """Plot and optionally save confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def train_baseline(
    task: int,
    data_dir: str = str(DEFAULT_DATA_DIR),
    output_dir: str = str(DEFAULT_OUTPUT_DIR),
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
    max_features: int = 20000,
    ngram_range: Tuple[int, int] = (1, 2),
    C: float = 1.0
) -> Dict:
    """
    Train and evaluate TF-IDF + Logistic Regression baseline for a task.
    
    Returns:
        Dictionary with model, metrics, and predictions
    """
    print(f"\n{'='*60}")
    print(f"Training Baseline for Task {task}: {TASK_CONFIGS[task]['name']}")
    print(f"{'='*60}")
    
    # Load data
    print("Loading data...")
    t0 = time.perf_counter()
    df, y = load_task_data(task, data_dir)
    label_encoder = None

    # Plain object array: pandas 3 Arrow-backed strings are not indexable by sklearn
    X = np.asarray(df['processed_text'].tolist(), dtype=object)
    t_data = time.perf_counter()
    
    print(f"Total samples: {len(X)}")
    print(f"Class distribution: {pd.Series(y).value_counts().sort_index().to_dict()}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")
    
    # Create pipeline
    pipeline = create_tfidf_pipeline(
        max_features=max_features,
        ngram_range=ngram_range,
        C=C,
        random_state=random_state
    )
    
    # Cross-validation
    print(f"\nRunning {cv_folds}-fold cross-validation...")
    t_cv = time.perf_counter()
    cv_scores = cross_val_score(
        pipeline, X_train, y_train, cv=StratifiedKFold(cv_folds, shuffle=True, random_state=random_state),
        scoring='f1_macro', n_jobs=-1
    )
    cv_seconds = time.perf_counter() - t_cv
    print(f"CV F1-macro: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

    # Train on full training set
    print("Training on full training set...")
    t_fit = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t_fit

    # Predict
    t_infer = time.perf_counter()
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test) if hasattr(pipeline.named_steps['clf'], 'predict_proba') else None
    infer_seconds = time.perf_counter() - t_infer
    
    # Evaluate
    class_names = TASK_CONFIGS[task]['class_names']
    metrics = evaluate_model(y_test, y_pred, y_proba, class_names)
    
    # Add CV scores and timing
    metrics['cv_f1_macro_mean'] = cv_scores.mean()
    metrics['cv_f1_macro_std'] = cv_scores.std()
    metrics['cv_f1_macro_folds'] = cv_scores.tolist()
    metrics['n_train'] = int(len(X_train))
    metrics['n_test'] = int(len(X_test))
    metrics['timing'] = {
        'data_load_preprocess_seconds': round(t_data - t0, 2),
        'cv_seconds': round(cv_seconds, 2),
        'fit_seconds': round(fit_seconds, 2),
        'test_inference_seconds': round(infer_seconds, 3),
        'inference_ms_per_sample': round(infer_seconds / len(X_test) * 1000, 3),
    }
    
    print(f"\nTest Metrics:")
    print(f"  Accuracy:       {metrics['accuracy']:.4f}")
    print(f"  Precision (macro): {metrics['precision_macro']:.4f}")
    print(f"  Recall (macro):    {metrics['recall_macro']:.4f}")
    print(f"  F1 (macro):        {metrics['f1_macro']:.4f}")
    print(f"  F1 (weighted):     {metrics['f1_weighted']:.4f}")
    
    # Per-class metrics
    print(f"\nPer-class F1:")
    for cls, vals in metrics.get('per_class', {}).items():
        print(f"  {cls}: F1={vals['f1']:.4f}, Prec={vals['precision']:.4f}, Rec={vals['recall']:.4f}, Support={vals['support']}")
    
    # Plot and save confusion matrix
    cm = np.array(metrics['confusion_matrix'])
    figures_dir = DEFAULT_RESULTS_DIR / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        cm, class_names,
        title=f"Task {task} Baseline - Confusion Matrix",
        save_path=str(figures_dir / f"baseline_task{task}_confusion_matrix.png")
    )
    
    # Save model and results
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    model_file = output_path / f"baseline_task{task}.pkl"
    with open(model_file, 'wb') as f:
        pickle.dump({
            'pipeline': pipeline,
            'label_encoder': label_encoder,
            'metrics': metrics,
            'config': TASK_CONFIGS[task]
        }, f)
    print(f"\nModel saved to: {model_file}")
    
    # Save metrics
    metrics_file = output_path / f"baseline_task{task}_metrics.json"
    with open(metrics_file, 'w') as f:
        # Convert numpy types to native Python
        def convert(obj):
            if isinstance(obj, (np.integer, np.floating)):
                return obj.item()
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, dict):
                return {k: convert(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert(v) for v in obj]
            return obj
        json.dump(convert(metrics), f, indent=2)
    print(f"Metrics saved to: {metrics_file}")
    
    return {
        'pipeline': pipeline,
        'label_encoder': label_encoder,
        'metrics': metrics,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_proba': y_proba
    }


def main():
    parser = argparse.ArgumentParser(description='Train TF-IDF + Logistic Regression baseline')
    parser.add_argument('--task', type=int, choices=[1, 2, 3], required=True, help='Task number (1, 2, or 3)')
    parser.add_argument('--data-dir', type=str, default=str(DEFAULT_DATA_DIR), help='Data directory')
    parser.add_argument('--output-dir', type=str, default=str(DEFAULT_OUTPUT_DIR), help='Output directory')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set proportion')
    parser.add_argument('--cv-folds', type=int, default=5, help='Cross-validation folds')
    parser.add_argument('--max-features', type=int, default=20000, help='TF-IDF max features')
    parser.add_argument('--ngram-max', type=int, default=2, help='Max n-gram length')
    parser.add_argument('--C', type=float, default=1.0, help='Logistic Regression C parameter')
    parser.add_argument('--random-state', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    train_baseline(
        task=args.task,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        cv_folds=args.cv_folds,
        max_features=args.max_features,
        ngram_range=(1, args.ngram_max),
        C=args.C
    )


if __name__ == "__main__":
    main()