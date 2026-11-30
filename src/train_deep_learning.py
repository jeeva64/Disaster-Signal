"""
Deep Learning Model: Bidirectional LSTM with TextVectorization

Implements models for all 3 tasks:
- Task 1: Binary classification (disaster vs non-disaster)
- Task 2: 3-class classification (non-disaster, flood, earthquake)
- Task 3: 5-class classification (humanitarian support categories)
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, optimizers, losses, metrics
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns

import sys
sys.path.append(str(Path(__file__).parent))
from data_loader import DataLoader
from preprocessing import TextPreprocessor


# Repository paths (independent of the working directory)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / 'dataset' / 'dataset'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'models'
DEFAULT_RESULTS_DIR = PROJECT_ROOT / 'results'


# Task configurations
TASK_CONFIGS = {
    1: {
        'name': 'disaster_detection',
        'label_col': 'Target',
        'num_classes': 2,
        'class_names': ['Non-disaster', 'Disaster'],
        'output_activation': 'sigmoid',
        'loss': 'binary_crossentropy',
        'metrics': ['accuracy', tf.keras.metrics.AUC(name='auc'), tf.keras.metrics.Precision(name='precision'), tf.keras.metrics.Recall(name='recall')],
    },
    2: {
        'name': 'disaster_type',
        'label_col': 'Target',
        'num_classes': 3,
        'class_names': ['Non-disaster', 'Flood', 'Earthquake'],
        'output_activation': 'softmax',
        'loss': 'sparse_categorical_crossentropy',
        'metrics': ['accuracy'],  # sparse precision/recall need top_k; use sklearn instead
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
        'output_activation': 'softmax',
        'loss': 'sparse_categorical_crossentropy',
        'metrics': ['accuracy'],
    }
}

# Model hyperparameters
MODEL_CONFIG = {
    'max_tokens': 20000,
    'sequence_length': 96,
    'embedding_dim': 128,
    'lstm_units': 64,
    'dropout_rate': 0.3,
    'recurrent_dropout_rate': 0.3,
    'dense_units': 64,
    'dense_dropout': 0.3,
    'learning_rate': 1e-3,
    'batch_size': 32,
    'epochs': 20,
    'patience': 3,
    'reduce_lr_factor': 0.5,
    'reduce_lr_patience': 2,
    'min_lr': 1e-6,
}


def load_task_data(task: int, data_dir: str = str(DEFAULT_DATA_DIR)) -> Tuple[List[str], np.ndarray]:
    """Load, deduplicate, and preprocess data for a specific task."""
    loader = DataLoader(data_dir)
    config = TASK_CONFIGS[task]

    if task == 1:
        df = loader.load_task1_data(combine=True)
    elif task == 2:
        df = loader.load_task2_data(combine=True)
    elif task == 3:
        df = loader.load_task3_data(combine=True)
    else:
        raise ValueError(f"Invalid task: {task}")

    # Preprocess text
    preprocessor = TextPreprocessor()
    df = df.copy()
    df['processed_text'] = df['Tweet_text'].apply(preprocessor.preprocess)

    label_col = config['label_col']
    y = df[label_col]

    # Map Task 3 strings to the documented class order (LabelEncoder sorts
    # alphabetically and would silently misalign per-class metrics).
    if task == 3:
        label_to_idx = {name: i for i, name in enumerate(config['class_names'])}
        unknown = set(y.unique()) - set(label_to_idx)
        if unknown:
            raise ValueError(f"Unexpected Task 3 labels: {unknown}")
        y = y.map(label_to_idx).astype(int)

    # Lists/NumPy avoid pandas 3 Arrow-backed arrays that TF cannot index
    texts = df['processed_text'].tolist()
    labels = np.asarray(y.tolist(), dtype=int)
    return texts, labels


def create_text_vectorization_layer(
    max_tokens: int,
    sequence_length: int,
    texts: np.ndarray
) -> layers.TextVectorization:
    """Create and adapt TextVectorization layer."""
    vectorize_layer = layers.TextVectorization(
        max_tokens=max_tokens,
        output_mode='int',
        output_sequence_length=sequence_length,
        standardize=None,  # We preprocess manually
        split='whitespace'
    )
    
    # Adapt to training data
    vectorize_layer.adapt(texts)
    return vectorize_layer


def build_model(
    task: int,
    vectorize_layer: layers.TextVectorization,
    model_config: Dict
) -> models.Model:
    """Build BiLSTM model for the specified task."""
    config = TASK_CONFIGS[task]
    num_classes = config['num_classes']
    output_activation = config['output_activation']
    loss = config['loss']
    metrics_list = config['metrics']
    
    # Input
    inputs = layers.Input(shape=(1,), dtype=tf.string, name='text_input')
    
    # Vectorization
    x = vectorize_layer(inputs)
    
    # Embedding
    x = layers.Embedding(
        input_dim=model_config['max_tokens'],
        output_dim=model_config['embedding_dim'],
        mask_zero=True,
        name='embedding'
    )(x)
    
    # Bidirectional LSTM
    x = layers.Bidirectional(
        layers.LSTM(
            model_config['lstm_units'],
            dropout=model_config['dropout_rate'],
            recurrent_dropout=model_config['recurrent_dropout_rate'],
            return_sequences=False,
            name='bilstm'
        ),
        name='bidirectional_lstm'
    )(x)
    
    # Dense hidden layer
    x = layers.Dense(
        model_config['dense_units'],
        activation='relu',
        name='dense_hidden'
    )(x)
    x = layers.Dropout(model_config['dense_dropout'], name='dense_dropout')(x)
    
    # Output layer
    if num_classes == 2 and output_activation == 'sigmoid':
        outputs = layers.Dense(1, activation='sigmoid', name='output')(x)
    else:
        outputs = layers.Dense(num_classes, activation=output_activation, name='output')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name=f'bilstm_task{task}')
    
    # Compile
    optimizer = optimizers.Adam(learning_rate=model_config['learning_rate'])
    model.compile(optimizer=optimizer, loss=loss, metrics=metrics_list)
    
    return model


def get_callbacks(
    task: int,
    output_dir: str,
    model_config: Dict
) -> List[callbacks.Callback]:
    """Create training callbacks."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    model_file = output_path / f'bilstm_task{task}.keras'
    
    cb_list = [
        callbacks.EarlyStopping(
            monitor='val_loss',
            patience=model_config['patience'],
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=str(model_file),
            monitor='val_loss',
            mode='min',
            save_best_only=True,
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=model_config['reduce_lr_factor'],
            patience=model_config['reduce_lr_patience'],
            min_lr=model_config['min_lr'],
            verbose=1
        ),
        callbacks.CSVLogger(str(output_path / f'training_log_task{task}.csv'))
    ]
    
    return cb_list


def compute_class_weights(labels: np.ndarray) -> Dict[int, float]:
    """Compute class weights for imbalanced datasets."""
    classes = np.unique(labels)
    weights = compute_class_weight('balanced', classes=classes, y=labels)
    return dict(zip(classes, weights))


def train_model(
    task: int,
    data_dir: str = str(DEFAULT_DATA_DIR),
    output_dir: str = str(DEFAULT_OUTPUT_DIR),
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
    model_config: Optional[Dict] = None
) -> Dict:
    """
    Train BiLSTM model for a task.
    
    Returns:
        Dictionary with model, history, metrics, and test predictions
    """
    config = model_config or MODEL_CONFIG
    
    print(f"\n{'='*60}")
    print(f"Training BiLSTM for Task {task}: {TASK_CONFIGS[task]['name']}")
    print(f"{'='*60}")
    
    # Load data
    print("Loading and preprocessing data...")
    t0 = time.perf_counter()
    texts, labels = load_task_data(task, data_dir)
    t_data = time.perf_counter()
    
    print(f"Total samples: {len(texts)}")
    unique, counts = np.unique(labels, return_counts=True)
    print(f"Class distribution: {dict(zip(unique, counts))}")
    
    # Split: train/val/test
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=test_size, random_state=random_state, stratify=labels
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size/(1-test_size), random_state=random_state, stratify=y_temp
    )
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Keras 3/TF 2.21 requires string tensors, not Python lists or NumPy unicode arrays
    X_train = tf.constant(X_train, dtype=tf.string)
    X_val = tf.constant(X_val, dtype=tf.string)
    X_test = tf.constant(X_test, dtype=tf.string)

    # Create and adapt vectorization layer
    print("Adapting TextVectorization layer...")
    vectorize_layer = create_text_vectorization_layer(
        config['max_tokens'],
        config['sequence_length'],
        X_train
    )
    
    # Build model
    print("Building model...")
    model = build_model(task, vectorize_layer, config)
    model.summary()
    
    # Class weights
    class_weights = compute_class_weights(y_train)
    print(f"Class weights: {class_weights}")
    
    # Callbacks
    cb_list = get_callbacks(task, output_dir, config)
    
    # Train
    print(f"\nTraining for up to {config['epochs']} epochs...")
    t_train = time.perf_counter()
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        callbacks=cb_list,
        class_weight=class_weights,
        verbose=1
    )
    train_seconds = time.perf_counter() - t_train
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    t_infer = time.perf_counter()
    test_results = model.evaluate(X_test, y_test, verbose=0)
    test_metric_names = ['loss'] + [m.name if hasattr(m, 'name') else str(m) for m in TASK_CONFIGS[task]['metrics']]
    test_metrics = dict(zip(test_metric_names, test_results))
    print(f"Test metrics: {test_metrics}")
    
    # Predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    infer_seconds = time.perf_counter() - t_infer
    if TASK_CONFIGS[task]['output_activation'] == 'sigmoid':
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    else:
        y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Detailed metrics
    class_names = TASK_CONFIGS[task]['class_names']
    detailed_metrics = evaluate_predictions(y_test, y_pred, y_pred_proba, class_names)
    detailed_metrics.update(test_metrics)
    detailed_metrics['n_train'] = int(len(X_train))
    detailed_metrics['n_val'] = int(len(X_val))
    detailed_metrics['n_test'] = int(len(X_test))
    detailed_metrics['num_epochs_run'] = len(history.history['loss'])
    detailed_metrics['timing'] = {
        'data_load_preprocess_seconds': round(t_data - t0, 2),
        'train_seconds': round(train_seconds, 2),
        'test_inference_seconds': round(infer_seconds, 3),
        'inference_ms_per_sample': round(infer_seconds / len(X_test) * 1000, 3),
    }

    # Save model (already saved by checkpoint, but save final too)
    model.save(str(Path(output_dir) / f'bilstm_task{task}_final.keras'))

    # Save vectorization layer config
    vectorize_config = {
        'max_tokens': config['max_tokens'],
        'sequence_length': config['sequence_length'],
        'vocabulary': vectorize_layer.get_vocabulary()
    }
    with open(Path(output_dir) / f'vectorize_config_task{task}.json', 'w') as f:
        json.dump(vectorize_config, f)
    
    # Save history
    history_dict = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(Path(output_dir) / f'history_task{task}.json', 'w') as f:
        json.dump(history_dict, f, indent=2)
    
    # Save metrics
    metrics_file = Path(output_dir) / f'bilstm_task{task}_metrics.json'
    with open(metrics_file, 'w') as f:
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
        json.dump(convert(detailed_metrics), f, indent=2)

    # Save figures for the README / offline inspection
    figures_dir = DEFAULT_RESULTS_DIR / 'figures'
    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_training_history(
        history_dict, task,
        save_path=str(figures_dir / f'bilstm_task{task}_history.png')
    )
    plot_confusion_matrix(
        np.array(detailed_metrics['confusion_matrix']), class_names,
        title=f"Task {task} BiLSTM - Confusion Matrix",
        save_path=str(figures_dir / f'bilstm_task{task}_confusion_matrix.png')
    )

    print(f"\nModel and metrics saved to {output_dir}")

    return {
        'model': model,
        'vectorize_layer': vectorize_layer,
        'history': history_dict,
        'metrics': detailed_metrics,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'y_pred_proba': y_pred_proba
    }


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_pred_proba: np.ndarray,
    class_names: List[str]
) -> Dict:
    """Compute comprehensive evaluation metrics."""
    labels = list(range(len(class_names)))
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, labels=labels, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, labels=labels, average='macro', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, labels=labels, average='weighted', zero_division=0),
    }
    
    # Per-class metrics, always including all documented classes
    report = classification_report(
        y_true, y_pred, labels=labels, target_names=class_names,
        output_dict=True, zero_division=0
    )
    metrics['per_class'] = {}
    for cls in class_names:
        metrics['per_class'][cls] = {
            'precision': report[cls]['precision'],
            'recall': report[cls]['recall'],
            'f1': report[cls]['f1-score'],
            'support': int(report[cls]['support'])
        }
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    metrics['confusion_matrix'] = cm.tolist()
    
    return metrics


def plot_training_history(history: Dict, task: int, save_path: Optional[str] = None):
    """Plot training history."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Loss
    axes[0].plot(history['loss'], label='Train Loss')
    axes[0].plot(history['val_loss'], label='Val Loss')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Accuracy
    acc_key = 'accuracy' if 'accuracy' in history else 'acc'
    val_acc_key = 'val_accuracy' if 'val_accuracy' in history else 'val_acc'
    axes[1].plot(history[acc_key], label='Train Acc')
    axes[1].plot(history[val_acc_key], label='Val Acc')
    axes[1].set_title('Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True)
    
    # F1 (if available)
    f1_key = 'precision'  # Use precision as proxy if f1 not tracked
    val_f1_key = 'val_precision'
    if 'f1_score' in history:
        f1_key = 'f1_score'
        val_f1_key = 'val_f1_score'
    axes[2].plot(history.get(f1_key, []), label=f'Train {f1_key}')
    axes[2].plot(history.get(val_f1_key, []), label=f'Val {val_f1_key}')
    axes[2].set_title(f'{f1_key.capitalize()}')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel(f1_key.capitalize())
    axes[2].legend()
    axes[2].grid(True)
    
    plt.suptitle(f'Task {task} Training History', fontsize=14, fontweight='bold')
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None
):
    """Plot confusion matrix."""
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    plt.title(title)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Train BiLSTM model')
    parser.add_argument('--task', type=int, choices=[1, 2, 3], required=True, help='Task number (1, 2, or 3)')
    parser.add_argument('--data-dir', type=str, default=str(DEFAULT_DATA_DIR), help='Data directory')
    parser.add_argument('--output-dir', type=str, default=str(DEFAULT_OUTPUT_DIR), help='Output directory')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set proportion')
    parser.add_argument('--val-size', type=float, default=0.1, help='Validation set proportion')
    parser.add_argument('--epochs', type=int, default=20, help='Max epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--random-state', type=int, default=42, help='Random seed')
    
    args = parser.parse_args()
    
    model_config = MODEL_CONFIG.copy()
    model_config['epochs'] = args.epochs
    model_config['batch_size'] = args.batch_size
    model_config['learning_rate'] = args.lr
    
    result = train_model(
        task=args.task,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        test_size=args.test_size,
        val_size=args.val_size,
        random_state=args.random_state,
        model_config=model_config
    )


if __name__ == "__main__":
    # Configure TensorFlow
    tf.get_logger().setLevel('ERROR')
    tf.keras.utils.set_random_seed(42)
    
    main()