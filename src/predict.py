"""
Inference utilities for the DisasterSignal three-stage cascade.

The same preprocessing, label order, and cascade rules are used by the
Streamlit demo and the offline evaluation script.
"""

from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pickle
import tensorflow as tf

from preprocessing import TextPreprocessor


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_DIR = PROJECT_ROOT / 'models'

TASK_CONFIGS = {
    1: {
        'name': 'Disaster detection',
        'class_names': ['Non-disaster', 'Disaster'],
        'binary': True,
    },
    2: {
        'name': 'Disaster type',
        'class_names': ['Non-disaster', 'Flood', 'Earthquake'],
        'binary': False,
    },
    3: {
        'name': 'Humanitarian support',
        'class_names': [
            'Other useful information',
            'Donations and volunteering',
            'Sympathy and support',
            'Food and Medicine',
            'Infrastructure and utilities',
        ],
        'binary': False,
    },
}

MODEL_TYPES = ('baseline', 'bilstm')
DEFAULT_REVIEW_THRESHOLD = 0.70


class CascadePredictor:
    """Load trained models and run the hierarchical disaster cascade."""

    def __init__(
        self,
        model_dir: str | Path = DEFAULT_MODEL_DIR,
        model_types: Sequence[str] = MODEL_TYPES,
        review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    ):
        self.model_dir = Path(model_dir)
        self.model_types = tuple(model_types)
        self.review_threshold = float(review_threshold)
        self.preprocessor = TextPreprocessor()
        self.models: Dict[str, Dict[int, object]] = {}

        for model_type in self.model_types:
            if model_type not in MODEL_TYPES:
                raise ValueError(f"Unknown model type: {model_type}")
            self.models[model_type] = self._load_models(model_type)

    def _load_models(self, model_type: str) -> Dict[int, object]:
        loaded = {}
        for task in (1, 2, 3):
            if model_type == 'baseline':
                path = self.model_dir / f'baseline_task{task}.pkl'
                with open(path, 'rb') as f:
                    artifact = pickle.load(f)
                loaded[task] = artifact['pipeline']
            else:
                # _final is saved after early stopping restores the best weights.
                path = self.model_dir / f'bilstm_task{task}_final.keras'
                loaded[task] = tf.keras.models.load_model(path, compile=False)
        return loaded

    def preprocess(self, texts: Sequence[str]) -> List[str]:
        """Apply the exact preprocessing used during training."""
        return [self.preprocessor.preprocess(text) for text in texts]

    def predict_proba(
        self,
        task: int,
        texts: Sequence[str],
        model_type: str,
    ) -> np.ndarray:
        """Return class probabilities for one task."""
        processed = self.preprocess(texts)
        if not processed:
            n_classes = 1 if TASK_CONFIGS[task]['binary'] else len(TASK_CONFIGS[task]['class_names'])
            return np.empty((0, n_classes), dtype=float)

        model = self.models[model_type][task]
        if model_type == 'baseline':
            proba = np.asarray(model.predict_proba(processed), dtype=float)
        else:
            raw = model.predict(
                tf.constant(processed, dtype=tf.string),
                verbose=0,
                batch_size=32,
            )
            raw = np.asarray(raw, dtype=float)
            if TASK_CONFIGS[task]['binary']:
                positive = raw.reshape(-1)
                proba = np.column_stack([1.0 - positive, positive])
            else:
                proba = raw

        if proba.ndim != 2:
            raise ValueError(f"Unexpected probability shape for task {task}: {proba.shape}")
        return proba

    def run_cascade_batch(
        self,
        texts: Sequence[str],
        model_type: str,
        review_threshold: float | None = None,
    ) -> Dict[str, np.ndarray]:
        """
        Run the three-stage cascade over a batch.

        Stages are skipped when an earlier stage routes the message away:
        Task 1 must predict Disaster and Task 2 must predict Flood or
        Earthquake before Task 3 runs. Skipped stages use -1 and NaN.
        """
        if model_type not in self.models:
            raise ValueError(f"Model type '{model_type}' was not loaded")
        threshold = self.review_threshold if review_threshold is None else float(review_threshold)
        n = len(texts)

        task1_proba = self.predict_proba(1, texts, model_type)
        task1_pred = np.argmax(task1_proba, axis=1).astype(int)
        task1_conf = np.max(task1_proba, axis=1)

        task2_pred = np.full(n, -1, dtype=int)
        task2_conf = np.full(n, np.nan, dtype=float)
        reached_task2 = task1_pred == 1

        if reached_task2.any():
            task2_texts = [texts[i] for i in np.flatnonzero(reached_task2)]
            task2_proba = self.predict_proba(2, task2_texts, model_type)
            idx = np.flatnonzero(reached_task2)
            task2_pred[idx] = np.argmax(task2_proba, axis=1).astype(int)
            task2_conf[idx] = np.max(task2_proba, axis=1)

        task3_pred = np.full(n, -1, dtype=int)
        task3_conf = np.full(n, np.nan, dtype=float)
        reached_task3 = reached_task2 & np.isin(task2_pred, [1, 2])

        if reached_task3.any():
            task3_texts = [texts[i] for i in np.flatnonzero(reached_task3)]
            task3_proba = self.predict_proba(3, task3_texts, model_type)
            idx = np.flatnonzero(reached_task3)
            task3_pred[idx] = np.argmax(task3_proba, axis=1).astype(int)
            task3_conf[idx] = np.max(task3_proba, axis=1)

        conf_by_stage = np.full((n, 3), np.nan, dtype=float)
        conf_by_stage[:, 0] = task1_conf
        conf_by_stage[reached_task2, 1] = task2_conf[reached_task2]
        conf_by_stage[reached_task3, 2] = task3_conf[reached_task3]
        min_conf = np.nanmin(conf_by_stage, axis=1) if n else np.full(0, np.nan)

        return {
            'task1_pred': task1_pred,
            'task1_confidence': task1_conf,
            'task2_pred': task2_pred,
            'task2_confidence': task2_conf,
            'task3_pred': task3_pred,
            'task3_confidence': task3_conf,
            'reached_task2': reached_task2,
            'reached_task3': reached_task3,
            'min_confidence': min_conf,
            'review_suggested': (min_conf < threshold) if n else np.full(0, False),
        }

    def predict_text(
        self,
        text: str,
        model_type: str = 'baseline',
        review_threshold: float | None = None,
    ) -> Dict:
        """Run the cascade for a single message and return a display-friendly result."""
        batch = self.run_cascade_batch(
            [text], model_type=model_type, review_threshold=review_threshold
        )
        stages = []
        for task in (1, 2, 3):
            pred = int(batch[f'task{task}_pred'][0])
            if pred < 0:
                continue
            conf = float(batch[f'task{task}_confidence'][0])
            stages.append({
                'task': task,
                'name': TASK_CONFIGS[task]['name'],
                'label': TASK_CONFIGS[task]['class_names'][pred],
                'label_index': pred,
                'confidence': conf,
            })

        return {
            'raw_text': text,
            'processed_text': self.preprocessor.preprocess(text),
            'model_type': model_type,
            'stages': stages,
            'path': [stage['label'] for stage in stages],
            'min_confidence': float(batch['min_confidence'][0]),
            'review_suggested': bool(batch['review_suggested'][0]),
        }
