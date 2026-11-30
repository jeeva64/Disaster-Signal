import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / 'src'))

from predict import CascadePredictor, DEFAULT_MODEL_DIR  # noqa: E402


def test_single_message_cascade_structure():
    predictor = CascadePredictor(
        model_dir=DEFAULT_MODEL_DIR, model_types=('baseline',)
    )
    result = predictor.predict_text(
        'flood warning water rising fast please move to higher ground',
        model_type='baseline',
    )

    assert 1 <= len(result['stages']) <= 3
    assert len(result['path']) == len(result['stages'])
    for stage in result['stages']:
        assert 0.0 <= stage['confidence'] <= 1.0
        assert stage['label']
    assert isinstance(result['review_suggested'], bool)


def test_batch_cascade_matches_single_result_shape():
    predictor = CascadePredictor(
        model_dir=DEFAULT_MODEL_DIR, model_types=('baseline',)
    )
    texts = [
        'earthquake damaged the bridge need emergency help',
        'just a normal conversation about the weekend',
    ]
    batch = predictor.run_cascade_batch(texts, model_type='baseline')

    assert len(batch['task1_pred']) == 2
    assert len(batch['task1_confidence']) == 2
    assert len(batch['task2_pred']) == 2
    assert len(batch['task3_pred']) == 2


def test_threshold_changes_review_flag():
    predictor = CascadePredictor(
        model_dir=DEFAULT_MODEL_DIR, model_types=('baseline',)
    )
    text = 'flood relief camp needs donations and food'
    low = predictor.predict_text(text, model_type='baseline', review_threshold=0.0)
    high = predictor.predict_text(text, model_type='baseline', review_threshold=1.01)

    assert low['review_suggested'] is False
    assert high['review_suggested'] is True
