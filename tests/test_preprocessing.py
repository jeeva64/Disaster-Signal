import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / 'src'))

from preprocessing import TextPreprocessor  # noqa: E402


def test_clean_text_handles_dataset_noise():
    preprocessor = TextPreprocessor()
    cleaned = preprocessor.clean_text(
        'Flood andamp rescue http://example.com multi stop'
    )
    assert '&' in cleaned
    assert '...' in cleaned
    assert 'http' not in cleaned


def test_preprocess_preserves_negation_and_disaster_terms():
    preprocessor = TextPreprocessor()
    tokens = preprocessor.preprocess(
        'This is not a flood but there is no rescue yet',
        return_tokens=True,
    )
    assert 'not' in tokens
    assert 'no' in tokens
    assert 'flood' in tokens
    assert 'rescue' in tokens


def test_preprocess_drops_punctuation_only_tokens():
    preprocessor = TextPreprocessor()
    tokens = preprocessor.preprocess('flood !!! ???', return_tokens=True)
    assert 'flood' in tokens
    assert '!' not in tokens
    assert '?' not in tokens


def test_non_string_input_returns_empty():
    preprocessor = TextPreprocessor()
    assert preprocessor.preprocess(None) == ''
    assert preprocessor.preprocess(123) == ''
