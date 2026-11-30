import re
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / 'src'))

from data_loader import DataLoader, EXPECTED_LABELS  # noqa: E402


DATA_DIR = Path(__file__).resolve().parent.parent / 'dataset' / 'dataset'


def _normalize(text: str) -> str:
    return re.sub(r'\s+', ' ', str(text).lower()).strip()


def test_task1_combined_data_is_deduplicated_and_labelled():
    df = DataLoader(str(DATA_DIR)).load_task1_data(combine=True)
    keys = [_normalize(text) for text in df['Tweet_text']]
    assert len(keys) == len(set(keys))
    assert set(df['Target'].unique()) <= EXPECTED_LABELS[1]


def test_task2_combined_data_has_three_classes():
    df = DataLoader(str(DATA_DIR)).load_task2_data(combine=True)
    assert set(df['Target'].unique()) == EXPECTED_LABELS[2]
    keys = [_normalize(text) for text in df['Tweet_text']]
    assert len(keys) == len(set(keys))


def test_task3_combined_data_uses_documented_help_labels():
    df = DataLoader(str(DATA_DIR)).load_task3_data(combine=True)
    assert set(df['Help'].unique()) == EXPECTED_LABELS[3]
    assert set(df['Target'].unique()) == {1, 2}
