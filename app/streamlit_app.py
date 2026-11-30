"""
DisasterSignal Streamlit triage demo.

Educational prototype. Not for emergency use.
"""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT / 'src'))

from predict import (  # noqa: E402
    CascadePredictor,
    DEFAULT_MODEL_DIR,
    DEFAULT_REVIEW_THRESHOLD,
    TASK_CONFIGS,
)


DISCLAIMER = 'Educational prototype. Not for emergency use.'
ATTRIBUTION = (
    'Dataset: Sinha, Nath, Swain (2026), Hierarchical Disaster Tweet '
    'Classification Corpus, Mendeley Data, DOI 10.17632/psv6b4zy9f.1, CC BY 4.0.'
)

SAMPLE_MESSAGES = {
    'Flood warning': 'flood warning water rising fast in kathmandu please move to higher ground',
    'Earthquake damage': 'earthquake damaged roads and hospital need food and medicine urgently',
    'Non-disaster tweet': 'just watched a funny movie last night with friends',
    'Donation request': 'donations and volunteers needed at relief camp chilime',
}


st.set_page_config(
    page_title='DisasterSignal',
    page_icon='🚨',
    layout='wide',
    initial_sidebar_state='expanded',
)

st.title('DisasterSignal')
st.caption('Three-stage disaster tweet classification — educational research prototype')
st.error(DISCLAIMER, icon='⚠️')


@st.cache_resource
def load_predictor(model_dir: str):
    return CascadePredictor(model_dir=model_dir, model_types=('baseline', 'bilstm'))


@st.cache_data
def load_metrics(model_dir: str):
    rows = []
    for model_type in ('baseline', 'bilstm'):
        for task in (1, 2, 3):
            path = Path(model_dir) / f'{model_type}_task{task}_metrics.json'
            with open(path, 'r', encoding='utf-8') as f:
                m = json.load(f)
            rows.append({
                'Model': 'TF-IDF + LogReg' if model_type == 'baseline' else 'BiLSTM',
                'Task': f"{task} — {TASK_CONFIGS[task]['name']}",
                'Accuracy': m['accuracy'],
                'F1 (macro)': m['f1_macro'],
                'F1 (weighted)': m['f1_weighted'],
                'Test rows': int(m['n_test']),
            })
    return pd.DataFrame(rows)


with st.sidebar:
    st.header('Controls')
    model_type = st.radio(
        'Model',
        options=['baseline', 'bilstm'],
        format_func=lambda x: 'TF-IDF + Logistic Regression' if x == 'baseline' else 'BiLSTM',
        help='Both models were trained on the same deduplicated data and evaluated on held-out tweets.',
    )
    threshold = st.slider(
        'Experimental human-review threshold',
        min_value=0.50,
        max_value=0.99,
        value=DEFAULT_REVIEW_THRESHOLD,
        step=0.01,
        help=(
            'If any executed stage is below this confidence, the demo suggests human review. '
            'This is NOT a validated safety threshold.'
        ),
    )
    st.markdown('---')
    st.subheader('Cascade')
    st.markdown(
        '1. Disaster or not?\n'
        '2. If disaster: flood or earthquake?\n'
        '3. If disaster: what support is needed?'
    )
    st.markdown('---')
    st.warning(DISCLAIMER, icon='⚠️')
    st.caption(ATTRIBUTION)


try:
    predictor = load_predictor(str(DEFAULT_MODEL_DIR))
    metrics_df = load_metrics(str(DEFAULT_MODEL_DIR))
except Exception as exc:
    st.exception(exc)
    st.stop()


left, right = st.columns([1.2, 1])

with left:
    st.subheader('Classify a message')
    sample_choice = st.selectbox(
        'Try a sample message',
        options=['(write your own)'] + list(SAMPLE_MESSAGES.keys()),
    )
    default_text = SAMPLE_MESSAGES.get(sample_choice, '')
    text = st.text_area(
        'Tweet text',
        value=default_text,
        height=140,
        placeholder='Paste a tweet-like message here...',
    )
    run = st.button('Run cascade', type='primary', width='stretch')

    if run:
        if not text.strip():
            st.warning('Enter a message first.')
        else:
            with st.spinner('Running the three-stage cascade...'):
                result = predictor.predict_text(
                    text, model_type=model_type, review_threshold=threshold
                )

            st.markdown('#### Result path')
            st.markdown(' → '.join(f'**{label}**' for label in result['path']))

            if result['review_suggested']:
                st.warning(
                    f"Human review suggested (lowest confidence "
                    f"{result['min_confidence']:.2f} < {threshold:.2f}). "
                    'Experimental flag only — not a safety decision.'
                )
            else:
                st.success(
                    f"Lowest confidence {result['min_confidence']:.2f} "
                    f"is at or above the experimental threshold."
                )

            st.markdown('#### Stage details')
            for stage in result['stages']:
                with st.container(border=True):
                    st.markdown(
                        f"**Stage {stage['task']} — {stage['name']}:** {stage['label']}"
                    )
                    st.progress(
                        float(stage['confidence']),
                        text=f"Confidence: {stage['confidence']:.3f}",
                    )

            with st.expander('Preprocessed text'):
                st.code(result['processed_text'] or '(empty after preprocessing)')

with right:
    st.subheader('Measured performance')
    st.caption('Held-out test results from `models/*_metrics.json` — no fabricated values.')
    st.dataframe(
        metrics_df.style.format({
            'Accuracy': '{:.4f}',
            'F1 (macro)': '{:.4f}',
            'F1 (weighted)': '{:.4f}',
        }),
        width='stretch',
        hide_index=True,
    )

    st.subheader('How to read this')
    st.markdown(
        '- **Task 1** decides whether the message is disaster-related.\n'
        '- **Task 2** is only reached for predicted disasters and chooses flood or earthquake.\n'
        '- **Task 3** is only reached after a disaster type and predicts the support class.\n'
        '- Stopped stages are not guessed; the path shows exactly what ran.'
    )

st.markdown('---')
st.caption(DISCLAIMER)
st.caption(ATTRIBUTION)
