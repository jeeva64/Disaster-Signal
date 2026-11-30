# DisasterSignal

**Disaster Information Classification & Humanitarian Triage — An Educational NLP/Deep Learning Prototype**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)](https://python.org)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange.svg)](https://tensorflow.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Educational%20Prototype-orange.svg)]()

---

## ⚠️ Important Disclaimer

> **Educational prototype. Not for emergency use.**
>
> **This repository is an independent educational project developed to explore NLP and Deep Learning techniques for disaster-related information classification. It is not an operational emergency response system. Model predictions require human verification and must not be used for real-world disaster response decisions.**

---

## 📋 Table of Contents

- [Problem Statement](#-problem-statement)
- [Project Objectives](#-project-objectives)
- [Dataset](#-dataset)
- [Methodology](#-methodology)
- [Model Architecture](#-model-architecture)
- [Installation](#-installation)
- [Usage](#-usage)
- [Results](#-results)
- [Limitations](#-limitations)
- [Ethical Considerations](#-ethical-considerations)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [License & Attribution](#-license--attribution)

---

## 🎯 Problem Statement

During disasters, social media platforms generate massive volumes of unstructured text. Humanitarian organizations need automated systems to rapidly classify this information for situational awareness and response prioritization. However, building such systems requires addressing:

- **Noisy, informal text** (social media shorthand, missing punctuation, HTML entities)
- **Hierarchical classification** (disaster detection → type classification → humanitarian category)
- **Class imbalance** across disaster types and humanitarian categories
- **Domain shift** between geographic regions (Nepal vs India)
- **Interpretability** for human-in-the-loop triage

---

## 🎓 Project Objectives

1. **Learn practical NLP/Deep Learning** — Implement end-to-end pipeline from raw text to deployed model
2. **Compare traditional ML vs Deep Learning** — TF-IDF + Logistic Regression vs BiLSTM
3. **Build a humanitarian triage interface** — Streamlit app demonstrating cascade classification
4. **Produce a reproducible, documented GitHub repository** — Suitable for portfolio/learning reference

---

## 📊 Dataset

### Source
**Hierarchical Disaster Tweet Classification Corpus (India + Nepal)**
- **DOI**: 10.17632/psv6b4zy9f.1
- **License**: CC BY 4.0 — Attribution required
- **Authors**: Sinha, U., Nath, B., Swain, K. (2026)
- **Platform**: Mendeley Data

### Structure — Three-Stage Hierarchy

| Stage | Task | Labels | Description |
|-------|------|--------|-------------|
| **Task 1** | Disaster vs Non-disaster | `0` = non-disaster, `1` = disaster | Binary detection |
| **Task 2** | Disaster Type | `0` = non-disaster, `1` = flood, `2` = earthquake | 3-class classification |
| **Task 3** | Humanitarian Support (5 classes) | See below | Fine-grained labelling (disaster tweets only) |

### Task 3 Humanitarian Classes

| Class | Meaning |
|-------|---------|
| **Other useful information** | Updates, helplines, official bulletins, aftershock/flood alerts |
| **Donations and volunteering** | Relief, NDRF/Army, blood camps, volunteer calls |
| **Sympathy and support** | Prayers, condolences, solidarity |
| **Food and Medicine** | Casualties, hospitals, water, ration, medical need |
| **Infrastructure and utilities** | Roads, airports, power, buildings, bridges |

### Files (7 CSVs)

| File | Task | Rows | Key Fields |
|------|------|------|------------|
| `TweetMasterData.csv` | 1 | 33,369 | `Tweet_id`, `Target`, `Tweet_text` |
| `INDIANTWEETMASTER.csv` | 1 | 17,000 | Same as above |
| `TWEETDATASET( CLASS 0,1 AND 2).csv` | 2 | 15,435 | `Tweet_id`, `Target` (0/1/2), `Tweet_text` |
| `INDIANTWEETDATASET.csv` | 2 | 13,600 | Same as above |
| `NEPALEARTHQUAKE.csv` | 3 | 5,778 | `Tweet_id`, `Tweet_text`, `Target`=2, `Help` |
| `INDIANEARTHQUAKE.csv` | 3 | 9,200 | + `State`, `City`, `Seismic_zone` |
| `INDIANFLOOD.csv` | 3 | 7,200 | Same as earthquake, `Target`=1 |

### Dataset Characteristics
- **Noisy text**: Lowercased, missing punctuation, HTML entities (`andamp` → `&`, `multi stop` → `...`)
- **Class imbalance**: Present in all tasks (e.g., Task 3: "Infrastructure" ≈ 348 vs "Other useful" ≈ 2,584)
- **Geographic coverage**: Nepal (CrisisLex) + India (28 states + 8 UTs)
- **Suggested split**: 80/20 stratified by target labels

---

## 🔬 Methodology

### Stage 1: Dataset Exploration
- Load all 7 CSV files, verify schemas match documentation
- Analyze missing values, duplicates, class distributions
- Visualize imbalance with bar charts and heatmaps
- Inspect representative samples per class
- Check for data leakage (same tweet in train/test)

### Stage 2: NLP Preprocessing (NLTK)
```
Raw Text → HTML Entity Decoding → Lowercasing → Tokenization
    → Stopword Removal (preserve negations: not, no, never)
    → Punctuation/Special Char Handling → Vocabulary Analysis
```
- Compare raw vs cleaned text distributions
- Preserve disaster-specific terms (e.g., "earthquake", "flood", "rescue", "casualty")

### Stage 3: Traditional ML Baseline
- **Vectorization**: TF-IDF (unigram + bigram, max_features=20,000)
- **Classifier**: Logistic Regression with `class_weight='balanced'`
- **Evaluation**: Accuracy, Precision, Recall, Macro F1, Weighted F1, Per-class F1, Confusion Matrix
- Separate baselines for each of the 3 tasks

### Stage 4: Deep Learning (TensorFlow/Keras)
```
TextVectorization (max_tokens=20k, seq_len=96)
    → Embedding (dim=128)
    → Bidirectional LSTM (64 units, dropout=0.3, recurrent_dropout=0.3)
    → Dense Output:
        Task 1: 1 unit + Sigmoid (binary_crossentropy)
        Task 2: 3 units + Softmax (sparse_categorical_crossentropy)
        Task 3: 5 units + Softmax (sparse_categorical_crossentropy)
```
- **Callbacks**: EarlyStopping(patience=3), ModelCheckpoint, ReduceLROnPlateau(factor=0.5, patience=2)
- **Optimizer**: Adam (lr=1e-3)
- **Split**: 80/20 stratified, seed=42

### Stage 5: Model Comparison & Error Analysis
- Side-by-side metrics tables (Baseline vs BiLSTM)
- Training time comparison
- Loss/accuracy curves visualization
- Confusion matrices per task
- Qualitative error analysis: sample misclassified tweets per class

### Stage 6: Streamlit Humanitarian Triage App
**Features:**
1. Input disaster-related message
2. Cascade prediction: Task 1 → Task 2 → Task 3 (if disaster)
3. Display predicted labels + confidence scores at each stage
4. Show hierarchy path (e.g., "Disaster → Earthquake → Food and Medicine")
5. **Configurable confidence threshold** for "⚠️ Flag for human review" (experimental setting)
6. Sample message gallery with predictions
7. **Sample messages** for quick manual testing
8. **Prominent disclaimer**: Educational prototype, requires human verification

---

## 🏗️ Model Architecture

### Bidirectional LSTM Details

```
Input (batch, 96) → TextVectorization → Embedding (20000, 128)
    → Bidirectional(LSTM(64, return_sequences=False, dropout=0.3, recurrent_dropout=0.3))
    → Dense(64, activation='relu')
    → Dropout(0.3)
    → Dense(num_classes, activation='sigmoid/softmax')
```

**Hyperparameters:**
| Parameter | Value |
|-----------|-------|
| Vocabulary size | 20,000 |
| Sequence length | 96 |
| Embedding dim | 128 |
| LSTM units | 64 (bidirectional → 128) |
| Dropout | 0.3 |
| Recurrent dropout | 0.3 |
| Dense hidden | 64 |
| Output activation | Sigmoid (Task 1) / Softmax (Tasks 2,3) |
| Loss | Binary CE / Sparse Categorical CE |
| Optimizer | Adam (1e-3) |
| Batch size | 32 |
| Epochs | 20 (early stopping) |

---

## 💾 Installation

### Prerequisites
- Python 3.10+
- Git
- (Optional) NVIDIA GPU for faster training
- On this development machine, TensorFlow must run in **WSL2 Ubuntu** because Windows Smart App Control blocks unsigned TensorFlow DLLs. CPU-only training works.

### Setup
```bash
# Clone repository
git clone https://github.com/jeeva64/disaster-signal.git
cd disaster-signal

# Create virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Download NLTK data
python -c "import nltk; nltk.download(['stopwords', 'punkt', 'punkt_tab', 'wordnet', 'omw-1.4'])"
```

### Requirements (`requirements.txt`)
```txt
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
tensorflow>=2.13.0
nltk>=3.8
matplotlib>=3.7.0
seaborn>=0.12.0
streamlit>=1.25.0
jupyterlab>=4.0.0
pytest>=7.4.0
ipykernel>=6.25.0
```

---

## 🚀 Usage

### 1. Run Jupyter Notebooks (Exploration & Training)
```bash
jupyter lab
# Open notebooks/01_dataset_exploration.ipynb through 04_tensorflow_model.ipynb
```

### 2. Train Models from Command Line
```bash
# Traditional ML baseline
python src/train_baseline.py --task 1  # or 2, 3

# Deep Learning model
python src/train_deep_learning.py --task 1  # or 2, 3
```

### 3. Run Streamlit Triage App
```bash
streamlit run app/streamlit_app.py
```
Then open http://localhost:8501 in your browser.

### 4. Run Tests
```bash
pytest tests/ -v
```

---

## 📈 Results

All numbers below are measured on held-out test splits from the deduplicated India + Nepal corpus using seed `42`. No values are estimated. Full machine-readable results are in `results/evaluation.json` and `results/comparison.md`.

### Per-task model comparison

| Task | Model | Accuracy | Macro F1 | Weighted F1 | Fit/train (s) | Inference (ms/sample) | Test rows |
|------|-------|----------|----------|-------------|---------------|-----------------------|-----------|
| 1 — Disaster detection | TF-IDF + LogReg | 0.8810 | 0.8793 | 0.8813 | 4.92 | 0.040 | 10,059 |
| 1 — Disaster detection | BiLSTM | 0.8752 | 0.8742 | 0.8758 | 401.04 | 1.512 | 10,059 |
| 2 — Disaster type | TF-IDF + LogReg | 0.9548 | 0.9560 | 0.9547 | 5.15 | 0.046 | 5,304 |
| 2 — Disaster type | BiLSTM | 0.9544 | 0.9554 | 0.9543 | 233.58 | 1.928 | 5,304 |
| 3 — Humanitarian support | TF-IDF + LogReg | 0.8798 | 0.8642 | 0.8804 | 10.84 | 0.042 | 4,384 |
| 3 — Humanitarian support | BiLSTM | 0.8641 | 0.8448 | 0.8652 | 317.86 | 1.890 | 4,384 |

**Timing notes.** Baseline `fit/train` is `fit_seconds` only; 5-fold cross-validation added 3.88–5.47 s per task. BiLSTM `fit/train` is `model.fit` wall time with early stopping and `ReduceLROnPlateau`; data loading/preprocessing is reported separately in `models/*_metrics.json`. Inference was measured on CPU in WSL2. On this dataset the linear baseline matches or slightly exceeds the BiLSTM while training roughly two orders of magnitude faster.

### End-to-end cascade on the Task 3 test split

Both models were evaluated on the same deterministic held-out Task 3 rows. Task 1 truth is disaster for every row; Task 2 truth is flood (1) or earthquake (2); Task 3 truth is the humanitarian-support class.

| Model | Task 1 accuracy | Task 2 accuracy (reached) | Task 3 accuracy (reached) | End-to-end accuracy | Reached Task 3 | Review suggested |
|-------|-----------------|---------------------------|---------------------------|---------------------|----------------|------------------|
| TF-IDF + LogReg | 0.9366 | 0.9988 | 0.9010 | **0.8431** | 93.59% | 23.95% |
| BiLSTM | 0.9065 | 0.9980 | 0.9033 | **0.8171** | 90.56% | 17.77% |

`Review suggested` is the fraction of tweets where the lowest stage confidence fell below the experimental `0.70` threshold. It is **not** a calibrated safety signal.

### Task 3 per-class performance

Documented class order is used for every Task 3 model (no alphabetical label encoding).

| Class | Baseline precision | Baseline recall | Baseline F1 | Baseline support | BiLSTM precision | BiLSTM recall | BiLSTM F1 | BiLSTM support |
|-------|--------------------|-----------------|-------------|------------------|------------------|---------------|-----------|----------------|
| Other useful information | 0.9247 | 0.8679 | 0.8954 | 1,938 | 0.9414 | 0.8375 | 0.8864 | 1,938 |
| Donations and volunteering | 0.8418 | 0.8794 | 0.8602 | 829 | 0.8594 | 0.8552 | 0.8573 | 829 |
| Sympathy and support | 0.8973 | 0.9135 | 0.9054 | 775 | 0.8210 | 0.9290 | 0.8717 | 775 |
| Food and Medicine | 0.8402 | 0.8932 | 0.8659 | 571 | 0.7950 | 0.8967 | 0.8428 | 571 |
| Infrastructure and utilities | 0.7525 | 0.8413 | 0.7944 | 271 | 0.7134 | 0.8266 | 0.7658 | 271 |

### Confusion matrices

Held-out confusion matrices are committed as images:

- Task 1: [TF-IDF + LogReg](results/figures/baseline_task1_confusion_matrix.png) · [BiLSTM](results/figures/bilstm_task1_confusion_matrix.png)
- Task 2: [TF-IDF + LogReg](results/figures/baseline_task2_confusion_matrix.png) · [BiLSTM](results/figures/bilstm_task2_confusion_matrix.png)
- Task 3: [TF-IDF + LogReg](results/figures/baseline_task3_confusion_matrix.png) · [BiLSTM](results/figures/bilstm_task3_confusion_matrix.png)

Training/validation curves are in `results/figures/bilstm_taskN_history.png`.

### Streamlit demo

The screenshot below is a real browser capture of `streamlit run app/streamlit_app.py` using the TF-IDF + LogReg cascade, the flood sample message, and the experimental review threshold of `0.70`. It shows the hierarchy path, stage confidences, review flag, and measured-performance table.

![DisasterSignal Streamlit cascade demo](results/figures/streamlit_screenshot.png)

---

## ⚠️ Limitations

1. **Educational prototype only** — Not validated for production emergency use
2. **Dataset scope** — Limited to India/Nepal, flood/earthquake, English/Hinglish tweets
3. **No geographic extraction** — Model doesn't predict location, severity, or victim counts
4. **Class imbalance** — Minority classes (Infrastructure) have fewer samples
5. **No temporal modeling** — Treats each tweet independently
6. **Single language** — Primarily English; code-mixed Hinglish not explicitly handled
7. **Static vocabulary** — No adaptation to emerging disaster terminology
8. **Confidence thresholds** — Experimental; not calibrated safety thresholds

---

## 🛡️ Ethical Considerations

- **Human-in-the-loop required** — Predictions include confidence and an experimental review flag; the configurable threshold is NOT a validated safety threshold
- **No real-time deployment** — This is a static analysis tool, not a monitoring system
- **Bias awareness** — Training data reflects Twitter demographics (urban, younger, English-speaking)
- **Privacy** — Uses public tweets only; no PII collection
- **Misuse potential** — Could be misinterpreted as authoritative; prominent disclaimers throughout
- **Attribution** — CC BY 4.0 license respected; original authors credited

---

## 🔮 Future Improvements

- [ ] Transformer-based models (BERT, DistilBERT, CrisisBERT)
- [ ] Multi-label classification for Task 3 (tweets can have multiple humanitarian intents)
- [ ] Geographic entity recognition (location extraction)
- [ ] Temporal modeling (tweet sequences during evolving disasters)
- [ ] Cross-lingual support (Hindi, Nepali, regional languages)
- [ ] Active learning loop for human feedback integration
- [ ] Uncertainty quantification (Monte Carlo dropout, ensembles)
- [ ] Model card and datasheet documentation

---

## 📚 References

1. **Dataset Paper**: Sinha, U., Nath, B., Swain, K. (2026). *Hierarchical Disaster Tweet Classification Corpus (India + Nepal)*. Mendeley Data. DOI: 10.17632/psv6b4zy9f.1
2. **CrisisNLP / CrisisLex**: Imran et al., *Processing Social Media Data in Crisis Situations*
3. **TensorFlow Text Classification Tutorial**: https://www.tensorflow.org/tutorials/keras/text_classification
4. **NLTK Book**: Bird, Klein, Loper (2009). *Natural Language Processing with Python*
5. **Scikit-learn Text Analytics**: https://scikit-learn.org/stable/tutorial/text_analytics/
6. **Humanitarian Information Triage**: UN OCHA guidelines on information management

---

## 📄 License & Attribution

### Project Code
**MIT License** — See [LICENSE](LICENSE) for details.

### Dataset Attribution (CC BY 4.0)
> Sinha, Ujjwal; Nath, Basudev; Swain, Kaliprasanna (2026). *Hierarchical Disaster Tweet Classification Corpus (India + Nepal)*. Mendeley Data, V1. DOI: 10.17632/psv6b4zy9f.1

This project uses the dataset under CC BY 4.0 terms. Any redistribution of the dataset must include this attribution.

---

## 🤝 Contributing

This is an educational project. Issues and PRs welcome for:
- Bug fixes
- Documentation improvements
- Additional baseline models
- Evaluation metric additions

Please maintain the educational focus and disclaimer requirements.

---

**Built with 🧠 for learning | Not for emergency response**