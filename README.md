# 🔍 Neuro-Symbolic Financial Statement Fraud Detection

> **Capstone Project** — Final Year B.E. / B.Tech  
> Temporal Reasoning & Explainable Audit Trails using Neuro-Symbolic AI

---

## 📌 Project Overview

Existing AI-based fraud detection systems trade accuracy for explainability.  
This project builds a **5-layer neuro-symbolic pipeline** that achieves both:

| Layer | Component | Role |
|-------|-----------|------|
| 1 | Data Preprocessing | Time-series windows from JarFraud AAER dataset |
| 2 | LSTM Autoencoder | Per-feature anomaly scores (unsupervised) |
| 3 | Confidence Grounding | Hard / Soft / Normal tier conversion → RDFLib KB |
| 4 | Prolog Inference Engine | Beneish M-Score + Dechow F-Score + Temporal rules |
| 5 | Benchmarking | vs XGBoost + SHAP/LIME (faithfulness & stability) |

**Target:** AUC-ROC ≥ 0.80 with fully auditable reasoning traces.

---

## 🚀 Setup Instructions

### Prerequisites

- Python 3.10 or higher
- [SWI-Prolog](https://www.swi-prolog.org/download/stable) — **must be installed separately**
- Git

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd fraud_detection
pip install -r requirements.txt
```

### 2. Install SWI-Prolog

**Windows:**
```
Download installer from https://www.swi-prolog.org/download/stable
Add SWI-Prolog to PATH during installation
```

**Ubuntu/Debian:**
```bash
sudo apt-get install swi-prolog
```

**macOS:**
```bash
brew install swi-prolog
```

**Verify PySwip bridge works:**
```python
from pyswip import Prolog
p = Prolog()
p.assertz("fact(test)")
print(list(p.query("fact(X)")))  # → [{'X': 'test'}]
```

### 3. Download Dataset

Download the JarFraud dataset CSV and place it at:
```
data/raw/financial_fraud.csv
```

Dataset source: https://github.com/JarFraud/FraudDetection

---

## 📁 Project Structure

```
fraud_detection/
├── config.py                   ← All constants, paths, hyperparameters
├── requirements.txt
├── README.md
│
├── data/
│   ├── raw/                    ← Put JarFraud CSV here
│   └── processed/              ← Auto-generated after preprocessing
│
├── src/
│   ├── preprocessing/          ← Data loading, windowing, scaling
│   │   └── data_loader.py
│   ├── neural/                 ← LSTM Autoencoder (PyTorch)
│   │   ├── autoencoder.py
│   │   └── trainer.py
│   ├── grounding/              ← Confidence grounding + RDFLib KB
│   │   ├── grounder.py
│   │   └── knowledge_base.py
│   ├── symbolic/               ← PySwip bridge + inference traces
│   │   └── prolog_engine.py
│   ├── benchmarking/           ← XGBoost, SHAP, LIME, metrics
│   │   ├── baseline.py
│   │   └── evaluator.py
│   └── pipeline.py             ← End-to-end runner
│
├── rules/
│   └── fraud_rules.pl          ← Prolog rule base (15-20 rules)
│
├── models/                     ← Saved model checkpoints (auto-created)
│
├── app/
│   └── streamlit_app.py        ← Demo UI
│
├── notebooks/
│   └── exploration.ipynb       ← EDA and visualisation
│
└── tests/                      ← Unit tests for each module
    ├── test_preprocessing.py
    ├── test_neural.py
    ├── test_grounding.py
    └── test_symbolic.py
```

---

## 🏃 Running the Project

### Full Pipeline (end-to-end)
```bash
python src/pipeline.py
```

### Streamlit Demo App
```bash
streamlit run app/streamlit_app.py
```

### Run Tests
```bash
pytest tests/ -v --cov=src
```

---

## 📊 Key Features & Novel Contributions

1. **Three-Tier Confidence Grounding** — Hard / Soft / Normal tiers prevent low-confidence neural outputs from corrupting symbolic reasoning (novel contribution)
2. **Temporal Escalation Rules** — Multi-year Prolog predicates detect worsening fraud patterns across consecutive fiscal years (novel contribution)
3. **Faithfulness Benchmarking** — Feature occlusion test comparing symbolic traces vs SHAP vs LIME
4. **Stability Benchmarking** — ±5% input perturbation test measuring explanation consistency

---

## 📚 Dataset Sources

| Dataset | Description | Link |
|---------|-------------|------|
| JarFraud AAER | Primary — 28 raw items + 14 ratios + fraud labels | [GitHub](https://github.com/JarFraud/FraudDetection) |
| SEC EDGAR | Raw 10-K filings API | [EDGAR](https://www.sec.gov/cgi-bin/browse-edgar) |
| Indian Companies | Generalizability testing | [GitHub](https://github.com/AdroMine/Predicting-Fraud-in-Financial-Statements) |

---

## 🧑‍💻 Tech Stack

| Category | Tool |
|----------|------|
| Language | Python 3.10+ |
| Deep Learning | PyTorch 2.x |
| ML Baseline | XGBoost |
| Symbolic Engine | SWI-Prolog + PySwip |
| Knowledge Base | RDFLib |
| Explainability | SHAP, LIME |
| Demo UI | Streamlit |

---

## 📖 References

- Beneish, M.D. (1999). The detection of earnings manipulation. *Financial Analysts Journal*.
- Dechow, P. et al. (2011). Predicting material accounting misstatements. *Contemporary Accounting Research*.
- EU AI Act (2024) — Transparency requirements for automated financial decisions.
