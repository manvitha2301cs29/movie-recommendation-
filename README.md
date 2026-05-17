# Movie Recommendation Agent

Rebuilt from scratch with 3 improvements on Microsoft Recommenders.

## Structure
```
movie-recommender/
├── data/               ← Dataset + SQLite event log
├── recommender/
│   ├── core.py         ← ALS + Content-Based engine
│   ├── graph.py        ← Knowledge Graph (Improvement #7)
│   └── ab_testing.py   ← A/B Testing (Improvement #6)
├── evaluation/
│   └── metrics.py      ← Precision@k, Recall@k, nDCG, MAP
├── app/
│   └── streamlit_app.py ← Interactive UI (Improvement #5)
├── train.py            ← One-command training pipeline
└── requirements.txt
```

## Quick Start
```bash
pip install -r requirements.txt
python train.py
streamlit run app/streamlit_app.py
```
