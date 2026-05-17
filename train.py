"""
train.py — Train the ALS model and evaluate it.
Run this once before launching the app.

Usage:
    cd movie-recommender
    python train.py
"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import pickle
import time
from scipy.sparse import csr_matrix

from recommender.core import (
    load_data, ALSRecommender, ContentBasedRecommender,
    RecommendationService
)
from recommender.graph import MovieKnowledgeGraph
from evaluation.metrics import (
    train_test_split, evaluate_model, print_metrics
)

DATA_DIR  = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODEL_DIR, exist_ok=True)


def build_sparse_matrix(ratings_df, user_index, movie_index):
    rows = ratings_df["user_id"].map(user_index)
    cols = ratings_df["movie_id"].map(movie_index)
    mask = rows.notna() & cols.notna()
    rows = rows[mask].astype(int).values
    cols = cols[mask].astype(int).values
    data = ratings_df["rating"][mask].values.astype(np.float32)
    return csr_matrix(
        (data, (rows, cols)),
        shape=(len(user_index), len(movie_index)),
        dtype=np.float32
    )


def main():
    print("=" * 50)
    print("  Movie Recommender — Training Pipeline")
    print("=" * 50)

    # ── 1. Load data ──────────────────────────────
    print("\n[1/4] Loading data...")
    data = load_data(DATA_DIR)

    # ── 2. Train / test split ─────────────────────
    print("\n[2/4] Splitting data...")
    train_df, test_df = train_test_split(data.ratings_df, test_ratio=0.2)

    # Build sparse matrix from train only
    train_matrix = build_sparse_matrix(train_df, data.user_index, data.movie_index)

    # ── 3. Train ALS ──────────────────────────────
    print("\n[3/4] Training ALS model...")
    t0  = time.time()
    als = ALSRecommender(n_factors=40, n_epochs=15, regularization=0.1, alpha=40.0)
    als.fit(train_matrix, verbose=True)
    print(f"Training done in {time.time()-t0:.1f}s")

    # ── 4. Train Content-Based ────────────────────
    print("\nTraining Content-Based model...")
    cb = ContentBasedRecommender()
    cb.fit(data.movies_df)
    print("Content-Based model ready.")

    # ── 5. Evaluate ───────────────────────────────
    print("\n[4/4] Evaluating...")

    def als_rec_fn(user_id, n):
        if user_id not in data.user_index:
            return []
        user_idx   = data.user_index[user_id]
        seen       = set(
            data.movie_index[m]
            for m in train_df[train_df["user_id"] == user_id]["movie_id"].values
            if m in data.movie_index
        )
        raw = als.recommend(user_idx, n=n, seen_items=seen)
        return [data.index_to_movie[idx] for idx, _ in raw]

    results = evaluate_model(
        recommender_fn=als_rec_fn,
        test_df=test_df,
        train_df=train_df,
        total_items=len(data.movie_index),
        k=10,
        sample_users=150
    )
    print_metrics(results, model_name="ALS (40 factors)", k=10)

    # ── 5b. Build Knowledge Graph ─────────────────
    print("\nBuilding Knowledge Graph (Improvement #7)...")
    kg = MovieKnowledgeGraph()
    kg.build(data.movies_df)
    stats = kg.get_stats()
    print(f"Graph stats: {stats}")

    # ── 6. Save models ────────────────────────────
    print("Saving models...")
    als.save(os.path.join(MODEL_DIR, "als_model.pkl"))
    with open(os.path.join(MODEL_DIR, "cb_model.pkl"), "wb") as f:
        pickle.dump(cb, f)
    with open(os.path.join(MODEL_DIR, "data.pkl"), "wb") as f:
        pickle.dump(data, f)
    kg.save(os.path.join(MODEL_DIR, "knowledge_graph.pkl"))

    # Save evaluation results for the dashboard
    import json
    results["model"] = "ALS"
    results["k"]     = 10
    with open(os.path.join(MODEL_DIR, "eval_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\n✓ All models saved to /models/")
    print("  → als_model.pkl")
    print("  → cb_model.pkl")
    print("  → data.pkl")
    print("  → eval_results.json")
    print("\nNext step: run  python -m app.streamlit_app")


if __name__ == "__main__":
    main()
