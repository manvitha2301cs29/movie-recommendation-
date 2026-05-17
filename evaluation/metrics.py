"""
metrics.py — Evaluation metrics for the recommendation engine.
Mirrors Microsoft Recommenders' evaluation suite:
  - Precision@k, Recall@k, F1@k
  - nDCG@k (normalized discounted cumulative gain)
  - RMSE, MAE (rating prediction quality)
  - Coverage (catalog coverage)
  - Train/test split utility
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from collections import defaultdict


# ─────────────────────────────────────────────
#  Train / Test Split
# ─────────────────────────────────────────────

def train_test_split(ratings_df: pd.DataFrame,
                     test_ratio: float = 0.2,
                     min_ratings: int = 5,
                     random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Leave-last-N-out split: for each user, hold out their most recent ratings.
    Users with fewer than min_ratings are kept entirely in train.
    """
    rng = np.random.default_rng(random_state)
    train_rows, test_rows = [], []

    for user_id, group in ratings_df.groupby("user_id"):
        group_sorted = group.sort_values("timestamp")
        if len(group_sorted) < min_ratings:
            train_rows.append(group_sorted)
            continue
        n_test = max(1, int(len(group_sorted) * test_ratio))
        train_rows.append(group_sorted.iloc[:-n_test])
        test_rows.append(group_sorted.iloc[-n_test:])

    train_df = pd.concat(train_rows).reset_index(drop=True)
    test_df  = pd.concat(test_rows).reset_index(drop=True)

    print(f"Train: {len(train_df)} ratings | Test: {len(test_df)} ratings")
    print(f"Test users: {test_df['user_id'].nunique()}")
    return train_df, test_df


# ─────────────────────────────────────────────
#  Ranking Metrics
# ─────────────────────────────────────────────

def precision_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    """Fraction of top-k recommendations that are relevant."""
    if not recommended or not relevant:
        return 0.0
    top_k = recommended[:k]
    hits  = len(set(top_k) & set(relevant))
    return hits / k


def recall_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    """Fraction of relevant items that appear in top-k recommendations."""
    if not recommended or not relevant:
        return 0.0
    top_k = recommended[:k]
    hits  = len(set(top_k) & set(relevant))
    return hits / len(relevant)


def f1_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    p = precision_at_k(recommended, relevant, k)
    r = recall_at_k(recommended, relevant, k)
    if p + r == 0:
        return 0.0
    return 2 * p * r / (p + r)


def ndcg_at_k(recommended: List[int], relevant: List[int], k: int) -> float:
    """
    Normalized Discounted Cumulative Gain @ k.
    Rewards placing relevant items higher in the list.
    """
    if not recommended or not relevant:
        return 0.0
    relevant_set = set(relevant)
    top_k = recommended[:k]

    dcg  = sum(1.0 / np.log2(i + 2) for i, item in enumerate(top_k) if item in relevant_set)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant_set), k)))

    return dcg / idcg if idcg > 0 else 0.0


def average_precision(recommended: List[int], relevant: List[int], k: int) -> float:
    """Average Precision @ k (area under precision-recall curve)."""
    if not recommended or not relevant:
        return 0.0
    relevant_set = set(relevant)
    hits, score  = 0, 0.0
    for i, item in enumerate(recommended[:k]):
        if item in relevant_set:
            hits  += 1
            score += hits / (i + 1)
    return score / min(len(relevant_set), k)


# ─────────────────────────────────────────────
#  Rating Prediction Metrics
# ─────────────────────────────────────────────

def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))


# ─────────────────────────────────────────────
#  Catalog Coverage
# ─────────────────────────────────────────────

def catalog_coverage(all_recommendations: List[List[int]],
                     total_items: int) -> float:
    """
    Fraction of the total catalog that appears in at least one recommendation list.
    Low coverage = the model only recommends popular items (popularity bias).
    """
    recommended_items = set(item for recs in all_recommendations for item in recs)
    return len(recommended_items) / total_items


# ─────────────────────────────────────────────
#  Full Evaluation Runner
# ─────────────────────────────────────────────

def evaluate_model(recommender_fn,
                   test_df: pd.DataFrame,
                   train_df: pd.DataFrame,
                   total_items: int,
                   k: int = 10,
                   rating_threshold: float = 3.5,
                   sample_users: int = 200) -> Dict[str, float]:
    """
    Run full evaluation of a recommendation function over test users.

    Args:
        recommender_fn: callable(user_id, n) -> List[int] (movie_ids)
        test_df:        held-out ratings
        train_df:       training ratings (to exclude seen items)
        total_items:    total number of movies in catalog
        k:              cutoff for ranking metrics
        rating_threshold: min rating to count as 'relevant'
        sample_users:   evaluate on this many users for speed

    Returns:
        dict of metric_name -> float
    """
    test_users = test_df["user_id"].unique()
    if len(test_users) > sample_users:
        test_users = np.random.choice(test_users, size=sample_users, replace=False)

    metrics_accum = defaultdict(list)
    all_recs      = []

    for user_id in test_users:
        # Ground truth: items the user rated >= threshold in test set
        relevant = (
            test_df[
                (test_df["user_id"] == user_id) &
                (test_df["rating"] >= rating_threshold)
            ]["movie_id"].tolist()
        )
        if not relevant:
            continue

        # Get recommendations
        try:
            recs = recommender_fn(user_id, k)
        except Exception:
            continue

        all_recs.append(recs)

        metrics_accum["precision@k"].append(precision_at_k(recs, relevant, k))
        metrics_accum["recall@k"].append(recall_at_k(recs, relevant, k))
        metrics_accum["f1@k"].append(f1_at_k(recs, relevant, k))
        metrics_accum["ndcg@k"].append(ndcg_at_k(recs, relevant, k))
        metrics_accum["map@k"].append(average_precision(recs, relevant, k))

    coverage = catalog_coverage(all_recs, total_items) if all_recs else 0.0

    results = {metric: float(np.mean(vals))
               for metric, vals in metrics_accum.items()}
    results["coverage"]    = coverage
    results["n_users_eval"] = len(metrics_accum["precision@k"])

    return results


def print_metrics(results: Dict[str, float], model_name: str = "Model",
                  k: int = 10):
    print(f"\n{'─'*45}")
    print(f"  {model_name} — Evaluation @ k={k}")
    print(f"{'─'*45}")
    order = ["precision@k", "recall@k", "f1@k", "ndcg@k", "map@k", "coverage", "n_users_eval"]
    for key in order:
        if key in results:
            val = results[key]
            if key == "n_users_eval":
                print(f"  {key:<20} {int(val)}")
            else:
                print(f"  {key:<20} {val:.4f}")
    print(f"{'─'*45}\n")
