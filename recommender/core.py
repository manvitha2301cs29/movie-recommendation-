"""
core.py — Collaborative Filtering engine using ALS (Alternating Least Squares)
Built from scratch with scipy + numpy, mirroring Microsoft Recommenders' approach.
"""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from dataclasses import dataclass
from typing import List, Tuple, Optional
import pickle
import os


# ─────────────────────────────────────────────
#  Data container
# ─────────────────────────────────────────────

@dataclass
class MovieData:
    ratings_df: pd.DataFrame       # user_id, movie_id, rating, timestamp
    movies_df: pd.DataFrame        # movie_id, title, year, genres, director, cast
    user_item_matrix: csr_matrix   # rows=users, cols=movies
    user_index: dict               # user_id -> row index
    movie_index: dict              # movie_id -> col index
    index_to_user: dict
    index_to_movie: dict


# ─────────────────────────────────────────────
#  Data loader
# ─────────────────────────────────────────────

def load_data(data_dir: str = "data") -> MovieData:
    """Load ratings and movies CSVs, build sparse user-item matrix."""
    ratings_df = pd.read_csv(os.path.join(data_dir, "ratings.csv"))
    movies_df  = pd.read_csv(os.path.join(data_dir, "movies.csv"))

    # Build index mappings
    users  = sorted(ratings_df["user_id"].unique())
    movies = sorted(ratings_df["movie_id"].unique())

    user_index     = {u: i for i, u in enumerate(users)}
    movie_index    = {m: i for i, m in enumerate(movies)}
    index_to_user  = {i: u for u, i in user_index.items()}
    index_to_movie = {i: m for m, i in movie_index.items()}

    # Build sparse matrix
    rows = ratings_df["user_id"].map(user_index).values
    cols = ratings_df["movie_id"].map(movie_index).values
    data = ratings_df["rating"].values.astype(np.float32)

    user_item_matrix = csr_matrix(
        (data, (rows, cols)),
        shape=(len(users), len(movies)),
        dtype=np.float32
    )

    print(f"Loaded {len(users)} users, {len(movies)} movies, {len(ratings_df)} ratings")
    print(f"Matrix density: {ratings_df.shape[0] / (len(users)*len(movies)):.2%}")

    return MovieData(
        ratings_df=ratings_df,
        movies_df=movies_df,
        user_item_matrix=user_item_matrix,
        user_index=user_index,
        movie_index=movie_index,
        index_to_user=index_to_user,
        index_to_movie=index_to_movie,
    )


# ─────────────────────────────────────────────
#  ALS Model
# ─────────────────────────────────────────────

class ALSRecommender:
    """
    Alternating Least Squares matrix factorization.
    Decomposes the user-item matrix into User (U) and Item (V) latent factor matrices.
    Same approach used in Microsoft Recommenders' cornac/ALS implementation.
    """

    def __init__(self, n_factors: int = 50, n_epochs: int = 20,
                 regularization: float = 0.1, alpha: float = 40.0):
        self.n_factors     = n_factors
        self.n_epochs      = n_epochs
        self.regularization = regularization
        self.alpha         = alpha  # confidence scaling for implicit feedback
        self.user_factors  = None   # shape: (n_users, n_factors)
        self.item_factors  = None   # shape: (n_items, n_factors)
        self.is_trained    = False

    def _confidence_matrix(self, R: csr_matrix) -> csr_matrix:
        """Convert ratings to implicit confidence: C_ui = 1 + alpha * r_ui"""
        C = R.copy()
        C.data = 1.0 + self.alpha * C.data
        return C

    def fit(self, user_item_matrix: csr_matrix, verbose: bool = True) -> "ALSRecommender":
        """Train ALS on the user-item matrix."""
        n_users, n_items = user_item_matrix.shape
        C = self._confidence_matrix(user_item_matrix)  # confidence matrix
        C_T = C.T.tocsr()                              # item-user (transposed)

        rng = np.random.default_rng(42)
        self.user_factors = rng.standard_normal((n_users, self.n_factors)).astype(np.float32) * 0.01
        self.item_factors = rng.standard_normal((n_items, self.n_factors)).astype(np.float32) * 0.01

        I = np.eye(self.n_factors, dtype=np.float32) * self.regularization

        for epoch in range(self.n_epochs):
            # ── Fix item factors, solve for user factors ──
            VtV = self.item_factors.T @ self.item_factors  # (F x F)
            for u in range(n_users):
                items_u = C[u].indices
                if len(items_u) == 0:
                    continue
                c_u = C[u, items_u].toarray().flatten()   # confidence values
                V_u = self.item_factors[items_u]          # (k x F)
                A   = VtV + V_u.T @ (np.diag(c_u - 1) @ V_u) + I
                b   = V_u.T @ (c_u * user_item_matrix[u, items_u].toarray().flatten())
                self.user_factors[u] = np.linalg.solve(A, b)

            # ── Fix user factors, solve for item factors ──
            UtU = self.user_factors.T @ self.user_factors  # (F x F)
            for i in range(n_items):
                users_i = C_T[i].indices
                if len(users_i) == 0:
                    continue
                c_i = C_T[i, users_i].toarray().flatten()
                U_i = self.user_factors[users_i]
                A   = UtU + U_i.T @ (np.diag(c_i - 1) @ U_i) + I
                b   = U_i.T @ (c_i * user_item_matrix[users_i, i].toarray().flatten())
                self.item_factors[i] = np.linalg.solve(A, b)

            if verbose and (epoch + 1) % 5 == 0:
                loss = self._compute_loss(user_item_matrix, C)
                print(f"  Epoch {epoch+1:>2}/{self.n_epochs} — loss: {loss:.4f}")

        self.is_trained = True
        return self

    def _compute_loss(self, R: csr_matrix, C: csr_matrix) -> float:
        """Weighted squared error loss (sampled for speed)."""
        sample_users = np.random.choice(R.shape[0], size=min(100, R.shape[0]), replace=False)
        loss = 0.0
        for u in sample_users:
            pred  = self.user_factors[u] @ self.item_factors.T
            r_u   = R[u].toarray().flatten()
            c_u   = C[u].toarray().flatten()
            loss += np.sum(c_u * (r_u - pred) ** 2)
        return loss / len(sample_users)

    def recommend(self, user_idx: int, n: int = 10,
                  seen_items: Optional[set] = None) -> List[Tuple[int, float]]:
        """
        Return top-N (item_idx, score) pairs for a user.
        Filters out already-seen items.
        """
        assert self.is_trained, "Model not trained yet. Call .fit() first."
        scores = self.user_factors[user_idx] @ self.item_factors.T
        if seen_items:
            scores[list(seen_items)] = -np.inf
        top_indices = np.argsort(scores)[::-1][:n]
        return [(int(idx), float(scores[idx])) for idx in top_indices]

    def similar_items(self, item_idx: int, n: int = 10) -> List[Tuple[int, float]]:
        """Return top-N similar items using cosine similarity on latent factors."""
        item_vec = self.item_factors[item_idx]
        norms    = np.linalg.norm(self.item_factors, axis=1) + 1e-9
        cosines  = (self.item_factors @ item_vec) / (norms * (np.linalg.norm(item_vec) + 1e-9))
        cosines[item_idx] = -np.inf  # exclude self
        top = np.argsort(cosines)[::-1][:n]
        return [(int(i), float(cosines[i])) for i in top]

    def save(self, path: str):
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Model saved to {path}")

    @staticmethod
    def load(path: str) -> "ALSRecommender":
        with open(path, "rb") as f:
            return pickle.load(f)


# ─────────────────────────────────────────────
#  Content-based filtering (backup / cold start)
# ─────────────────────────────────────────────

class ContentBasedRecommender:
    """
    Recommends movies based on genre/director/cast similarity.
    Useful for cold-start users who have few ratings.
    Uses TF-IDF-style weighted Jaccard similarity.
    """

    def __init__(self):
        self.movies_df    = None
        self.feature_matrix = None  # binary genre/director matrix
        self.is_trained   = False

    def fit(self, movies_df: pd.DataFrame) -> "ContentBasedRecommender":
        self.movies_df = movies_df.copy()

        # Build feature set: genres + director
        all_genres    = set()
        all_directors = set()
        for _, row in movies_df.iterrows():
            all_genres.update(row["genres"].split("|"))
            all_directors.add(row["director"])

        features = sorted(all_genres) + sorted(all_directors)
        feat_idx = {f: i for i, f in enumerate(features)}
        n_movies = len(movies_df)
        n_feats  = len(features)

        matrix = np.zeros((n_movies, n_feats), dtype=np.float32)
        for row_i, (_, row) in enumerate(movies_df.iterrows()):
            for g in row["genres"].split("|"):
                matrix[row_i, feat_idx[g]] = 1.5   # genres weighted higher
            matrix[row_i, feat_idx[row["director"]]] = 1.0

        self.feature_matrix = matrix
        self.is_trained = True
        return self

    def recommend_by_movie(self, movie_id: int, n: int = 10) -> List[Tuple[int, float]]:
        """Find movies similar to a given movie_id."""
        movie_rows = self.movies_df[self.movies_df["movie_id"] == movie_id]
        if movie_rows.empty:
            return []
        row_idx = movie_rows.index[0] - self.movies_df.index[0]
        vec     = self.feature_matrix[row_idx]

        # Cosine similarity
        norms   = np.linalg.norm(self.feature_matrix, axis=1) + 1e-9
        sims    = (self.feature_matrix @ vec) / (norms * (np.linalg.norm(vec) + 1e-9))
        sims[row_idx] = -1.0
        top     = np.argsort(sims)[::-1][:n]
        return [(int(self.movies_df.iloc[i]["movie_id"]), float(sims[i])) for i in top]

    def recommend_by_preferences(self, liked_genres: List[str],
                                  liked_directors: List[str],
                                  n: int = 10) -> List[Tuple[int, float]]:
        """Recommend for a cold-start user given explicit preferences."""
        query = np.zeros(self.feature_matrix.shape[1], dtype=np.float32)
        for g in liked_genres:
            for i, row in self.movies_df.iterrows():
                idx = i - self.movies_df.index[0]
                if g in row["genres"].split("|"):
                    query += self.feature_matrix[idx] * 1.5
        norms = np.linalg.norm(self.feature_matrix, axis=1) + 1e-9
        sims  = (self.feature_matrix @ query) / (norms * (np.linalg.norm(query) + 1e-9))
        top   = np.argsort(sims)[::-1][:n]
        return [(int(self.movies_df.iloc[i]["movie_id"]), float(sims[i])) for i in top]


# ─────────────────────────────────────────────
#  High-level Recommendation Service
# ─────────────────────────────────────────────

class RecommendationService:
    """
    Unified entry point that combines ALS + content-based.
    Falls back to content-based for new users (cold start).
    """

    def __init__(self, data: MovieData, als_model: ALSRecommender,
                 cb_model: ContentBasedRecommender):
        self.data      = data
        self.als       = als_model
        self.cb        = cb_model

    def recommend_for_user(self, user_id: int, n: int = 10,
                           ab_group: str = "A") -> List[dict]:
        """
        Get top-N recommendations for a user.
        Returns list of dicts with movie info + match score.
        ab_group: 'A' = pure ALS, 'B' = ALS + graph boosting (Phase 3)
        """
        if user_id not in self.data.user_index:
            return self._cold_start_recommendations(n)

        user_idx   = self.data.user_index[user_id]
        seen_items = set(
            self.data.movie_index[m]
            for m in self.data.ratings_df[
                self.data.ratings_df["user_id"] == user_id
            ]["movie_id"].values
            if m in self.data.movie_index
        )

        raw = self.als.recommend(user_idx, n=n * 2, seen_items=seen_items)
        results = []
        for item_idx, score in raw[:n]:
            movie_id = self.data.index_to_movie[item_idx]
            movie    = self.data.movies_df[
                self.data.movies_df["movie_id"] == movie_id
            ].iloc[0]
            results.append(self._build_result(movie, score, "als"))

        return results

    def _cold_start_recommendations(self, n: int) -> List[dict]:
        """For users not in the training set, return top-rated movies."""
        top = (
            self.data.movies_df
            .sort_values("avg_rating", ascending=False)
            .head(n)
        )
        return [
            self._build_result(row, row["avg_rating"] / 5.0, "popularity")
            for _, row in top.iterrows()
        ]

    def _build_result(self, movie_row, score: float, source: str) -> dict:
        """Build a standardised recommendation dict."""
        raw_score   = float(score)
        # Normalise score to 0-100 match percentage for display
        match_pct   = min(99, max(50, int(50 + raw_score * 25)))
        return {
            "movie_id":   int(movie_row["movie_id"]),
            "title":      movie_row["title"],
            "year":       int(movie_row["year"]),
            "genres":     movie_row["genres"].split("|"),
            "director":   movie_row["director"],
            "cast":       movie_row["cast"].split("|"),
            "avg_rating": float(movie_row["avg_rating"]),
            "score":      raw_score,
            "match_pct":  match_pct,
            "source":     source,       # 'als', 'content', 'graph', 'popularity'
            "explanation": f"Recommended via {source.upper()}",
        }

    def get_movie_details(self, movie_id: int) -> Optional[dict]:
        rows = self.data.movies_df[self.data.movies_df["movie_id"] == movie_id]
        if rows.empty:
            return None
        return rows.iloc[0].to_dict()

    def get_user_history(self, user_id: int, n: int = 10) -> List[dict]:
        """Return user's highest-rated movies."""
        user_ratings = (
            self.data.ratings_df[self.data.ratings_df["user_id"] == user_id]
            .sort_values("rating", ascending=False)
            .head(n)
        )
        results = []
        for _, r in user_ratings.iterrows():
            rows = self.data.movies_df[self.data.movies_df["movie_id"] == r["movie_id"]]
            if not rows.empty:
                m = rows.iloc[0]
                results.append({
                    "movie_id": int(m["movie_id"]),
                    "title":    m["title"],
                    "genres":   m["genres"].split("|"),
                    "rating":   float(r["rating"]),
                })
        return results
