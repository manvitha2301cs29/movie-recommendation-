"""
graph.py — Knowledge Graph for movie recommendations (Improvement #7)
Uses NetworkX to build a heterogeneous graph connecting:
  Movie ──── Genre
  Movie ──── Director
  Movie ──── Actor
  Movie ──── Year Decade

Capabilities:
  1. Graph-based similarity scoring (Personalized PageRank)
  2. Re-ranking: boost ALS scores using graph proximity
  3. Explanation generation: "Because you liked X (same director, genre)"
  4. Diversity boost: surface items from underrepresented graph neighbourhoods
"""

import numpy as np
import pandas as pd
import networkx as nx
import pickle
import os
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


# ─────────────────────────────────────────────
#  Node type prefixes
# ─────────────────────────────────────────────
MOVIE_PFX    = "movie:"
GENRE_PFX    = "genre:"
DIRECTOR_PFX = "director:"
ACTOR_PFX    = "actor:"
DECADE_PFX   = "decade:"

def movie_node(movie_id):    return f"{MOVIE_PFX}{movie_id}"
def genre_node(genre):       return f"{GENRE_PFX}{genre}"
def director_node(d):        return f"{DIRECTOR_PFX}{d}"
def actor_node(a):           return f"{ACTOR_PFX}{a}"
def decade_node(year):       return f"{DECADE_PFX}{(year//10)*10}s"


# ─────────────────────────────────────────────
#  Graph Builder
# ─────────────────────────────────────────────

class MovieKnowledgeGraph:
    """
    Heterogeneous knowledge graph over the movie catalog.
    Node types  : movie, genre, director, actor, decade
    Edge weights: tunable per relationship type
    """

    WEIGHTS = {
        "genre":    1.0,
        "director": 1.8,   # stronger signal
        "actor":    0.9,
        "decade":   0.5,
    }

    def __init__(self):
        self.G          = nx.Graph()
        self.movies_df  = None
        self.is_built   = False
        self._ppr_cache = {}

    def build(self, movies_df: pd.DataFrame) -> "MovieKnowledgeGraph":
        self.movies_df = movies_df.copy()
        self.G = nx.Graph()

        print("Building knowledge graph...")

        for _, row in movies_df.iterrows():
            m_node = movie_node(row["movie_id"])
            self.G.add_node(m_node,
                node_type="movie",
                movie_id=int(row["movie_id"]),
                title=row["title"],
                year=int(row["year"]),
                avg_rating=float(row["avg_rating"]))

            for genre in str(row["genres"]).split("|"):
                g = genre.strip()
                gn = genre_node(g)
                self.G.add_node(gn, node_type="genre", name=g)
                self.G.add_edge(m_node, gn, edge_type="has_genre",
                                weight=self.WEIGHTS["genre"])

            director = str(row["director"]).strip()
            dn = director_node(director)
            self.G.add_node(dn, node_type="director", name=director)
            self.G.add_edge(m_node, dn, edge_type="directed_by",
                            weight=self.WEIGHTS["director"])

            for actor in str(row["cast"]).split("|"):
                actor = actor.strip()
                if actor:
                    an = actor_node(actor)
                    self.G.add_node(an, node_type="actor", name=actor)
                    self.G.add_edge(m_node, an, edge_type="has_actor",
                                    weight=self.WEIGHTS["actor"])

            dec = decade_node(int(row["year"]))
            self.G.add_node(dec, node_type="decade")
            self.G.add_edge(m_node, dec, edge_type="from_decade",
                            weight=self.WEIGHTS["decade"])

        self.is_built = True
        type_counts = defaultdict(int)
        for _, d in self.G.nodes(data=True):
            type_counts[d.get("node_type","?")] += 1
        print(f"Graph: {self.G.number_of_nodes()} nodes, "
              f"{self.G.number_of_edges()} edges")
        for nt, cnt in sorted(type_counts.items()):
            print(f"  {nt:<12}: {cnt}")
        return self

    # ── Personalized PageRank ─────────────────

    def personalized_pagerank(self, seed_movie_ids: List[int],
                               alpha: float = 0.85) -> Dict[int, float]:
        """PPR from seed movies → scores for all other movie nodes."""
        personalisation = {}
        for mid in seed_movie_ids:
            node = movie_node(mid)
            if node in self.G:
                personalisation[node] = 1.0

        if not personalisation:
            return {}

        total = sum(personalisation.values())
        for k in personalisation:
            personalisation[k] /= total

        cache_key = tuple(sorted(seed_movie_ids))
        if cache_key in self._ppr_cache:
            return self._ppr_cache[cache_key]

        ppr = nx.pagerank(self.G, alpha=alpha,
                          personalization=personalisation,
                          weight="weight", max_iter=100, tol=1e-4)

        seed_nodes = set(personalisation.keys())
        result = {}
        for node, score in ppr.items():
            if node.startswith(MOVIE_PFX) and node not in seed_nodes:
                mid = int(node.split(":")[1])
                result[mid] = score

        self._ppr_cache[cache_key] = result
        return result

    # ── Graph Similarity ──────────────────────

    def graph_similarity(self, mid_a: int, mid_b: int) -> float:
        """Jaccard similarity over 1-hop neighbours."""
        na, nb = movie_node(mid_a), movie_node(mid_b)
        if na not in self.G or nb not in self.G:
            return 0.0
        nbrs_a = set(self.G.neighbors(na))
        nbrs_b = set(self.G.neighbors(nb))
        if not nbrs_a or not nbrs_b:
            return 0.0
        return len(nbrs_a & nbrs_b) / len(nbrs_a | nbrs_b)

    def shared_attributes(self, mid_a: int, mid_b: int) -> Dict[str, List[str]]:
        """What do two movies share? Returns {node_type: [names]}."""
        na, nb = movie_node(mid_a), movie_node(mid_b)
        if na not in self.G or nb not in self.G:
            return {}
        shared = set(self.G.neighbors(na)) & set(self.G.neighbors(nb))
        result = defaultdict(list)
        for node in shared:
            nd = self.G.nodes[node]
            result[nd.get("node_type","")].append(
                nd.get("name", node.split(":",1)[-1]))
        return dict(result)

    # ── Re-ranking ────────────────────────────

    def rerank(self, als_scores: List[Tuple[int, float]],
               user_history_ids: List[int],
               alpha_graph: float = 0.35,
               top_n: int = 10) -> List[Tuple[int, float, str]]:
        """
        Combine ALS + PPR scores.
        final = (1-alpha_graph)*als_norm + alpha_graph*ppr_norm
        Returns [(movie_id, combined_score, explanation), ...]
        """
        if not als_scores:
            return []

        ppr_scores = (self.personalized_pagerank(user_history_ids)
                      if user_history_ids else {})

        candidate_ids = [mid for mid, _ in als_scores]
        als_vals = np.array([s for _, s in als_scores], dtype=float)
        ppr_vals = np.array([ppr_scores.get(mid, 0.0)
                             for mid in candidate_ids], dtype=float)

        def norm(v):
            lo, hi = v.min(), v.max()
            return (v - lo) / (hi - lo + 1e-9)

        combined = (1 - alpha_graph) * norm(als_vals) + alpha_graph * norm(ppr_vals)
        order    = np.argsort(combined)[::-1]

        result = []
        for idx in order[:top_n]:
            mid  = candidate_ids[idx]
            exp  = self._explain(mid, user_history_ids, ppr_scores)
            result.append((mid, float(combined[idx]), exp))
        return result

    # ── Explanation Generator ─────────────────

    def _explain(self, movie_id: int, history_ids: List[int],
                 ppr_scores: Dict[int, float]) -> str:
        if not history_ids:
            return "Popular in our catalog"

        best_id, best_sim = None, 0.0
        for hid in history_ids[:15]:
            sim = self.graph_similarity(hid, movie_id)
            if sim > best_sim:
                best_sim, best_id = sim, hid

        if best_id is None or best_sim < 0.05:
            return "Matches your taste profile"

        node = movie_node(best_id)
        hist_title = (self.G.nodes[node].get("title", f"Movie {best_id}")
                      if node in self.G else f"Movie {best_id}")

        shared = self.shared_attributes(best_id, movie_id)
        parts  = []
        if "director" in shared:
            parts.append(f"directed by {shared['director'][0]}")
        if "genre" in shared:
            parts.append(f"{' & '.join(shared['genre'][:2])} genre")
        if "actor" in shared:
            parts.append(f"starring {shared['actor'][0]}")
        if "decade" in shared:
            parts.append(f"from the {shared['decade'][0]}")

        if parts:
            return f"Because you liked '{hist_title}' — {', '.join(parts[:2])}"
        return f"Similar to '{hist_title}' you enjoyed"

    # ── Stats & Inspection ────────────────────

    def get_stats(self) -> Dict:
        type_counts = defaultdict(int)
        for _, d in self.G.nodes(data=True):
            type_counts[d.get("node_type","?")] += 1
        edge_counts = defaultdict(int)
        for _, _, d in self.G.edges(data=True):
            edge_counts[d.get("edge_type","?")] += 1
        return {
            "total_nodes": self.G.number_of_nodes(),
            "total_edges": self.G.number_of_edges(),
            "node_types":  dict(type_counts),
            "edge_types":  dict(edge_counts),
            "avg_degree":  float(np.mean([d for _, d in self.G.degree()])),
        }

    def get_movie_neighbours(self, movie_id: int) -> Dict[str, List[str]]:
        node = movie_node(movie_id)
        if node not in self.G:
            return {}
        result = defaultdict(list)
        for nbr in self.G.neighbors(node):
            nd = self.G.nodes[nbr]
            result[nd.get("node_type","?")].append(
                nd.get("name", nbr.split(":",1)[-1]))
        return dict(result)

    def save(self, path: str):
        self._ppr_cache = {}
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"Knowledge graph saved to {path}")

    @staticmethod
    def load(path: str) -> "MovieKnowledgeGraph":
        with open(path, "rb") as f:
            return pickle.load(f)


# ─────────────────────────────────────────────
#  Graph-Enhanced Recommendation Service
# ─────────────────────────────────────────────

class GraphEnhancedService:
    """
    Wraps the base RecommendationService and adds graph re-ranking.
    Used for A/B Group B.
    """

    def __init__(self, base_service, graph: MovieKnowledgeGraph,
                 alpha_graph: float = 0.35):
        self.base  = base_service
        self.graph = graph
        self.alpha = alpha_graph

    def recommend_for_user(self, user_id: int, n: int = 10,
                            ab_group: str = "B") -> List[dict]:
        # 2x candidates from ALS
        candidates = self.base.recommend_for_user(user_id, n=n * 2, ab_group="A")
        if not candidates:
            return []

        als_scores   = [(r["movie_id"], r["score"]) for r in candidates]
        history      = self.base.get_user_history(user_id, n=20)
        history_ids  = [h["movie_id"] for h in history]
        reranked     = self.graph.rerank(als_scores, history_ids,
                                         alpha_graph=self.alpha, top_n=n)

        id_to_cand = {r["movie_id"]: r for r in candidates}
        results    = []
        for movie_id, score, explanation in reranked:
            if movie_id not in id_to_cand:
                continue
            rec = dict(id_to_cand[movie_id])
            rec["score"]       = score
            rec["match_pct"]   = min(99, max(50, int(50 + score * 49)))
            rec["explanation"] = explanation
            rec["source"]      = "graph"
            results.append(rec)
        return results
