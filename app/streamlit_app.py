"""
streamlit_app.py — Interactive UI for the Movie Recommendation Agent
Run: streamlit run app/streamlit_app.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pickle
import streamlit as st
import pandas as pd

from recommender.core import ALSRecommender, ContentBasedRecommender, RecommendationService
from recommender.graph import MovieKnowledgeGraph, GraphEnhancedService
from recommender.ab_testing import (
    EventStore, assign_group, simulate_events, get_dashboard_summary, z_test_ctr
)

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# ── Load models (cached) ──────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    als = ALSRecommender.load(os.path.join(MODEL_DIR, "als_model.pkl"))
    with open(os.path.join(MODEL_DIR, "data.pkl"),    "rb") as f: data = pickle.load(f)
    with open(os.path.join(MODEL_DIR, "cb_model.pkl"),"rb") as f: cb   = pickle.load(f)
    kg   = MovieKnowledgeGraph.load(os.path.join(MODEL_DIR, "knowledge_graph.pkl"))
    base = RecommendationService(data, als, cb)
    graph_svc = GraphEnhancedService(base, kg, alpha_graph=0.35)
    store = EventStore()
    if store.total_events() < 100:
        simulate_events(store, n_users=120, sessions=4)
    return data, base, graph_svc, kg, store

data, base_svc, graph_svc, kg, store = load_models()

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.title("🎬 Movie Recommender")
page = st.sidebar.radio("Navigate", ["Recommendations", "Knowledge Graph", "A/B Dashboard"])
user_id = st.sidebar.number_input("User ID", min_value=1, max_value=500, value=1)
n_recs  = st.sidebar.slider("# Recommendations", 5, 20, 10)
group   = assign_group(user_id)
st.sidebar.info(f"User {user_id} → Group **{group}**")

# ══════════════════════════════════════════════════════════════════════════════
if page == "Recommendations":
# ══════════════════════════════════════════════════════════════════════════════
    st.title("🎬 Personalized Recommendations")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Group A — Pure ALS")
        recs_a = base_svc.recommend_for_user(user_id, n=n_recs)
        store.log_impression(user_id, [r["movie_id"] for r in recs_a], "A")
        for r in recs_a:
            with st.expander(f"**{r['match_pct']}%** {r['title']} ({r['year']})"):
                st.write(f"🎭 Genres: {', '.join(r['genres'])}")
                st.write(f"🎬 Director: {r['director']}")
                st.write(f"⭐ Avg Rating: {r['avg_rating']}")
                if st.button("👍 Click", key=f"a_{r['movie_id']}"):
                    store.log_click(user_id, r["movie_id"], "A")
                    st.success("Logged!")

    with col2:
        st.subheader("Group B — Graph Enhanced")
        recs_b = graph_svc.recommend_for_user(user_id, n=n_recs)
        store.log_impression(user_id, [r["movie_id"] for r in recs_b], "B")
        for r in recs_b:
            with st.expander(f"**{r['match_pct']}%** {r['title']} ({r['year']})"):
                st.write(f"🎭 Genres: {', '.join(r['genres'])}")
                st.write(f"🎬 Director: {r['director']}")
                st.write(f"💡 *{r['explanation']}*")
                if st.button("👍 Click", key=f"b_{r['movie_id']}"):
                    store.log_click(user_id, r["movie_id"], "B")
                    st.success("Logged!")

    st.subheader("📜 Watch History")
    hist = base_svc.get_user_history(user_id, n=10)
    if hist:
        st.dataframe(pd.DataFrame(hist), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
elif page == "Knowledge Graph":
# ══════════════════════════════════════════════════════════════════════════════
    st.title("🧠 Knowledge Graph")
    stats = kg.get_stats()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Nodes",   stats["total_nodes"])
    c2.metric("Edges",   stats["total_edges"])
    c3.metric("Avg Deg", f"{stats['avg_degree']:.1f}")
    c4.metric("Genres",  stats["node_types"]["genre"])

    st.subheader("Node Types")
    st.bar_chart(pd.Series(stats["node_types"]))

    st.subheader("Edge Types")
    st.bar_chart(pd.Series(stats["edge_types"]))

    st.subheader("Explore Movie Neighbourhood")
    movie_id = st.number_input("Movie ID", min_value=1, max_value=200, value=1)
    movie_row = data.movies_df[data.movies_df["movie_id"] == movie_id]
    if not movie_row.empty:
        m = movie_row.iloc[0]
        st.write(f"**{m['title']}** ({m['year']}) — {m['genres']}")
        nbrs = kg.get_movie_neighbours(movie_id)
        for ntype, names in nbrs.items():
            st.write(f"**{ntype.capitalize()}**: {', '.join(names)}")

        st.subheader("Similar Movies (Graph Similarity)")
        all_ids = data.movies_df["movie_id"].tolist()
        sims = [(mid, kg.graph_similarity(movie_id, mid))
                for mid in all_ids if mid != movie_id]
        sims.sort(key=lambda x: -x[1])
        top_sims = sims[:8]
        rows = []
        for mid, sim in top_sims:
            row = data.movies_df[data.movies_df["movie_id"]==mid]
            if not row.empty:
                r = row.iloc[0]
                rows.append({"Title":r["title"],"Year":r["year"],
                             "Genres":r["genres"],"Similarity":f"{sim:.3f}"})
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True)

# ══════════════════════════════════════════════════════════════════════════════
elif page == "A/B Dashboard":
# ══════════════════════════════════════════════════════════════════════════════
    st.title("🧪 A/B Testing Dashboard")
    summary = get_dashboard_summary(store)
    metrics = summary["group_metrics"]
    sig     = summary["significance"]

    # Metrics
    for grp, color in [("A","blue"), ("B","violet")]:
        m = metrics.get(grp, {})
        st.subheader(f"Group {grp} — {'Pure ALS' if grp=='A' else 'Graph Enhanced'}")
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Impressions", m.get("impressions",0))
        c2.metric("Clicks",      m.get("clicks",0))
        c3.metric("CTR",         f"{m.get('ctr',0)*100:.1f}%")
        c4.metric("Avg Rating",  f"{m.get('avg_rating',0):.2f} ★")

    # Significance
    st.subheader("📊 Statistical Significance (z-test)")
    col1, col2, col3 = st.columns(3)
    col1.metric("z-score",  sig["z_score"])
    col2.metric("p-value",  sig["p_value"])
    col3.metric("CTR Lift", f"+{sig['lift_pct']}%")

    if sig["significant"]:
        st.success(f"✅ Statistically significant at {sig['confidence']*100:.0f}% confidence! Winner: **{sig['winner']}**")
    else:
        st.warning("⏳ Not yet statistically significant. Keep collecting data.")

    # Rank CTR chart
    st.subheader("CTR by Rank Position")
    rank_df = pd.DataFrame({
        "Group A (ALS)":   summary["rank_ctr"]["A"],
        "Group B (Graph)": summary["rank_ctr"]["B"],
    }, index=[f"#{i+1}" for i in range(10)])
    st.bar_chart(rank_df)

    st.subheader("Total Events")
    st.info(f"**{summary['total_events']:,}** events logged")
    if st.button("🔄 Reset Events"):
        store.reset()
        st.rerun()
