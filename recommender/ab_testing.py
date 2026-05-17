"""
ab_testing.py — A/B Testing layer (Improvement #6)
Group A → Pure ALS  |  Group B → Graph-enhanced
Tracks: CTR, avg rating, statistical significance (z-test)
"""

import sqlite3, hashlib, time, os, json
import numpy as np
from typing import Dict, List
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ab_events.db")


def assign_group(user_id: int, salt: str = "rec_v1") -> str:
    """Deterministic 50/50 hash-based assignment."""
    h = int(hashlib.md5(f"{salt}:{user_id}".encode()).hexdigest(), 16)
    return "A" if h % 2 == 0 else "B"


class EventStore:
    """SQLite event log: impressions, clicks, ratings per user/group."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._conn() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS events (
                    id         INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts         REAL    NOT NULL,
                    user_id    INTEGER NOT NULL,
                    movie_id   INTEGER NOT NULL,
                    ab_group   TEXT    NOT NULL,
                    event_type TEXT    NOT NULL,
                    rank       INTEGER,
                    rating     REAL,
                    model      TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_grp ON events(ab_group,event_type);
            """)

    def log_impression(self, user_id, movie_ids, ab_group, model="als"):
        ts = time.time()
        rows = [(ts,user_id,mid,ab_group,"impression",rank,None,model)
                for rank,mid in enumerate(movie_ids)]
        with self._conn() as c:
            c.executemany(
                "INSERT INTO events(ts,user_id,movie_id,ab_group,"
                "event_type,rank,rating,model) VALUES(?,?,?,?,?,?,?,?)", rows)

    def log_click(self, user_id, movie_id, ab_group, rank=-1, model="als"):
        with self._conn() as c:
            c.execute(
                "INSERT INTO events(ts,user_id,movie_id,ab_group,"
                "event_type,rank,rating,model) VALUES(?,?,?,?,?,?,?,?)",
                (time.time(),user_id,movie_id,ab_group,"click",rank,None,model))

    def log_rating(self, user_id, movie_id, ab_group, rating, model="als"):
        with self._conn() as c:
            c.execute(
                "INSERT INTO events(ts,user_id,movie_id,ab_group,"
                "event_type,rank,rating,model) VALUES(?,?,?,?,?,?,?,?)",
                (time.time(),user_id,movie_id,ab_group,"rating",None,rating,model))

    def get_group_metrics(self) -> Dict[str, Dict]:
        with self._conn() as c:
            rows = c.execute("""
                SELECT ab_group,
                  SUM(CASE WHEN event_type='impression' THEN 1 ELSE 0 END),
                  SUM(CASE WHEN event_type='click'      THEN 1 ELSE 0 END),
                  SUM(CASE WHEN event_type='rating'     THEN 1 ELSE 0 END),
                  AVG(CASE WHEN event_type='rating'     THEN rating END),
                  COUNT(DISTINCT user_id)
                FROM events GROUP BY ab_group
            """).fetchall()
        result = {}
        for grp, imp, clk, rat, avg_r, usr in rows:
            result[grp] = {
                "impressions":  imp or 0,
                "clicks":       clk or 0,
                "ratings":      rat or 0,
                "avg_rating":   round(avg_r,3) if avg_r else 0.0,
                "unique_users": usr or 0,
                "ctr":          round(clk/imp,4) if imp else 0.0,
            }
        return result

    def get_rank_ctr(self) -> Dict[str, List[float]]:
        with self._conn() as c:
            rows = c.execute("""
                SELECT ab_group, rank,
                  SUM(CASE WHEN event_type='impression' THEN 1 ELSE 0 END),
                  SUM(CASE WHEN event_type='click'      THEN 1 ELSE 0 END)
                FROM events WHERE rank IS NOT NULL AND rank < 10
                GROUP BY ab_group, rank ORDER BY ab_group, rank
            """).fetchall()
        result = {"A":[0.0]*10,"B":[0.0]*10}
        for grp,rank,imp,clk in rows:
            if grp in result and rank < 10 and imp > 0:
                result[grp][rank] = round(clk/imp,4)
        return result

    def get_daily_ctr(self) -> List[Dict]:
        with self._conn() as c:
            rows = c.execute("""
                SELECT DATE(ts,'unixepoch') AS day, ab_group,
                  SUM(CASE WHEN event_type='impression' THEN 1 ELSE 0 END),
                  SUM(CASE WHEN event_type='click'      THEN 1 ELSE 0 END)
                FROM events GROUP BY day, ab_group ORDER BY day
            """).fetchall()
        return [{"day":d,"group":g,"impressions":i,
                 "ctr":round(cl/i,4) if i else 0.0}
                for d,g,i,cl in rows]

    def total_events(self) -> int:
        with self._conn() as c:
            return c.execute("SELECT COUNT(*) FROM events").fetchone()[0]

    def reset(self):
        with self._conn() as c:
            c.execute("DELETE FROM events")
        print("Event log cleared.")


def z_test_ctr(n_a,clicks_a,n_b,clicks_b,confidence=0.95) -> Dict:
    """Two-proportion z-test on CTR difference."""
    if n_a == 0 or n_b == 0:
        return {"z_score":0.0,"p_value":1.0,"significant":False,
                "winner":"insufficient data","lift_pct":0.0,"p_a":0.0,"p_b":0.0}
    p_a = clicks_a/n_a; p_b = clicks_b/n_b
    p_pool = (clicks_a+clicks_b)/(n_a+n_b)
    se = np.sqrt(p_pool*(1-p_pool)*(1/n_a+1/n_b))+1e-9
    z  = (p_b-p_a)/se
    from scipy.stats import norm as sn
    p_val = 2*(1-sn.cdf(abs(z)))
    sig   = p_val < (1-confidence)
    lift  = ((p_b-p_a)/(p_a+1e-9))*100
    return {
        "z_score":     round(float(z),3),
        "p_value":     round(float(p_val),4),
        "significant": bool(sig),
        "confidence":  confidence,
        "lift_pct":    round(float(lift),1),
        "winner":      ("B (Graph)" if z>0 else "A (ALS)") if sig else "No winner yet",
        "p_a":         round(p_a,4),
        "p_b":         round(p_b,4),
    }


def get_dashboard_summary(store: EventStore) -> Dict:
    metrics   = store.get_group_metrics()
    rank_ctr  = store.get_rank_ctr()
    daily_ctr = store.get_daily_ctr()
    ma = metrics.get("A",{}); mb = metrics.get("B",{})
    stats = z_test_ctr(
        ma.get("impressions",0), ma.get("clicks",0),
        mb.get("impressions",0), mb.get("clicks",0))
    return {
        "group_metrics": metrics,
        "rank_ctr":      rank_ctr,
        "daily_ctr":     daily_ctr,
        "significance":  stats,
        "total_events":  store.total_events(),
        "generated_at":  datetime.utcnow().isoformat(),
    }


def simulate_events(store: EventStore, n_users=100,
                    sessions=3, graph_ctr_boost=0.12):
    """Generate synthetic A/B events for demo purposes."""
    import random
    rng = random.Random(42)
    movie_ids = list(range(1,201))
    for user_id in range(1,n_users+1):
        group    = assign_group(user_id)
        base_ctr = 0.18 if group=="A" else 0.18+graph_ctr_boost
        for _ in range(sessions):
            shown = rng.sample(movie_ids,10)
            store.log_impression(user_id,shown,group,
                                 model="als" if group=="A" else "graph")
            for rank,mid in enumerate(shown):
                decay = 1.0/(1+0.3*rank)
                if rng.random() < base_ctr*decay:
                    store.log_click(user_id,mid,group,rank=rank,
                                    model="als" if group=="A" else "graph")
                    if rng.random() < 0.4:
                        r = rng.gauss(3.8 if group=="B" else 3.5, 0.7)
                        store.log_rating(user_id,mid,group,
                                         max(1.0,min(5.0,round(r,1))),
                                         model="als" if group=="A" else "graph")
    print(f"Simulated {store.total_events()} events for {n_users} users")
