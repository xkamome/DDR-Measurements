"""
DDR Measurement System - Local Web Server
Serves the analysis frontend and provides JSON API endpoints.
No external dependencies — uses only Python stdlib.

Usage:  python server.py
Then open http://localhost:8765
"""

import json
import math
import sqlite3
import sys
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse, parse_qs

import os
PORT = int(os.environ.get("PORT", 8765))
BASE = Path(__file__).parent
DB_PATH = BASE / "ddr.db"


# ── Math helpers (same as analyze.py) ──────────────────────────────────────

def sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))

def logit(p):
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1 - p))

def fit_logistic(data):
    intercept, slope = 5.0, -0.5
    lr = 0.01
    for _ in range(5000):
        gi = gs = 0.0
        for d, y in data:
            p = sigmoid(intercept + slope * d)
            err = p - y
            gi += err
            gs += err * d
        intercept -= lr * gi / len(data)
        slope     -= lr * gs / len(data)
    return intercept, slope

def compute_performance(score, abs_diff, intercept, slope):
    p_expected = sigmoid(intercept + slope * abs_diff)
    p_actual   = sigmoid((score / 1_000_000 - 0.974) * 50)
    return logit(p_actual) - logit(p_expected)


# ── API data builder ───────────────────────────────────────────────────────

def get_analysis(mode="SP", diff="expert", min_level=0):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # Player info
    player = dict(conn.execute("SELECT * FROM players LIMIT 1").fetchone())

    # Scores
    rows = conn.execute("""
        SELECT song_title, score, level, tier, abs_diff, is_aaa, is_pass,
               rank, clear_kind, flare_skill
        FROM scores
        WHERE mode=? AND difficulty=? AND score IS NOT NULL
              AND abs_diff IS NOT NULL AND level >= ?
        ORDER BY abs_diff
    """, (mode, diff, min_level)).fetchall()
    rows = [dict(r) for r in rows]

    if not rows:
        conn.close()
        return {"error": "No data", "player": player}

    # Fit model
    fit_data = [(r["abs_diff"], r["is_aaa"]) for r in rows]
    intercept, slope = fit_logistic(fit_data)
    aaa_border = -intercept / slope

    # Per-chart performance
    for r in rows:
        r["perf"] = round(compute_performance(r["score"], r["abs_diff"],
                                               intercept, slope), 3)
        r["score_ratio"] = round(r["score"] / 1_000_000, 6)

    # Summary by level
    level_summary = {}
    for r in rows:
        lv = r["level"]
        if lv not in level_summary:
            level_summary[lv] = {"level": lv, "count": 0, "aaa": 0,
                                 "total_score": 0}
        level_summary[lv]["count"] += 1
        level_summary[lv]["aaa"]   += r["is_aaa"] or 0
        level_summary[lv]["total_score"] += r["score"]
    for s in level_summary.values():
        s["avg_score"] = round(s["total_score"] / s["count"])
        s["aaa_rate"]  = round(s["aaa"] / s["count"], 4)
        del s["total_score"]

    conn.close()
    return {
        "player": player,
        "mode": mode,
        "difficulty": diff,
        "total_charts": len(rows),
        "model": {
            "intercept": round(intercept, 4),
            "slope": round(slope, 4),
            "aaa_border": round(aaa_border, 2),
        },
        "level_summary": sorted(level_summary.values(), key=lambda x: x["level"]),
        "charts": sorted(rows, key=lambda x: x["perf"], reverse=True),
    }


# ── IRT Difficulty Table ───────────────────────────────────────────────

def get_difficulty_table(mode="SP", diff="expert", sort_by="d_score"):
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row

    # Check if computed_difficulties table exists and has data
    try:
        rows = conn.execute("""
            SELECT song_id, song_name, level, seed_difficulty,
                   d_aaa, se_aaa, d_pass, se_pass,
                   d_score, se_score, confidence, n_observations
            FROM computed_difficulties
            WHERE mode=? AND difficulty=?
            ORDER BY d_score DESC
        """, (mode, diff)).fetchall()
    except sqlite3.OperationalError:
        rows = []

    if not rows:
        conn.close()
        return {"error": "No IRT ratings yet. Run generate_ratings.py first.",
                "songs": [], "meta": {}}

    songs = [dict(r) for r in rows]

    # Get last run info
    try:
        run = conn.execute("""
            SELECT * FROM rating_runs
            WHERE mode=? AND difficulty=?
            ORDER BY run_at DESC LIMIT 1
        """, (mode, diff)).fetchone()
        meta = dict(run) if run else {}
    except sqlite3.OperationalError:
        meta = {}

    conn.close()

    # Sort
    valid_sorts = {"d_score", "d_aaa", "d_pass", "seed_difficulty",
                   "level", "confidence"}
    if sort_by not in valid_sorts:
        sort_by = "d_score"
    songs.sort(key=lambda x: x.get(sort_by) or 0, reverse=True)

    return {"songs": songs, "meta": meta}


# ── HTTP Handler ───────────────────────────────────────────────────────────

class DDRHandler(SimpleHTTPRequestHandler):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE / "static"), **kwargs)

    def do_GET(self):
        parsed = urlparse(self.path)

        if parsed.path == "/api/analysis":
            qs = parse_qs(parsed.query)
            mode = qs.get("mode", ["SP"])[0]
            diff = qs.get("diff", ["expert"])[0]
            min_lv = int(qs.get("min_level", ["0"])[0])
            data = get_analysis(mode, diff, min_lv)
            self._json_response(data)

        elif parsed.path == "/api/modes":
            conn = sqlite3.connect(DB_PATH)
            rows = conn.execute("""
                SELECT DISTINCT mode, difficulty, COUNT(*) as n
                FROM scores WHERE score IS NOT NULL
                GROUP BY mode, difficulty
                ORDER BY mode, CASE difficulty
                    WHEN 'beginner' THEN 1 WHEN 'basic' THEN 2
                    WHEN 'difficult' THEN 3 WHEN 'expert' THEN 4
                    WHEN 'challenge' THEN 5 END
            """).fetchall()
            conn.close()
            self._json_response([{"mode": r[0], "difficulty": r[1],
                                  "count": r[2]} for r in rows])

        elif parsed.path == "/api/difficulty_table":
            qs = parse_qs(parsed.query)
            mode = qs.get("mode", ["SP"])[0]
            diff = qs.get("diff", ["expert"])[0]
            sort_by = qs.get("sort", ["d_score"])[0]
            data = get_difficulty_table(mode, diff, sort_by)
            self._json_response(data)

        elif parsed.path == "/api/players":
            conn = sqlite3.connect(DB_PATH)
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT p.player_id, p.player_name, p.ddr_code,
                       p.flare_sp, p.flare_dp,
                       COUNT(s.score_id) as n_scores,
                       pr.theta_aaa, pr.theta_score
                FROM players p
                LEFT JOIN scores s ON p.player_id = s.player_id AND s.score IS NOT NULL
                LEFT JOIN player_ratings pr ON p.player_id = pr.player_id
                    AND pr.mode = 'SP' AND pr.difficulty = 'expert'
                GROUP BY p.player_id
                ORDER BY pr.theta_score DESC
            """).fetchall()
            conn.close()
            self._json_response([dict(r) for r in rows])

        elif parsed.path == "/api/rating_runs":
            conn = sqlite3.connect(DB_PATH)
            conn.row_factory = sqlite3.Row
            rows = conn.execute("""
                SELECT * FROM rating_runs ORDER BY run_at DESC LIMIT 20
            """).fetchall()
            conn.close()
            self._json_response([dict(r) for r in rows])

        else:
            super().do_GET()

    def _json_response(self, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", len(body))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        # quieter logging
        pass


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"DDR Measurement System")
    print(f"Open http://localhost:{PORT}")
    server = HTTPServer(("", PORT), DDRHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
