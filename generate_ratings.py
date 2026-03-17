"""
DDR Measurement System — Generate Difficulty Ratings

Reads all player scores from the database, runs the IRT engine,
and writes computed difficulty ratings back to the DB.

Usage:
    python generate_ratings.py                          # default: SP expert
    python generate_ratings.py --mode SP --diff expert
    python generate_ratings.py --prior-sigma 1.5        # more trust in 3icecream
    python generate_ratings.py --all                    # all mode/diff combos
"""

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path

from irt_engine import IRTEngine, compute_player_performance, performance_label

DB_PATH = Path(__file__).parent / "ddr.db"


# ── Schema for computed results ────────────────────────────────────────

RATING_SCHEMA = """
CREATE TABLE IF NOT EXISTS computed_difficulties (
    song_id         TEXT NOT NULL,
    mode            TEXT NOT NULL,       -- SP / DP
    difficulty      TEXT NOT NULL,       -- expert / challenge / etc.
    level           INTEGER,            -- official level
    song_name       TEXT,
    seed_difficulty REAL,               -- 3icecream abs_diff (prior)
    d_aaa           REAL,               -- IRT-computed AAA difficulty
    se_aaa          REAL,               -- standard error
    d_pass          REAL,               -- IRT-computed pass difficulty
    se_pass         REAL,
    d_score         REAL,               -- IRT-computed score difficulty
    se_score        REAL,
    confidence      REAL,               -- 0-1 (higher = more reliable)
    n_observations  INTEGER,            -- how many player-scores contributed
    updated_at      TEXT,
    PRIMARY KEY (song_id, mode, difficulty)
);

CREATE TABLE IF NOT EXISTS player_ratings (
    player_id       INTEGER NOT NULL,
    mode            TEXT NOT NULL,
    difficulty      TEXT NOT NULL,
    theta_aaa       REAL,
    theta_pass      REAL,
    theta_score     REAL,
    n_scores        INTEGER,
    updated_at      TEXT,
    PRIMARY KEY (player_id, mode, difficulty)
);

CREATE TABLE IF NOT EXISTS rating_runs (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    mode            TEXT,
    difficulty      TEXT,
    n_players       INTEGER,
    n_songs         INTEGER,
    n_observations  INTEGER,
    prior_sigma     REAL,
    iterations      INTEGER,
    converged       INTEGER,
    run_at          TEXT
);
"""


# ── Helpers ────────────────────────────────────────────────────────────

def get_seed_difficulties(conn: sqlite3.Connection,
                          mode: str, diff: str) -> dict[str, float]:
    """Get 3icecream abs_diff for each song as seed/prior."""
    # Map difficulty name to column prefix
    col_map = {
        ("SP", "beginner"):  ("sp_beg_level", "sp_beg_tier"),
        ("SP", "basic"):     ("sp_bas_level", "sp_bas_tier"),
        ("SP", "difficult"): ("sp_dif_level", "sp_dif_tier"),
        ("SP", "expert"):    ("sp_exp_level", "sp_exp_tier"),
        ("SP", "challenge"): ("sp_cha_level", "sp_cha_tier"),
        ("DP", "basic"):     ("dp_bas_level", "dp_bas_tier"),
        ("DP", "difficult"): ("dp_dif_level", "dp_dif_tier"),
        ("DP", "expert"):    ("dp_exp_level", "dp_exp_tier"),
        ("DP", "challenge"): ("dp_cha_level", "dp_cha_tier"),
    }
    lv_col, tier_col = col_map.get((mode, diff), (None, None))
    if lv_col is None:
        return {}

    rows = conn.execute(f"""
        SELECT song_id, {lv_col}, {tier_col}
        FROM songs
        WHERE {lv_col} IS NOT NULL AND {lv_col} > 0
          AND {tier_col} IS NOT NULL
    """).fetchall()

    seeds = {}
    for song_id, level, tier in rows:
        if tier >= 1.0:
            tier = 0.333   # unrated → mid-range default
        seeds[song_id] = level + tier
    return seeds


def get_observations(conn: sqlite3.Connection,
                     mode: str, diff: str) -> list[dict]:
    """Get all player scores for this mode/difficulty."""
    rows = conn.execute("""
        SELECT player_id, song_id, score, is_aaa, is_pass
        FROM scores
        WHERE mode = ? AND difficulty = ?
          AND score IS NOT NULL
          AND song_id IS NOT NULL
    """, (mode, diff)).fetchall()

    observations = []
    for player_id, song_id, score, is_aaa, is_pass in rows:
        observations.append({
            "player_id": player_id,
            "song_id": song_id,
            "score": score,
            "is_aaa": is_aaa or 0,
            "is_pass": is_pass or 0,
        })
    return observations


def get_song_names(conn: sqlite3.Connection) -> dict[str, str]:
    rows = conn.execute("SELECT song_id, song_name FROM songs").fetchall()
    return {r[0]: r[1] for r in rows}


def get_song_levels(conn: sqlite3.Connection,
                    mode: str, diff: str) -> dict[str, int]:
    col_map = {
        ("SP", "beginner"):  "sp_beg_level",
        ("SP", "basic"):     "sp_bas_level",
        ("SP", "difficult"): "sp_dif_level",
        ("SP", "expert"):    "sp_exp_level",
        ("SP", "challenge"): "sp_cha_level",
        ("DP", "basic"):     "dp_bas_level",
        ("DP", "difficult"): "dp_dif_level",
        ("DP", "expert"):    "dp_exp_level",
        ("DP", "challenge"): "dp_cha_level",
    }
    col = col_map.get((mode, diff))
    if col is None:
        return {}
    rows = conn.execute(f"SELECT song_id, {col} FROM songs WHERE {col} > 0").fetchall()
    return {r[0]: r[1] for r in rows}


# ── Main rating generation ─────────────────────────────────────────────

def generate_ratings(mode: str = "SP", diff: str = "expert",
                     prior_sigma: float = 2.0,
                     max_iter: int = 100,
                     verbose: bool = True) -> dict | None:
    """Run IRT and save results to database. Returns the IRT result dict."""
    conn = sqlite3.connect(DB_PATH)

    # Ensure rating tables exist
    conn.executescript(RATING_SCHEMA)

    if verbose:
        print(f"\n{'='*60}")
        print(f"  Generating ratings: {mode} {diff.upper()}")
        print(f"  Prior σ = {prior_sigma}")
        print(f"{'='*60}")

    # Gather data
    seed_diffs = get_seed_difficulties(conn, mode, diff)
    observations = get_observations(conn, mode, diff)
    song_names = get_song_names(conn)
    song_levels = get_song_levels(conn, mode, diff)

    if not observations:
        print("  No observations found. Skipping.")
        conn.close()
        return None

    n_players = len(set(o["player_id"] for o in observations))
    n_songs = len(set(o["song_id"] for o in observations))

    if verbose:
        print(f"  Seed difficulties: {len(seed_diffs)} songs")
        print(f"  Observations: {len(observations)} ({n_players} players × {n_songs} songs)")

    # Run IRT
    engine = IRTEngine(prior_sigma=prior_sigma)
    result = engine.fit(observations, seed_diffs,
                        max_iter=max_iter, verbose=verbose)

    now = datetime.now(timezone.utc).isoformat()

    # ── Save computed difficulties ─────────────────────────────
    for song_id, diffs in result["difficulties"].items():
        conn.execute("""
            INSERT OR REPLACE INTO computed_difficulties
            (song_id, mode, difficulty, level, song_name,
             seed_difficulty, d_aaa, se_aaa, d_pass, se_pass,
             d_score, se_score, confidence, n_observations, updated_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            song_id, mode, diff,
            song_levels.get(song_id),
            song_names.get(song_id, "?"),
            diffs["seed_difficulty"],
            diffs["d_aaa"], diffs["se_aaa"],
            diffs["d_pass"], diffs["se_pass"],
            diffs["d_score"], diffs["se_score"],
            diffs["confidence"], diffs["n_observations"],
            now
        ))

    # ── Save player ratings ────────────────────────────────────
    for pid, skills in result["player_skills"].items():
        conn.execute("""
            INSERT OR REPLACE INTO player_ratings
            (player_id, mode, difficulty, theta_aaa, theta_pass,
             theta_score, n_scores, updated_at)
            VALUES (?,?,?,?,?,?,?,?)
        """, (
            pid, mode, diff,
            skills["theta_aaa"], skills["theta_pass"],
            skills["theta_score"], skills["n_scores"],
            now
        ))

    # ── Save run metadata ──────────────────────────────────────
    conn.execute("""
        INSERT INTO rating_runs
        (mode, difficulty, n_players, n_songs, n_observations,
         prior_sigma, iterations, converged, run_at)
        VALUES (?,?,?,?,?,?,?,?,?)
    """, (
        mode, diff, n_players, n_songs, len(observations),
        prior_sigma, result["iterations"], int(result["converged"]),
        now
    ))

    conn.commit()

    # ── Report ─────────────────────────────────────────────────
    if verbose:
        print(f"\n  Results saved to database.")
        print(f"  Converged: {result['converged']} ({result['iterations']} iterations)")

        # Show top hardest / easiest songs by d_score
        sorted_songs = sorted(result["difficulties"].items(),
                              key=lambda x: x[1]["d_score"], reverse=True)

        print(f"\n  Top 15 HARDEST songs (by d_score):")
        print(f"  {'Song':<40} {'Lv':>3} {'Seed':>6} {'d_score':>7} {'d_aaa':>6} {'SE':>5} {'Conf':>5} {'N':>3}")
        print(f"  {'-'*40} {'---':>3} {'------':>6} {'-------':>7} {'------':>6} {'-----':>5} {'-----':>5} {'---':>3}")
        for sid, d in sorted_songs[:15]:
            name = song_names.get(sid, sid)[:39]
            lv = song_levels.get(sid, 0)
            seed = d["seed_difficulty"] or 0
            print(f"  {name:<40} {lv:>3} {seed:>6.2f} {d['d_score']:>7.3f} "
                  f"{d['d_aaa']:>6.2f} {d['se_score']:>5.3f} "
                  f"{d['confidence']:>5.2f} {d['n_observations']:>3}")

        print(f"\n  Top 15 EASIEST songs (by d_score):")
        for sid, d in sorted_songs[-15:][::-1]:
            name = song_names.get(sid, sid)[:39]
            lv = song_levels.get(sid, 0)
            seed = d["seed_difficulty"] or 0
            print(f"  {name:<40} {lv:>3} {seed:>6.2f} {d['d_score']:>7.3f} "
                  f"{d['d_aaa']:>6.2f} {d['se_score']:>5.3f} "
                  f"{d['confidence']:>5.2f} {d['n_observations']:>3}")

        # Player rankings
        sorted_players = sorted(result["player_skills"].items(),
                                key=lambda x: x[1]["theta_score"], reverse=True)
        print(f"\n  Player rankings (by θ_score):")
        # Look up player names
        player_names = {}
        pids = [p for p, _ in sorted_players]
        if pids:
            placeholders = ",".join("?" * len(pids))
            rows = conn.execute(
                f"SELECT player_id, player_name FROM players "
                f"WHERE player_id IN ({placeholders})", pids).fetchall()
            player_names = {r[0]: r[1] for r in rows}

        for pid, sk in sorted_players:
            pname = player_names.get(pid, f"Player {pid}")
            print(f"    {pname:<20} θ_score={sk['theta_score']:>6.2f}  "
                  f"θ_aaa={sk['theta_aaa']:>6.2f}  "
                  f"θ_pass={sk['theta_pass']:>6.2f}  "
                  f"({sk['n_scores']} scores)")

    conn.close()
    return result


# ── CLI ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Generate IRT-based difficulty ratings from multi-player data")
    parser.add_argument("--mode", default="SP", choices=["SP", "DP"])
    parser.add_argument("--diff", default="expert",
                        choices=["beginner", "basic", "difficult", "expert", "challenge"])
    parser.add_argument("--prior-sigma", type=float, default=2.0,
                        help="Prior σ: 1.0=trust 3icecream, 5.0=mostly data-driven")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--all", action="store_true",
                        help="Generate ratings for all mode/difficulty combos")
    args = parser.parse_args()

    if args.all:
        combos = [
            ("SP", "basic"), ("SP", "difficult"), ("SP", "expert"), ("SP", "challenge"),
            ("DP", "basic"), ("DP", "difficult"), ("DP", "expert"), ("DP", "challenge"),
        ]
        for mode, diff in combos:
            generate_ratings(mode, diff, args.prior_sigma, args.max_iter)
    else:
        generate_ratings(args.mode, args.diff, args.prior_sigma, args.max_iter)
