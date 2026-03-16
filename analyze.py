"""
DDR Measurement System - Analysis
Computes per-chart performance ratings from a single player's scores,
using 3icecream abs_diff as the baseline difficulty scale.

Usage:
    python analyze.py               # SP Expert report (default)
    python analyze.py --mode SP --diff expert
    python analyze.py --mode SP --diff challenge
    python analyze.py --mode DP --diff expert
    python analyze.py --top 20      # show worst/best performing charts
"""

import argparse
import sqlite3
import math
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

DB_PATH = Path(__file__).parent / "ddr.db"


# ── Utility ────────────────────────────────────────────────────────────────

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def logit(p: float) -> float:
    p = max(1e-6, min(1 - 1e-6, p))
    return math.log(p / (1 - p))


# ── Score → performance ────────────────────────────────────────────────────

def score_to_ratio(score: int) -> float:
    """Convert raw score to 0–1 ratio."""
    return score / 1_000_000


def performance_label(perf: float) -> str:
    """Human-readable label for a performance deviation."""
    if perf >= 1.5:   return "★★★ exceptional"
    if perf >= 0.75:  return "★★  above average"
    if perf >= 0.25:  return "★   good"
    if perf >= -0.25: return "    on target"
    if perf >= -0.75: return "↓   below average"
    if perf >= -1.5:  return "↓↓  struggling"
    return                    "↓↓↓ very hard"


# ── Skill estimation (single player) ──────────────────────────────────────
#
# We model the player's AAA probability on a chart as:
#   P(AAA | θ, d) = sigmoid(k * (θ - d))
# where θ = player skill, d = abs_diff, k = slope (steepness).
#
# For a single player we can't run full IRT, but we can estimate θ
# by finding the abs_diff that gives ~50% AAA rate in our data.
# We do this by fitting a logistic regression of is_aaa ~ abs_diff.

def fit_logistic(data: list[tuple[float, int]]) -> tuple[float, float]:
    """
    Simple gradient-descent logistic regression.
    data: list of (abs_diff, is_aaa)
    Returns (intercept, slope) so that P(AAA) = sigmoid(intercept + slope * abs_diff)
    The "AAA border" is at abs_diff = -intercept / slope.
    """
    intercept, slope = 5.0, -0.5  # initial guess
    lr = 0.01
    for _ in range(5000):
        grad_i = grad_s = 0.0
        for d, y in data:
            p = sigmoid(intercept + slope * d)
            err = p - y
            grad_i += err
            grad_s += err * d
        intercept -= lr * grad_i / len(data)
        slope     -= lr * grad_s / len(data)
    return intercept, slope


# ── Per-chart performance ──────────────────────────────────────────────────

def compute_performance(score: int, abs_diff: float,
                        intercept: float, slope: float) -> float:
    """
    Returns a z-score-like performance value:
      > 0  = doing better than expected for this difficulty
      = 0  = exactly on the estimated curve
      < 0  = doing worse than expected

    Method: compare actual score_ratio to the expected score_ratio
    at this difficulty level, normalised by a fixed bandwidth.
    """
    # Expected AAA probability at this difficulty
    p_aaa_expected = sigmoid(intercept + slope * abs_diff)

    # Convert score to "AAA probability equivalent" (soft mapping)
    # Score 999000 → 1.0, Score 950000 → 0.5, Score 900000 → 0.1 (rough sigmoid)
    # We use: P_actual = sigmoid((score/1e6 - 0.974) * 50)
    score_ratio = score / 1_000_000
    p_aaa_actual = sigmoid((score_ratio - 0.974) * 50)

    # Performance = logit difference (how far from expected on the logit scale)
    return logit(p_aaa_actual) - logit(p_aaa_expected)


# ── Reporting ──────────────────────────────────────────────────────────────

def run_analysis(mode: str = "SP", diff: str = "expert",
                 top_n: int = 20, min_level: int = 0) -> None:
    conn = sqlite3.connect(DB_PATH)

    # Pull all scored charts for this mode/diff with tier data
    rows = conn.execute("""
        SELECT song_title, score, level, tier, abs_diff, is_aaa, is_pass,
               rank, clear_kind, flare_skill
        FROM scores
        WHERE mode=? AND difficulty=?
          AND score IS NOT NULL
          AND abs_diff IS NOT NULL
          AND level >= ?
        ORDER BY abs_diff
    """, (mode, diff, min_level)).fetchall()

    if not rows:
        print(f"No data for {mode} {diff} (level >= {min_level}).")
        conn.close()
        return

    print(f"\n{'='*65}")
    print(f"  {mode} {diff.upper()}  |  {len(rows)} charts with scores")
    print(f"{'='*65}")

    # ── Fit logistic model ────────────────────────────────────────────────
    fit_data = [(r[4], r[5]) for r in rows]  # (abs_diff, is_aaa)
    intercept, slope = fit_logistic(fit_data)
    aaa_border = -intercept / slope

    print(f"\n  Estimated AAA border (50% probability): abs_diff = {aaa_border:.2f}")
    print(f"  (= official level {int(aaa_border)} + tier {aaa_border % 1:.2f})")
    print(f"  Logistic params: intercept={intercept:.3f}, slope={slope:.3f}\n")

    # ── Distribution by level ─────────────────────────────────────────────
    print("  AAA rate by official level:")
    from collections import defaultdict
    by_level: dict[int, list] = defaultdict(list)
    for r in rows:
        by_level[r[2]].append(r)

    for lv in sorted(by_level):
        grp = by_level[lv]
        n = len(grp)
        aaa = sum(1 for r in grp if r[5])
        avg_score = sum(r[1] for r in grp) / n
        bar = "#" * int(aaa / n * 20)
        print(f"    Lv{lv:2d}  {n:3d} charts | AAA {aaa:3d}/{n:3d} ({aaa/n*100:4.0f}%)  "
              f"{bar:<20}  avg {avg_score:.0f}")

    # ── Per-chart performance ─────────────────────────────────────────────
    perf_rows = []
    for r in rows:
        title, score, level, tier, abs_diff, is_aaa, is_pass, rank, clear_kind, flare = r
        perf = compute_performance(score, abs_diff, intercept, slope)
        perf_rows.append({
            "title": title, "score": score, "level": level, "tier": tier,
            "abs_diff": abs_diff, "is_aaa": is_aaa, "perf": perf,
            "rank": rank, "clear_kind": clear_kind, "flare": flare,
        })

    # Sort by performance
    perf_rows.sort(key=lambda x: x["perf"], reverse=True)

    print(f"\n  Top {top_n} BEST performing charts (score above expected):")
    print(f"  {'Song':<38} {'Lv':>3} {'Tier':>5} {'Score':>8} {'Perf':>7}  Label")
    print(f"  {'-'*38} {'---':>3} {'-----':>5} {'-------':>8} {'-------':>7}  -----")
    for r in perf_rows[:top_n]:
        tier_str = f"{r['tier']:.2f}" if r["tier"] is not None else " N/A"
        aaa_mark = "★" if r["is_aaa"] else " "
        print(f"  {aaa_mark}{r['title'][:37]:<37} {r['level']:>3} {tier_str:>5} "
              f"{r['score']:>8}  {r['perf']:>+6.2f}  {performance_label(r['perf'])}")

    print(f"\n  Top {top_n} WORST performing charts (score below expected):")
    print(f"  {'Song':<38} {'Lv':>3} {'Tier':>5} {'Score':>8} {'Perf':>7}  Label")
    print(f"  {'-'*38} {'---':>3} {'-----':>5} {'-------':>8} {'-------':>7}  -----")
    for r in perf_rows[-top_n:][::-1]:
        tier_str = f"{r['tier']:.2f}" if r["tier"] is not None else " N/A"
        aaa_mark = "★" if r["is_aaa"] else " "
        print(f"  {aaa_mark}{r['title'][:37]:<37} {r['level']:>3} {tier_str:>5} "
              f"{r['score']:>8}  {r['perf']:>+6.2f}  {performance_label(r['perf'])}")

    # ── Overall skill summary ─────────────────────────────────────────────
    avg_perf = sum(r["perf"] for r in perf_rows) / len(perf_rows)
    print(f"\n  Overall average performance deviation: {avg_perf:+.3f}")
    print(f"  (0 = exactly on curve; + = above expectations; - = below)")

    conn.close()


# ── CLI ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="SP", choices=["SP", "DP"])
    parser.add_argument("--diff", default="expert",
                        choices=["beginner","basic","difficult","expert","challenge"])
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--min-level", type=int, default=0)
    args = parser.parse_args()

    run_analysis(mode=args.mode, diff=args.diff,
                 top_n=args.top, min_level=args.min_level)
