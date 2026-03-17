"""
DDR Measurement System — Import a Player's DDR World Export

Adds a new player's scores to the database without resetting existing data.
Designed for incrementally building the multi-player dataset.

Usage:
    python import_player.py path/to/ddrworld-export-XXXX.json
    python import_player.py *.json                # import multiple exports
    python import_player.py --replace player.json # replace existing scores
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

DB_PATH = Path(__file__).parent / "ddr.db"

# Re-use setup_db utilities
from setup_db import (
    load_songdata, build_name_index, tier_val, is_pass_clear,
    _normalize, SCHEMA
)


def import_single_export(conn: sqlite3.Connection,
                         export_path: Path,
                         name_idx: tuple[dict, dict],
                         replace: bool = False) -> dict:
    """
    Import one DDR World export file.

    Returns: summary dict with player info and counts
    """
    exact_idx, norm_idx = name_idx
    export = json.loads(export_path.read_text(encoding="utf-8"))

    profile = export["profile"]
    ddr_code = profile["ddrCode"]
    player_name = profile["playerName"]
    flare = export["status"]["flareGrade"]

    # Upsert player
    conn.execute("""
        INSERT OR IGNORE INTO players(player_name, ddr_code, flare_sp, flare_dp)
        VALUES (?,?,?,?)
    """, (player_name, ddr_code, flare["sp"], flare["dp"]))
    conn.execute("""
        UPDATE players SET player_name=?, flare_sp=?, flare_dp=?
        WHERE ddr_code=?
    """, (player_name, flare["sp"], flare["dp"], ddr_code))
    player_id = conn.execute(
        "SELECT player_id FROM players WHERE ddr_code=?", (ddr_code,)
    ).fetchone()[0]

    # Optionally clear old scores for this player
    if replace:
        deleted = conn.execute(
            "DELETE FROM scores WHERE player_id=?", (player_id,)
        ).rowcount
        print(f"  Cleared {deleted} existing scores for {player_name}")

    # Check if player already has scores
    existing = conn.execute(
        "SELECT COUNT(*) FROM scores WHERE player_id=?", (player_id,)
    ).fetchone()[0]
    if existing > 0 and not replace:
        print(f"  ⚠ {player_name} ({ddr_code}) already has {existing} scores. "
              f"Use --replace to overwrite.")
        return {"player_name": player_name, "skipped": True, "existing": existing}

    # Import scores
    rows = []
    unmatched = set()

    for mode in ("SP", "DP"):
        song_list = export["musicData"][mode.lower()]
        for song_entry in song_list:
            title = song_entry["songTitle"]
            songdata = exact_idx.get(title)
            if songdata is None:
                songdata = norm_idx.get(_normalize(title))
            song_id = songdata["song_id"] if songdata else None
            if songdata is None:
                unmatched.add(title)

            diffs = song_entry.get("difficulties", {})
            for diff_name, chart in diffs.items():
                if chart is None:
                    continue
                raw_score = chart.get("score")
                rank = chart.get("rank", "S_NODISP")
                clear_kind = chart.get("clearKind", "NODISP")

                if rank in ("S_NODISP", "S_NONE") and raw_score is None:
                    continue

                level, tier = (tier_val(songdata, mode, diff_name)
                               if songdata else (None, None))
                abs_diff = (level + tier) if (level and tier is not None) else None
                is_aaa = int(raw_score >= 999000) if raw_score is not None else None
                is_pass = is_pass_clear(clear_kind)

                rows.append((
                    player_id, song_id, title,
                    mode, diff_name,
                    raw_score, rank, clear_kind,
                    chart.get("flareSkill"), chart.get("flareRank"),
                    level, tier, abs_diff, is_aaa, is_pass
                ))

    conn.executemany("""
        INSERT INTO scores
            (player_id, song_id, song_title, mode, difficulty,
             score, rank, clear_kind, flare_skill, flare_rank,
             level, tier, abs_diff, is_aaa, is_pass)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, rows)

    played = sum(1 for r in rows if r[5] is not None)

    summary = {
        "player_name": player_name,
        "ddr_code": ddr_code,
        "player_id": player_id,
        "total_records": len(rows),
        "with_score": played,
        "unmatched_songs": len(unmatched),
    }

    print(f"  ✓ {player_name} ({ddr_code}): {played} scores imported "
          f"({len(unmatched)} unmatched songs)")

    return summary


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        description="Import DDR World score exports into the database")
    parser.add_argument("files", nargs="+", type=Path,
                        help="DDR World export JSON file(s)")
    parser.add_argument("--replace", action="store_true",
                        help="Replace existing scores for this player")
    args = parser.parse_args()

    base = Path(__file__).parent

    # Load songdata for matching
    songdata_path = base / "songdata.js"
    if not songdata_path.exists():
        print("ERROR: songdata.js not found. Run setup_db.py first.")
        sys.exit(1)

    print("Loading songdata...")
    songs = load_songdata(songdata_path)
    name_idx = build_name_index(songs)

    conn = sqlite3.connect(DB_PATH)
    # Ensure schema exists
    conn.executescript(SCHEMA)

    summaries = []
    for f in args.files:
        if not f.exists():
            print(f"  ✗ File not found: {f}")
            continue
        print(f"\nImporting: {f.name}")
        summary = import_single_export(conn, f, name_idx, replace=args.replace)
        summaries.append(summary)

    conn.commit()
    conn.close()

    # Final summary
    print(f"\n{'='*50}")
    print(f"Import complete: {len(summaries)} file(s) processed")
    total_scores = sum(s.get("with_score", 0) for s in summaries)
    print(f"Total scores imported: {total_scores}")

    # Show current player count
    conn = sqlite3.connect(DB_PATH)
    n_players = conn.execute("SELECT COUNT(*) FROM players").fetchone()[0]
    n_scores = conn.execute("SELECT COUNT(*) FROM scores WHERE score IS NOT NULL").fetchone()[0]
    conn.close()
    print(f"Database now has: {n_players} players, {n_scores} scores")
    print(f"\nNext step: run 'python generate_ratings.py --all' to update difficulty ratings")


if __name__ == "__main__":
    main()
