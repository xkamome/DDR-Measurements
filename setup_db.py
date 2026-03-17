"""
DDR Measurement System - Database Setup & Data Import
Parses songdata.js (3icecream difficulty tiers) and DDR World score export,
then loads them into a local SQLite database.
"""

import json
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path

DB_PATH = Path(__file__).parent / "ddr.db"

# Index mapping for ratings/tiers arrays in songdata.js
CHART_INDICES = {
    ("SP", "beginner"): 0,
    ("SP", "basic"):    1,
    ("SP", "difficult"): 2,
    ("SP", "expert"):   3,
    ("SP", "challenge"): 4,
    ("DP", "basic"):    5,
    ("DP", "difficult"): 6,
    ("DP", "expert"):   7,
    ("DP", "challenge"): 8,
}

RANK_ORDER = {
    "S_AAA": 10, "S_AA_P": 9, "S_AA": 8, "S_AA_M": 7,
    "S_A_P": 6,  "S_A": 5,   "S_A_M": 4, "S_B_P": 3,
    "S_E": 2,    "S_NONE": 1, "S_NODISP": 0,
}


# ── Schema ─────────────────────────────────────────────────────────────────

SCHEMA = """
CREATE TABLE IF NOT EXISTS songs (
    song_id     TEXT PRIMARY KEY,
    song_name   TEXT NOT NULL,
    version_num INTEGER,
    is_deleted  INTEGER DEFAULT 0,

    -- Official levels (0 = chart doesn't exist)
    sp_beg_level INTEGER, sp_bas_level INTEGER, sp_dif_level INTEGER,
    sp_exp_level INTEGER, sp_cha_level INTEGER,
    dp_bas_level INTEGER, dp_dif_level INTEGER,
    dp_exp_level INTEGER, dp_cha_level INTEGER,

    -- 3icecream within-level tiers (0.0=easiest ~ 1.0=hardest; NULL = no chart)
    sp_beg_tier REAL, sp_bas_tier REAL, sp_dif_tier REAL,
    sp_exp_tier REAL, sp_cha_tier REAL,
    dp_bas_tier REAL, dp_dif_tier REAL,
    dp_exp_tier REAL, dp_cha_tier REAL
);

CREATE TABLE IF NOT EXISTS players (
    player_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    player_name TEXT,
    ddr_code    TEXT UNIQUE,
    flare_sp    TEXT,
    flare_dp    TEXT
);

CREATE TABLE IF NOT EXISTS scores (
    score_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    player_id   INTEGER REFERENCES players(player_id),
    song_id     TEXT,               -- NULL if song not found in songdata
    song_title  TEXT NOT NULL,      -- raw title from export
    mode        TEXT NOT NULL,      -- 'SP' or 'DP'
    difficulty  TEXT NOT NULL,      -- beginner/basic/difficult/expert/challenge
    score       INTEGER,            -- 0-1000000, NULL = not played
    rank        TEXT,
    clear_kind  TEXT,
    flare_skill INTEGER,
    flare_rank  TEXT,
    -- Derived (denormalised for easy querying)
    level       INTEGER,            -- official level from songdata
    tier        REAL,               -- 3icecream tier from songdata
    abs_diff    REAL,               -- level + tier  (absolute difficulty)
    is_aaa      INTEGER,            -- 1 if score >= 999000
    is_pass     INTEGER             -- 1 if actually cleared
);

CREATE INDEX IF NOT EXISTS idx_scores_player  ON scores(player_id);
CREATE INDEX IF NOT EXISTS idx_scores_song    ON scores(song_id);
CREATE INDEX IF NOT EXISTS idx_scores_mode    ON scores(mode, difficulty);

-- IRT computed results
CREATE TABLE IF NOT EXISTS computed_difficulties (
    song_id         TEXT NOT NULL,
    mode            TEXT NOT NULL,
    difficulty      TEXT NOT NULL,
    level           INTEGER,
    song_name       TEXT,
    seed_difficulty REAL,
    d_aaa           REAL,
    se_aaa          REAL,
    d_pass          REAL,
    se_pass         REAL,
    d_score         REAL,
    se_score        REAL,
    confidence      REAL,
    n_observations  INTEGER,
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


# ── Parsers ────────────────────────────────────────────────────────────────

def load_songdata(path: Path) -> list[dict]:
    content = path.read_text(encoding="utf-8")
    start = content.index("[")
    depth = 0
    for i, c in enumerate(content[start:], start):
        if c == "[":
            depth += 1
        elif c == "]":
            depth -= 1
            if depth == 0:
                end = i
                break
    return json.loads(content[start : end + 1])


def load_score_export(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _normalize(name: str) -> str:
    """Aggressively normalize for fuzzy matching."""
    name = unicodedata.normalize("NFKC", name)
    # Remove zero-width characters
    name = re.sub(r"[\u200b\u200c\u200d\ufeff]", "", name)
    # Fullwidth space → ascii space, then collapse all whitespace
    name = name.replace("\u3000", " ")
    name = re.sub(r"\s+", "", name).lower()
    # Normalize quotes and apostrophes
    name = name.replace("\u2018", "'").replace("\u2019", "'")  # smart single quotes
    name = name.replace("\u201c", '"').replace("\u201d", '"')  # smart double quotes
    name = name.replace("\u2026", "...")  # ellipsis
    # Katakana → Hiragana (offset 0x60: ア=30A2 → あ=3042)
    chars = []
    for c in name:
        cp = ord(c)
        if 0x30A1 <= cp <= 0x30F6:  # katakana ァ-ヶ
            chars.append(chr(cp - 0x60))
        else:
            chars.append(c)
    name = "".join(chars)
    # Strip diacritics for Latin chars (ā→a, ã→a, etc.)
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if unicodedata.category(c) != "Mn")
    return name


def build_name_index(songs: list[dict]) -> dict[str, dict]:
    """Return dict mapping every known name variant → song record.
    Uses both exact and NFKC-normalized matching."""
    idx: dict[str, dict] = {}
    norm_idx: dict[str, dict] = {}
    for s in songs:
        for key in ("song_name", "alternate_name", "romanized_name", "searchable_name"):
            name = s.get(key)
            if name:
                idx[name] = s
                norm_idx[_normalize(name)] = s
    return idx, norm_idx


# ── Import helpers ─────────────────────────────────────────────────────────

def tier_val(song: dict, mode: str, diff: str) -> tuple[int | None, float | None]:
    """Return (level, tier) for a given chart, or (None, None) if no chart.
    tier >= 1.0 means 3icecream couldn't rate it; default to 0.333 (mid-range)."""
    idx = CHART_INDICES.get((mode, diff))
    if idx is None:
        return None, None
    level = song["ratings"][idx]
    tier  = song["tiers"][idx]
    if level == 0:
        return None, None
    if tier >= 1.0:
        tier = 0.333
    return level, tier


def is_pass_clear(clear_kind: str) -> int:
    return int(clear_kind in {"CLEAR", "GOOD", "GREAT", "MARV", "PERF", "LI4CLEAR"})


# ── Main import ────────────────────────────────────────────────────────────

def import_songs(conn: sqlite3.Connection, songs: list[dict]) -> None:
    rows = []
    col_order = ["sp_beg", "sp_bas", "sp_dif", "sp_exp", "sp_cha",
                 "dp_bas", "dp_dif", "dp_exp", "dp_cha"]
    modes_diffs = [("SP","beginner"),("SP","basic"),("SP","difficult"),("SP","expert"),("SP","challenge"),
                   ("DP","basic"),("DP","difficult"),("DP","expert"),("DP","challenge")]

    for s in songs:
        levels = [s["ratings"][i] if s["ratings"][i] != 0 else None for i in range(9)]
        tiers  = [s["tiers"][i]   if s["ratings"][i] != 0 else None for i in range(9)]
        rows.append((
            s["song_id"], s["song_name"], s.get("version_num"), int(s.get("deleted", 0)),
            *levels, *tiers
        ))

    conn.executemany("""
        INSERT OR REPLACE INTO songs VALUES (?,?,?,?,
            ?,?,?,?,?,?,?,?,?,
            ?,?,?,?,?,?,?,?,?)
    """, rows)
    print(f"  Imported {len(rows)} songs.")


def import_player(conn: sqlite3.Connection, export: dict) -> int:
    profile = export["profile"]
    flare   = export["status"]["flareGrade"]
    conn.execute("""
        INSERT OR IGNORE INTO players(player_name, ddr_code, flare_sp, flare_dp)
        VALUES (?,?,?,?)
    """, (profile["playerName"], profile["ddrCode"], flare["sp"], flare["dp"]))
    conn.execute("""
        UPDATE players SET player_name=?, flare_sp=?, flare_dp=?
        WHERE ddr_code=?
    """, (profile["playerName"], flare["sp"], flare["dp"], profile["ddrCode"]))
    row = conn.execute("SELECT player_id FROM players WHERE ddr_code=?",
                       (profile["ddrCode"],)).fetchone()
    return row[0]


def import_scores(conn: sqlite3.Connection, export: dict,
                  name_idx: tuple[dict, dict], player_id: int) -> None:
    exact_idx, norm_idx = name_idx
    rows = []
    unmatched_titles: set[str] = set()
    fuzzy_matched = 0

    for mode in ("SP", "DP"):
        song_list = export["musicData"][mode.lower()]

        for song_entry in song_list:
            title = song_entry["songTitle"]
            # Try exact match first, then NFKC-normalized fallback
            songdata = exact_idx.get(title)
            if songdata is None:
                songdata = norm_idx.get(_normalize(title))
                if songdata is not None:
                    fuzzy_matched += 1
            song_id = songdata["song_id"] if songdata else None
            if songdata is None:
                unmatched_titles.add(title)

            diffs: dict = song_entry.get("difficulties", {})
            for diff_name, chart in diffs.items():
                if chart is None:
                    continue
                raw_score  = chart.get("score")
                rank       = chart.get("rank", "S_NODISP")
                clear_kind = chart.get("clearKind", "NODISP")

                # Skip charts never played
                if rank in ("S_NODISP", "S_NONE") and raw_score is None:
                    continue

                level, tier = (tier_val(songdata, mode, diff_name)
                               if songdata else (None, None))
                abs_diff = (level + tier) if (level and tier is not None) else None
                is_aaa   = int(raw_score >= 999000) if raw_score is not None else None
                is_pass  = is_pass_clear(clear_kind)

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
    print(f"  Imported {len(rows)} score records ({played} with actual score).")
    if fuzzy_matched:
        print(f"  Fuzzy-matched {fuzzy_matched} songs via NFKC normalization.")
    if unmatched_titles:
        print(f"  Warning: {len(unmatched_titles)} song titles still not found in songdata.")
        for t in sorted(unmatched_titles):
            print(f"    - {t}")


# ── Entry point ────────────────────────────────────────────────────────────

def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    base = Path(__file__).parent

    # Find files
    songdata_path = base / "songdata.js"
    score_paths = sorted(base.glob("ddrworld-export-*.json"))
    if not score_paths:
        print("ERROR: No ddrworld-export-*.json found.")
        sys.exit(1)
    score_path = score_paths[-1]  # use most recent

    print(f"Loading songdata from: {songdata_path.name}")
    songs = load_songdata(songdata_path)
    exact_idx, norm_idx = build_name_index(songs)
    name_idx = (exact_idx, norm_idx)
    print(f"  {len(songs)} songs, {len(exact_idx)} exact + {len(norm_idx)} normalized variants.")

    print(f"Loading scores from:   {score_path.name}")
    export = load_score_export(score_path)

    print(f"Setting up database:   {DB_PATH.name}")
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)

    print("Importing songs...")
    import_songs(conn, songs)

    print("Importing player...")
    player_id = import_player(conn, export)
    print(f"  Player ID={player_id}: {export['profile']['playerName']} "
          f"({export['profile']['ddrCode']})")

    print("Importing scores...")
    import_scores(conn, export, name_idx, player_id)

    conn.commit()
    conn.close()
    print("\nDone. Database ready at:", DB_PATH)


if __name__ == "__main__":
    main()
