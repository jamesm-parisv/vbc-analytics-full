"""
Fetch BMAB ratings and create/update data/processed/bmab_players.csv.

Usage from the project root:
    python scripts/update_bmab_players.py

Notes:
- The script relies on the public BMAB ratings table: https://bgmastersab.com/ratings
- It uses exact + fuzzy matching against player_overall.csv.
- Always review the output, especially rows where ManualValidated is False or MatchConfidence is below 0.92.
"""

from __future__ import annotations

from pathlib import Path
import difflib
import io
import urllib.request
import re
import unicodedata

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
BMAB_URL = "https://bgmastersab.com/ratings"


def normalize_name(name: str) -> str:
    if pd.isna(name):
        return ""
    text = str(name).strip().lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_number(value):
    if pd.isna(value):
        return pd.NA
    text = str(value).replace(",", "").strip()
    text = re.sub(r"[^0-9.\-]+", "", text)
    return pd.to_numeric(text, errors="coerce")


def main() -> None:
    players = pd.read_csv(DATA_DIR / "player_overall.csv")
    player_names = sorted(players["PlayerName"].dropna().unique())

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,fr;q=0.8",
    }
    request = urllib.request.Request(BMAB_URL, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        html_text = response.read().decode("utf-8", errors="replace")

    tables = pd.read_html(io.StringIO(html_text))
    if not tables:
        raise RuntimeError("No table found on BMAB ratings page.")

    ratings = max(tables, key=len).copy()
    ratings.columns = [str(c).strip() for c in ratings.columns]

    # Try to normalize expected BMAB column names.
    rename = {}
    for col in ratings.columns:
        c = col.lower()
        if c == "name" or c.endswith(" name"):
            rename[col] = "BMABName"
        elif "bmab no" in c or "bmab no." in c:
            rename[col] = "BMABNo"
        elif "title" in c:
            rename[col] = "BMABTitle"
        elif "country" in c:
            rename[col] = "BMABCountry"
        elif "last 300" in c and "pr" in c:
            rename[col] = "BMABLast300PR"
        elif "bmab exp" in c:
            rename[col] = "BMABExperiencePoints"
        elif c == "rating":
            rename[col] = "BMABRating"
        elif c == "experience":
            rename[col] = "BMABExperience"
    ratings = ratings.rename(columns=rename)

    if "BMABName" not in ratings.columns:
        raise RuntimeError(f"Could not identify BMAB name column. Columns found: {list(ratings.columns)}")

    ratings["NameNorm"] = ratings["BMABName"].map(normalize_name)
    by_norm = ratings.drop_duplicates("NameNorm").set_index("NameNorm", drop=False)

    bmab_rows = []
    bmab_norms = ratings["NameNorm"].dropna().tolist()
    for player in player_names:
        norm = normalize_name(player)
        matched = False
        confidence = 0.0
        row = None

        if norm in by_norm.index:
            row = by_norm.loc[norm]
            matched = True
            confidence = 1.0
        else:
            best = difflib.get_close_matches(norm, bmab_norms, n=1, cutoff=0.88)
            if best:
                row = by_norm.loc[best[0]]
                matched = True
                confidence = difflib.SequenceMatcher(None, norm, best[0]).ratio()

        out = {
            "PlayerName": player,
            "BMABName": row.get("BMABName", "") if matched else "",
            "BMABNo": row.get("BMABNo", "") if matched else "",
            "BMABTitle": row.get("BMABTitle", "") if matched else "",
            "BMABCountry": row.get("BMABCountry", "") if matched else "",
            "BMABLast300PR": clean_number(row.get("BMABLast300PR", pd.NA)) if matched else pd.NA,
            "BMABExperiencePoints": clean_number(row.get("BMABExperiencePoints", pd.NA)) if matched else pd.NA,
            "BMABRating": clean_number(row.get("BMABRating", pd.NA)) if matched else pd.NA,
            "BMABExperience": clean_number(row.get("BMABExperience", pd.NA)) if matched else pd.NA,
            "BMABLastMatch": row.get("Last BMAB match", "") if matched else "",
            "BMABMatched": bool(matched),
            "MatchConfidence": confidence if matched else pd.NA,
            "ManualValidated": confidence >= 0.98 if matched else False,
            "BMABSourceURL": BMAB_URL if matched else "",
        }
        bmab_rows.append(out)

    out_df = pd.DataFrame(bmab_rows)
    out_df.to_csv(DATA_DIR / "bmab_players.csv", index=False)
    print(f"Wrote {DATA_DIR / 'bmab_players.csv'}")
    print(out_df["BMABMatched"].value_counts(dropna=False))


if __name__ == "__main__":
    main()
