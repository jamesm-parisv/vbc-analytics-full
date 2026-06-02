from __future__ import annotations

from pathlib import Path
from typing import Iterable
import html
import json
import io
import difflib
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy import stats
import statsmodels.api as sm



APP_TITLE = "VBC Analytics"
APP_VERSION = "full_v16b_bmab_403_fix"
DATA_DIR = Path(__file__).parent / "data" / "processed"

PR_BINS = [0, 4.5, 6.5, 8.5, 10.5, 13, np.inf]
PR_LABELS = ["< 4.5", "4.5–6.5", "6.5–8.5", "8.5–10.5", "10.5–13", "13+"]
PR_CATEGORY_ORDER = PR_LABELS
DECISION_BINS = [0, 75, 100, 125, 150, 175, 200, 250, np.inf]
DECISION_LABELS = ["< 75", "75–100", "100–125", "125–150", "150–175", "175–200", "200–250", "250+"]
PR_DIFF_BINS = [0, 1, 2, 3, 5, 8, 12, np.inf]
PR_DIFF_LABELS = ["0–1", "1–2", "2–3", "3–5", "5–8", "8–12", "12+"]
PARIS_LATITUDE = 48.8566
PARIS_LONGITUDE = 2.3522


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🎲",
    layout="wide",
    initial_sidebar_state="expanded",
)


CUSTOM_CSS = """
<style>
    .block-container {padding-top: 1.2rem; padding-bottom: 2rem;}
    div[data-testid="stMetricValue"] {font-size: 1.75rem;}
    .small-note {color: #666; font-size: 0.9rem;}
    .vbc-hero {
        padding: 1.6rem 1.8rem;
        border-radius: 1.4rem;
        background: linear-gradient(135deg, #101828 0%, #26344d 52%, #5b3f8c 100%);
        color: white;
        margin-bottom: 1.2rem;
        box-shadow: 0 18px 45px rgba(16, 24, 40, 0.22);
    }
    .vbc-eyebrow {
        text-transform: uppercase;
        letter-spacing: 0.14em;
        font-size: 0.78rem;
        opacity: 0.78;
        margin-bottom: 0.4rem;
    }
    .vbc-title {
        font-size: clamp(2.0rem, 5vw, 3.4rem);
        font-weight: 800;
        line-height: 1.0;
        margin-bottom: 0.55rem;
    }
    .vbc-subtitle {
        max-width: 850px;
        font-size: 1.05rem;
        line-height: 1.55;
        opacity: 0.92;
    }
    .vbc-badges {margin-top: 1rem; display: flex; flex-wrap: wrap; gap: 0.55rem;}
    .vbc-badge {
        border: 1px solid rgba(255,255,255,0.28);
        background: rgba(255,255,255,0.12);
        border-radius: 999px;
        padding: 0.32rem 0.68rem;
        font-size: 0.86rem;
    }

    .vbc-cover {
        padding: 1.8rem 2rem;
        border: 1px solid rgba(16, 24, 40, 0.12);
        border-radius: 1.3rem;
        background: linear-gradient(180deg, rgba(255,255,255,0.98) 0%, rgba(245,247,251,0.98) 100%);
        box-shadow: 0 12px 32px rgba(16, 24, 40, 0.08);
        margin-bottom: 1.2rem;
    }
    .vbc-report-title {
        font-size: clamp(2.2rem, 5vw, 4rem);
        line-height: 1.02;
        font-weight: 850;
        margin-bottom: 0.7rem;
        color: #101828;
    }
    .vbc-report-subtitle {
        font-size: 1.15rem;
        line-height: 1.55;
        color: #475467;
        max-width: 900px;
    }
    .vbc-report-meta {
        margin-top: 1.25rem;
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
    }
    .vbc-report-pill {
        border-radius: 999px;
        padding: 0.45rem 0.85rem;
        background: #eef2ff;
        color: #24366f;
        font-size: 0.92rem;
        font-weight: 650;
    }
    .vbc-small-metric {
        border: 1px solid rgba(49, 61, 90, 0.16);
        border-radius: 0.75rem;
        padding: 0.65rem 0.75rem;
        min-height: 94px;
        background: rgba(255,255,255,0.72);
    }
    .vbc-small-metric-label {
        color: #667085;
        font-size: 0.86rem;
        margin-bottom: 0.28rem;
    }
    .vbc-small-metric-value {
        color: #101828;
        font-size: 1.02rem;
        line-height: 1.22;
        font-weight: 700;
        word-break: break-word;
    }
    .vbc-insight-card {
        border: 1px solid rgba(16, 24, 40, 0.10);
        border-radius: 1rem;
        padding: 1rem 1.1rem;
        background: rgba(255,255,255,0.78);
        margin-bottom: 0.8rem;
    }
    .vbc-insight-card h4 {
        margin: 0 0 0.35rem 0;
        color: #101828;
    }
    .vbc-insight-card p {
        margin: 0;
        color: #344054;
        line-height: 1.55;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def load_csv(filename: str) -> pd.DataFrame:
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing data file: {path}")
    df = pd.read_csv(path)
    if "TournamentDate" in df.columns:
        df["TournamentDate"] = pd.to_datetime(df["TournamentDate"], errors="coerce")
    return df


def build_default_venues(matches: pd.DataFrame) -> pd.DataFrame:
    if matches.empty or "TournamentDate" not in matches.columns:
        return pd.DataFrame(columns=["TournamentDate", "TournamentFile", "Venue", "City", "VenueGroup", "VenueType", "VenuePeriod"])
    tournaments = matches[["TournamentDate", "TournamentFile"]].drop_duplicates().sort_values("TournamentDate").copy()
    rows: list[dict[str, object]] = []
    for _, row in tournaments.iterrows():
        date = pd.Timestamp(row["TournamentDate"])
        date_iso = date.date().isoformat()
        if date_iso == "2025-02-09":
            venue = "Café Chérie"
            city = "Boulogne-Billancourt"
            venue_group = "Cafés"
            venue_type = "Café"
            period = "Exception février 2025"
        elif date_iso >= "2025-04-27":
            venue = "Galerie Loubat"
            city = "Sèvres"
            venue_group = "Galerie Loubat"
            venue_type = "Espace municipal"
            period = "Depuis avril 2025"
        else:
            venue = "Brasserie L'Esmeralda"
            city = "Paris 16e"
            venue_group = "Cafés"
            venue_type = "Café / brasserie"
            period = "Début → 09 mars 2025"
        rows.append(
            {
                "TournamentDate": date,
                "TournamentFile": row["TournamentFile"],
                "Venue": venue,
                "City": city,
                "VenueGroup": venue_group,
                "VenueType": venue_type,
                "VenuePeriod": period,
            }
        )
    return pd.DataFrame(rows)


def venue_group_from_date(date: pd.Timestamp) -> str:
    if pd.isna(date):
        return "Inconnu"
    return "Galerie Loubat" if pd.Timestamp(date).date().isoformat() >= "2025-04-27" else "Cafés"


def enrich_with_venues(df: pd.DataFrame, venues: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if out.empty:
        return out
    join_cols = ["TournamentDate"]
    venue_cols = ["TournamentDate", "Venue", "City", "VenueGroup", "VenueType", "VenuePeriod"]
    if "TournamentFile" in out.columns and "TournamentFile" in venues.columns:
        join_cols = ["TournamentDate", "TournamentFile"]
        venue_cols = ["TournamentDate", "TournamentFile", "Venue", "City", "VenueGroup", "VenueType", "VenuePeriod"]
    available_cols = [c for c in venue_cols if c in venues.columns]
    out = out.merge(venues[available_cols].drop_duplicates(), on=join_cols, how="left")
    if "VenueGroup" not in out.columns:
        out["VenueGroup"] = out["TournamentDate"].apply(venue_group_from_date)
    else:
        out["VenueGroup"] = out["VenueGroup"].fillna(out["TournamentDate"].apply(venue_group_from_date))
    if "Venue" not in out.columns:
        out["Venue"] = out["VenueGroup"]
    else:
        out["Venue"] = out["Venue"].fillna(out["VenueGroup"])
    return out



@st.cache_data(show_spinner=False)
def load_data() -> dict[str, pd.DataFrame]:
    matches = load_csv("matches.csv")
    venues_path = DATA_DIR / "tournament_venues.csv"
    venues = load_csv("tournament_venues.csv") if venues_path.exists() else build_default_venues(matches)
    pairs = load_csv("match_pairs.csv")
    tournaments = load_csv("tournament_summary.csv")

    matches = enrich_with_venues(matches, venues)
    pairs = enrich_with_venues(pairs, venues)
    tournaments = enrich_with_venues(tournaments, venues)

    data = {
        "matches": matches,
        "pairs": pairs,
        "tournaments": tournaments,
        "players": load_csv("player_overall.csv"),
        "player_tournament": load_csv("player_tournament.csv"),
        "pair_quality": load_csv("pair_quality_checks.csv"),
        "numeric_issues": load_csv("numeric_issues.csv"),
        "unmatched_names": load_csv("unmatched_names.csv"),
        "aliases": load_csv("player_aliases.csv"),
        "venues": venues,
        "bmab": load_csv("bmab_players.csv") if (DATA_DIR / "bmab_players.csv").exists() else pd.DataFrame(),
    }
    return data


def pct(x: float | int | None) -> str:
    if x is None or pd.isna(x):
        return "—"
    return f"{x:.1%}"


def num(x: float | int | None, decimals: int = 0) -> str:
    if x is None or pd.isna(x):
        return "—"
    if decimals == 0:
        return f"{x:,.0f}"
    return f"{x:,.{decimals}f}"


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


COLUMN_LABELS_FR = {
    "BMABTitle": "Titre BMAB",
    "BMABLast300PR": "Last 300 PR BMAB",
    "BMABExperiencePoints": "Exp. BMAB",
    "BMABRating": "Rating BMAB",
    "RecentPR": "PR récent",
    "RecentDelta": "Forme récente",
    "PRStd": "Écart-type PR",
    "FatigueDelta": "Delta fatigue",
    "VenueDelta": "Delta lieu",
    "AdjustedPR": "PR ajusté",
    "ExpectedWinRate": "Taux attendu",
    "WinsAboveExpected": "Victoires vs attendu",
    "Venue": "Lieu",
    "VenueGroup": "Groupe de lieu",
    "VenueType": "Type de lieu",
    "City": "Ville",
    "VenuePeriod": "Période de lieu",
    "TournamentDate": "Date du tournoi",
    "TournamentFile": "Fichier tournoi",
    "TournamentLabel": "Tournoi",
    "Round": "Ronde",
    "MatchID": "ID match",
    "PlayerName": "Joueur",
    "PlayerCode": "Code joueur",
    "OpponentName": "Adversaire",
    "PlayerA": "Joueur A",
    "PlayerB": "Joueur B",
    "PlayerA_PR": "PR joueur A",
    "PlayerB_PR": "PR joueur B",
    "PlayerA_Decisions": "Décisions joueur A",
    "PlayerB_Decisions": "Décisions joueur B",
    "WinnerName": "Vainqueur",
    "PR": "PR",
    "PR_Raw": "PR brut",
    "AvgPR": "PR moyen",
    "AveragePR": "PR moyen",
    "MedianPR": "PR médian",
    "PRCategory": "Catégorie PR",
    "AvgPRCategory": "Catégorie PR moyen",
    "OverallPRCategory": "Catégorie globale PR",
    "OverallAvgPR": "PR moyen global",
    "PRDiffCategory": "Catégorie d'écart PR",
    "PR_Difference_Abs": "Écart absolu de PR",
    "AvgPRDiff": "Écart PR moyen",
    "Decisions": "Décisions",
    "DecisionCategory": "Tranche de décisions",
    "AvgDecisions": "Décisions moyennes",
    "AvgDecisionsPair": "Décisions moyennes du match",
    "TotalDecisions": "Décisions totales",
    "Equity": "Équité",
    "Victory": "Victoire",
    "Victories": "Victoires",
    "Wins": "Victoires",
    "WinRate": "Taux de victoire",
    "Matches": "Matchs",
    "MatchesPlayed": "Matchs joués",
    "PlayerRows": "Lignes joueur-ronde",
    "PlayerRounds": "Joueur-rondes",
    "PlayerRoundRows": "Lignes joueur-ronde",
    "Players": "Joueurs",
    "TournamentsPlayed": "Tournois joués",
    "PairMatches": "Matchs reconstruits",
    "RecordedVictories": "Victoires enregistrées",
    "BetterPR": "Meilleur PR",
    "BetterPRCount": "Nombre de meilleurs PR",
    "BetterPRRate": "Taux de meilleur PR",
    "BetterPRWon": "Le meilleur PR a gagné",
    "BetterPRWinRate": "Taux de victoire du meilleur PR",
    "QualityStatus": "Statut qualité",
    "PRUnder65": "PR moyen < 6.5",
    "WinRateOver60": "Taux de victoire > 60 %",
    "Both": "Les deux critères",
    "PRUnder65Players": "Joueurs avec PR < 6.5",
    "WinRateOver60Players": "Joueurs avec taux de victoire > 60 %",
    "BothPlayers": "Joueurs avec les deux critères",
    "SharePRUnder65": "Part des joueurs avec PR < 6.5",
    "ShareWinRateOver60": "Part des joueurs avec taux de victoire > 60 %",
    "PValue": "p-valeur",
    "Correlation": "Corrélation r",
    "N": "n",
    "VariableX": "Variable X",
    "VariableY": "Variable Y",
    "Interpretation": "Interprétation",
    "Coefficient": "Coefficient",
    "StdErr": "Erreur standard",
    "TValue": "t",
    "ZValue": "z",
    "OddsRatio": "Odds ratio",
    "CILow": "IC 95 % bas",
    "CIHigh": "IC 95 % haut",
    "ModelTerm": "Terme du modèle",
    "AdjR2": "R² ajusté",
    "PseudoR2": "Pseudo R²",
    "Rivalry": "Rivalité",
    "Player1": "Joueur 1",
    "Player2": "Joueur 2",
    "Player1Wins": "Victoires joueur 1",
    "Player2Wins": "Victoires joueur 2",
    "Player1WinRate": "Taux de victoire joueur 1",
    "Player1AvgPR": "PR moyen joueur 1",
    "Player2AvgPR": "PR moyen joueur 2",
    "FirstDate": "Première rencontre",
    "LastDate": "Dernière rencontre",
    "BalanceScore": "Équilibre de la rivalité",
    "TemperatureMeanC": "Température moyenne Paris (°C)",
    "TemperatureMaxC": "Température max Paris (°C)",
    "TemperatureMinC": "Température min Paris (°C)",
    "Date": "Date",
    "PlayerPRCategory": "Catégorie PR du joueur",
    "OpponentPRCategory": "Catégorie PR de l'adversaire",
    "DeltaVsCategoryAverage": "Variation vs moyenne de la catégorie",
    "CategoryBaselinePR": "PR moyen habituel de la catégorie",
}



def labels_fr(extra: dict[str, str] | None = None) -> dict[str, str]:
    labels = COLUMN_LABELS_FR.copy()
    if extra:
        labels.update(extra)
    return labels


def display_for_ui(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with French column labels and a few translated values for on-screen tables."""
    out = df.copy()
    if "QualityStatus" in out.columns:
        out["QualityStatus"] = out["QualityStatus"].replace({"Review": "À revoir", "OK": "OK"})
    return out.rename(columns=COLUMN_LABELS_FR)


def date_filter(df: pd.DataFrame, date_range: tuple[pd.Timestamp, pd.Timestamp]) -> pd.Series:
    start, end = date_range
    return (df["TournamentDate"] >= start) & (df["TournamentDate"] <= end)


def filter_matches(
    matches: pd.DataFrame,
    tournaments: Iterable[str],
    players: Iterable[str],
    rounds: Iterable[int],
    date_range: tuple[pd.Timestamp, pd.Timestamp],
    venues: Iterable[str] = (),
    venue_groups: Iterable[str] = (),
) -> pd.DataFrame:
    out = matches.copy()
    out = out[date_filter(out, date_range)]
    if tournaments:
        out = out[out["TournamentFile"].isin(tournaments)]
    if venues and "Venue" in out.columns:
        out = out[out["Venue"].isin(venues)]
    if venue_groups and "VenueGroup" in out.columns:
        out = out[out["VenueGroup"].isin(venue_groups)]
    if rounds:
        out = out[out["Round"].isin(rounds)]
    if players:
        out = out[out["PlayerName"].isin(players)]
    return out


def filter_pairs(
    pairs: pd.DataFrame,
    tournaments: Iterable[str],
    players: Iterable[str],
    rounds: Iterable[int],
    date_range: tuple[pd.Timestamp, pd.Timestamp],
    include_review: bool,
    venues: Iterable[str] = (),
    venue_groups: Iterable[str] = (),
) -> pd.DataFrame:
    out = pairs.copy()
    out = out[date_filter(out, date_range)]
    if tournaments:
        out = out[out["TournamentFile"].isin(tournaments)]
    if venues and "Venue" in out.columns:
        out = out[out["Venue"].isin(venues)]
    if venue_groups and "VenueGroup" in out.columns:
        out = out[out["VenueGroup"].isin(venue_groups)]
    if rounds:
        out = out[out["Round"].isin(rounds)]
    if players:
        out = out[out["PlayerA"].isin(players) | out["PlayerB"].isin(players)]
    if not include_review and "QualityStatus" in out.columns:
        out = out[out["QualityStatus"].eq("OK")]
    return out


def safe_plotly_chart(fig, key: str) -> None:
    fig.update_layout(margin=dict(l=10, r=10, t=45, b=10), height=390)
    st.plotly_chart(fig, use_container_width=True, key=key)


def build_player_stats(matches: pd.DataFrame) -> pd.DataFrame:
    if matches.empty:
        return pd.DataFrame()
    stats = (
        matches.groupby("PlayerName", dropna=False)
        .agg(
            PlayerCode=("PlayerCode", "first"),
            TournamentsPlayed=("TournamentDate", "nunique"),
            MatchesPlayed=("MatchID", "count"),
            Wins=("Victory", "sum"),
            AvgPR=("PR", "mean"),
            BetterPRCount=("BetterPR", "sum"),
            TotalDecisions=("Decisions", "sum"),
        )
        .reset_index()
    )
    stats["WinRate"] = stats["Wins"] / stats["MatchesPlayed"]
    stats["BetterPRRate"] = stats["BetterPRCount"] / stats["MatchesPlayed"]
    return stats.sort_values(["AvgPR", "MatchesPlayed"], ascending=[True, False])


def build_tournament_stats(matches: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    if matches.empty:
        return pd.DataFrame()
    t = (
        matches.groupby(["TournamentDate", "TournamentFile"], as_index=False)
        .agg(
            Players=("PlayerName", "nunique"),
            PlayerRoundRows=("MatchID", "count"),
            AveragePR=("PR", "mean"),
            TotalDecisions=("Decisions", "sum"),
            RecordedVictories=("Victory", "sum"),
        )
    )
    if not pairs.empty:
        p = pairs.groupby(["TournamentDate", "TournamentFile"], as_index=False).agg(
            PairMatches=("MatchID", "count"),
            BetterPRWinRate=("BetterPRWon", "mean"),
        )
        t = t.merge(p, how="left", on=["TournamentDate", "TournamentFile"])
    else:
        t["PairMatches"] = 0
        t["BetterPRWinRate"] = np.nan
    t["TournamentLabel"] = t["TournamentDate"].dt.strftime("%Y-%m-%d")
    return t.sort_values("TournamentDate")




def add_pr_category(df: pd.DataFrame, source_col: str = "PR", target_col: str = "PRCategory") -> pd.DataFrame:
    out = df.copy()
    out[target_col] = pd.cut(
        out[source_col],
        bins=PR_BINS,
        labels=PR_LABELS,
        right=False,
        include_lowest=True,
    )
    return out


def add_decision_category(df: pd.DataFrame, source_col: str = "Decisions", target_col: str = "DecisionCategory") -> pd.DataFrame:
    out = df.copy()
    out[target_col] = pd.cut(
        out[source_col],
        bins=DECISION_BINS,
        labels=DECISION_LABELS,
        right=False,
        include_lowest=True,
    )
    return out


def build_player_tournament_stats(matches: pd.DataFrame) -> pd.DataFrame:
    if matches.empty:
        return pd.DataFrame()
    stats = (
        matches.groupby(["TournamentDate", "TournamentFile", "PlayerName"], as_index=False)
        .agg(
            MatchesPlayed=("MatchID", "count"),
            Wins=("Victory", "sum"),
            AvgPR=("PR", "mean"),
            TotalDecisions=("Decisions", "sum"),
            AvgDecisions=("Decisions", "mean"),
            BetterPRRate=("BetterPR", "mean"),
        )
        .sort_values(["TournamentDate", "PlayerName"])
    )
    stats["WinRate"] = stats["Wins"] / stats["MatchesPlayed"]
    stats["TournamentLabel"] = stats["TournamentDate"].dt.strftime("%Y-%m-%d")
    stats = add_pr_category(stats, "AvgPR", "AvgPRCategory")
    return stats


def corr_value(df: pd.DataFrame, x: str, y: str) -> float:
    clean = df[[x, y]].dropna()
    if len(clean) < 2 or clean[x].nunique() < 2 or clean[y].nunique() < 2:
        return np.nan
    return float(clean[x].corr(clean[y]))


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def load_paris_weather(start_date: str, end_date: str) -> pd.DataFrame:
    """Fetch daily historical temperature for Paris from Open-Meteo.

    The function is cached for 24 hours so the app does not call the API repeatedly
    when filters change. It returns one row per calendar day.
    """
    params = urllib.parse.urlencode(
        {
            "latitude": PARIS_LATITUDE,
            "longitude": PARIS_LONGITUDE,
            "start_date": start_date,
            "end_date": end_date,
            "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min",
            "timezone": "Europe/Paris",
        }
    )
    url = f"https://archive-api.open-meteo.com/v1/archive?{params}"
    with urllib.request.urlopen(url, timeout=20) as response:
        payload = json.loads(response.read().decode("utf-8"))

    daily = payload.get("daily", {})
    if not daily or "time" not in daily:
        raise ValueError("Réponse météo Open-Meteo inattendue.")

    weather = pd.DataFrame(
        {
            "Date": pd.to_datetime(daily["time"], errors="coerce"),
            "TemperatureMeanC": daily.get("temperature_2m_mean", []),
            "TemperatureMaxC": daily.get("temperature_2m_max", []),
            "TemperatureMinC": daily.get("temperature_2m_min", []),
        }
    )
    return weather.dropna(subset=["Date"])


def add_regression_line(fig, df: pd.DataFrame, x: str, y: str, name: str = "Tendance linéaire") -> None:
    clean = df[[x, y]].dropna()
    if len(clean) < 2 or clean[x].nunique() < 2:
        return
    slope, intercept = np.polyfit(clean[x], clean[y], 1)
    xs = np.linspace(clean[x].min(), clean[x].max(), 50)
    ys = slope * xs + intercept
    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="lines",
            name=name,
            hovertemplate=f"{name}<br>{x}: %{{x:.1f}}<br>{y}: %{{y:.2f}}<extra></extra>",
        )
    )




def format_p_value(p: float | None) -> str:
    if p is None or pd.isna(p):
        return "—"
    if p < 0.001:
        return "< 0.001"
    return f"{p:.3f}"


def significance_label(p: float | None) -> str:
    if p is None or pd.isna(p):
        return "non calculable"
    if p < 0.001:
        return "très significatif"
    if p < 0.01:
        return "significatif (< 1 %)"
    if p < 0.05:
        return "significatif (< 5 %)"
    if p < 0.10:
        return "indicatif (< 10 %)"
    return "non significatif"


def interpret_correlation(r: float | None, p: float | None) -> str:
    if r is None or pd.isna(r):
        return "non calculable"
    direction = "positive" if r > 0 else "négative"
    strength = "très faible"
    if abs(r) >= 0.7:
        strength = "forte"
    elif abs(r) >= 0.4:
        strength = "modérée"
    elif abs(r) >= 0.2:
        strength = "faible"
    return f"Relation {direction} {strength}, {significance_label(p)}"


def pearson_test(df: pd.DataFrame, x: str, y: str, label_x: str, label_y: str) -> dict[str, object]:
    clean = df[[x, y]].replace([np.inf, -np.inf], np.nan).dropna()
    clean = clean[pd.to_numeric(clean[x], errors="coerce").notna() & pd.to_numeric(clean[y], errors="coerce").notna()]
    n = len(clean)
    if n < 3 or clean[x].nunique() < 2 or clean[y].nunique() < 2:
        return {
            "VariableX": label_x,
            "VariableY": label_y,
            "N": n,
            "Correlation": np.nan,
            "PValue": np.nan,
            "Interpretation": "Échantillon ou variance insuffisante",
        }
    r, p = stats.pearsonr(clean[x].astype(float), clean[y].astype(float))
    direction = "positive" if r > 0 else "négative"
    strength = "très faible"
    if abs(r) >= 0.7:
        strength = "forte"
    elif abs(r) >= 0.4:
        strength = "modérée"
    elif abs(r) >= 0.2:
        strength = "faible"
    return {
        "VariableX": label_x,
        "VariableY": label_y,
        "N": n,
        "Correlation": r,
        "PValue": p,
        "Interpretation": f"Relation {direction} {strength}, {significance_label(p)}",
    }


def derive_venue_group(date: pd.Timestamp) -> str:
    return venue_group_from_date(date)


def prepare_stats_datasets(matches: pd.DataFrame, pairs: pd.DataFrame, players_reference: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build analysis-ready match and pair tables for statistical tests.

    The model tables keep the current dashboard filters, but add stable player-level
    context from the full player table when available.
    """
    m = matches.copy()
    p = pairs.copy()
    for df in (m, p):
        if "TournamentDate" in df.columns:
            df["VenueGroup"] = df["TournamentDate"].apply(derive_venue_group)
    if not m.empty:
        round_count = m.groupby("TournamentFile")["Round"].max().rename("RoundsPlayed")
        m = m.merge(round_count, on="TournamentFile", how="left")
        if players_reference is not None and not players_reference.empty:
            ref = players_reference[["PlayerName", "AvgPR", "WinRate", "MatchesPlayed"]].rename(
                columns={"AvgPR": "OverallAvgPR", "WinRate": "OverallWinRate", "MatchesPlayed": "OverallMatchesPlayed"}
            )
        else:
            ref = build_player_stats(m)[["PlayerName", "AvgPR", "WinRate", "MatchesPlayed"]].rename(
                columns={"AvgPR": "OverallAvgPR", "WinRate": "OverallWinRate", "MatchesPlayed": "OverallMatchesPlayed"}
            )
        opp_ref = ref.rename(columns={"PlayerName": "OpponentName", "OverallAvgPR": "OpponentOverallAvgPR", "OverallWinRate": "OpponentOverallWinRate", "OverallMatchesPlayed": "OpponentOverallMatchesPlayed"})
        m = m.merge(ref, on="PlayerName", how="left").merge(opp_ref, on="OpponentName", how="left")
        m["VenueGalerie"] = (m["VenueGroup"] == "Galerie Loubat").astype(int)
    if not p.empty:
        if "RoundsPlayed" not in p.columns and not m.empty:
            round_count = m.groupby("TournamentFile")["Round"].max().rename("RoundsPlayed")
            p = p.merge(round_count, on="TournamentFile", how="left")
        p["VenueGalerie"] = (p["VenueGroup"] == "Galerie Loubat").astype(int)
        p["AvgDecisionsPair"] = p[["PlayerA_Decisions", "PlayerB_Decisions"]].mean(axis=1)
        p["BetterPRWonNumeric"] = pd.to_numeric(p["BetterPRWon"], errors="coerce")
        p["PRDiff"] = pd.to_numeric(p["PR_Difference_Abs"], errors="coerce")
    return m, p


def coefficient_table(model, logistic: bool = False) -> pd.DataFrame:
    params = model.params
    conf = model.conf_int()
    rows = []
    for term in params.index:
        row = {
            "ModelTerm": term,
            "Coefficient": params.loc[term],
            "StdErr": model.bse.loc[term],
            "PValue": model.pvalues.loc[term],
            "CILow": conf.loc[term, 0],
            "CIHigh": conf.loc[term, 1],
        }
        if logistic:
            row["OddsRatio"] = float(np.exp(params.loc[term]))
            row["ZValue"] = model.tvalues.loc[term]
        else:
            row["TValue"] = model.tvalues.loc[term]
        rows.append(row)
    return pd.DataFrame(rows)


def fit_ols_pr_model(model_matches: pd.DataFrame):
    cols = ["PR", "Round", "Decisions", "OverallAvgPR", "OpponentOverallAvgPR", "VenueGalerie", "RoundsPlayed"]
    df = model_matches[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(df) < 30:
        return None, df
    predictors = ["Round", "Decisions", "OverallAvgPR", "OpponentOverallAvgPR", "VenueGalerie", "RoundsPlayed"]
    usable = [c for c in predictors if df[c].nunique() > 1]
    if not usable:
        return None, df
    X = sm.add_constant(df[usable].astype(float), has_constant="add")
    y = df["PR"].astype(float)
    try:
        model = sm.OLS(y, X).fit(cov_type="HC3")
        return model, df
    except Exception:
        return None, df


def fit_logit_better_pr_model(model_pairs: pd.DataFrame):
    cols = ["BetterPRWonNumeric", "PRDiff", "AvgDecisionsPair", "VenueGalerie", "RoundsPlayed"]
    df = model_pairs[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(df) < 40 or df["BetterPRWonNumeric"].nunique() < 2:
        return None, df
    predictors = ["PRDiff", "AvgDecisionsPair", "VenueGalerie", "RoundsPlayed"]
    usable = [c for c in predictors if df[c].nunique() > 1]
    if not usable:
        return None, df
    X = sm.add_constant(df[usable].astype(float), has_constant="add")
    y = df["BetterPRWonNumeric"].astype(float)
    try:
        model = sm.Logit(y, X).fit(disp=False, maxiter=200)
        return model, df
    except Exception:
        try:
            model = sm.GLM(y, X, family=sm.families.Binomial()).fit()
            return model, df
        except Exception:
            return None, df



def build_participation_progression(matches: pd.DataFrame, players_reference: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build player-level improvement metrics and sequence curves.

    Positive Improvement means the player's PR improved from first to latest observed tournament.
    Negative slope means improvement per additional tournament.
    """
    if matches.empty or not {"PlayerName", "TournamentDate", "TournamentFile", "PR"}.issubset(matches.columns):
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    player_tournament = (
        matches.dropna(subset=["PlayerName", "TournamentDate", "PR"])
        .groupby(["PlayerName", "TournamentDate", "TournamentFile"], as_index=False)
        .agg(
            AvgPR=("PR", "mean"),
            MatchesPlayed=("MatchID", "count") if "MatchID" in matches.columns else ("PR", "count"),
            Wins=("Victory", "sum") if "Victory" in matches.columns else ("PR", "count"),
            TotalDecisions=("Decisions", "sum") if "Decisions" in matches.columns else ("PR", "count"),
        )
        .sort_values(["PlayerName", "TournamentDate"])
    )
    if player_tournament.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    player_tournament["TournamentNumber"] = player_tournament.groupby("PlayerName").cumcount() + 1

    if players_reference is not None and not players_reference.empty and {"PlayerName", "AvgPR"}.issubset(players_reference.columns):
        ref = players_reference[["PlayerName", "AvgPR", "TournamentsPlayed", "MatchesPlayed"]].rename(
            columns={
                "AvgPR": "OverallAvgPR",
                "TournamentsPlayed": "OverallTournamentsPlayed",
                "MatchesPlayed": "OverallMatchesPlayed",
            }
        )
    else:
        ref = (
            player_tournament.groupby("PlayerName", as_index=False)
            .agg(
                OverallAvgPR=("AvgPR", "mean"),
                OverallTournamentsPlayed=("TournamentFile", "nunique"),
                OverallMatchesPlayed=("MatchesPlayed", "sum"),
            )
        )
    ref["PRCategory"] = pd.cut(ref["OverallAvgPR"], bins=PR_BINS, labels=PR_LABELS, right=False, include_lowest=True)
    player_tournament = player_tournament.merge(ref, on="PlayerName", how="left")
    player_tournament["PRCategory"] = player_tournament["PRCategory"].astype(str)

    player_rows: list[dict[str, object]] = []
    for player, df in player_tournament.groupby("PlayerName"):
        df = df.sort_values("TournamentDate").copy()
        n_tournaments = int(df["TournamentFile"].nunique())
        if n_tournaments < 2:
            continue
        x = df["TournamentNumber"].astype(float)
        y = df["AvgPR"].astype(float)
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        first_pr = float(df.iloc[0]["AvgPR"])
        latest_pr = float(df.iloc[-1]["AvgPR"])
        best_pr = float(df["AvgPR"].min())
        worst_pr = float(df["AvgPR"].max())
        player_rows.append(
            {
                "PlayerName": player,
                "PRCategory": df["PRCategory"].iloc[0],
                "OverallAvgPR": df["OverallAvgPR"].iloc[0],
                "TournamentsObserved": n_tournaments,
                "MatchesObserved": int(df["MatchesPlayed"].sum()),
                "FirstTournament": df.iloc[0]["TournamentDate"],
                "LatestTournament": df.iloc[-1]["TournamentDate"],
                "FirstPR": first_pr,
                "LatestPR": latest_pr,
                "BestTournamentPR": best_pr,
                "WorstTournamentPR": worst_pr,
                "ImprovementFirstToLatest": first_pr - latest_pr,
                "SlopePRPerTournament": float(slope),
                "RValue": float(r_value),
                "PValueSlope": float(p_value),
                "StdErrSlope": float(std_err),
            }
        )
    player_progress = pd.DataFrame(player_rows)

    sequence_curve = (
        player_tournament.groupby(["PRCategory", "TournamentNumber"], as_index=False)
        .agg(
            AvgPR=("AvgPR", "mean"),
            MedianPR=("AvgPR", "median"),
            Players=("PlayerName", "nunique"),
            TournamentRows=("TournamentFile", "count"),
        )
    )
    if not sequence_curve.empty:
        sequence_curve["PRCategory"] = pd.Categorical(sequence_curve["PRCategory"], categories=PR_LABELS, ordered=True)
        sequence_curve = sequence_curve.sort_values(["PRCategory", "TournamentNumber"])

    if player_progress.empty:
        category_summary = pd.DataFrame()
    else:
        category_summary = (
            player_progress.groupby("PRCategory", as_index=False)
            .agg(
                Players=("PlayerName", "nunique"),
                AvgTournaments=("TournamentsObserved", "mean"),
                AvgImprovement=("ImprovementFirstToLatest", "mean"),
                MedianImprovement=("ImprovementFirstToLatest", "median"),
                AvgSlope=("SlopePRPerTournament", "mean"),
                MedianSlope=("SlopePRPerTournament", "median"),
                ShareImproved=("ImprovementFirstToLatest", lambda s: (s > 0).mean()),
            )
        )
        category_summary["PRCategory"] = pd.Categorical(category_summary["PRCategory"], categories=PR_LABELS, ordered=True)
        category_summary = category_summary.sort_values("PRCategory")

    return player_tournament, player_progress, sequence_curve, category_summary


def participation_pearson_table(player_progress: pd.DataFrame) -> pd.DataFrame:
    if player_progress.empty:
        return pd.DataFrame()
    rows: list[dict[str, object]] = []
    groups: list[tuple[str, pd.DataFrame]] = [("Tous joueurs", player_progress)]
    groups.extend([(str(cat), df) for cat, df in player_progress.groupby("PRCategory", observed=False)])
    for label, df in groups:
        clean = df[["TournamentsObserved", "ImprovementFirstToLatest", "SlopePRPerTournament"]].replace([np.inf, -np.inf], np.nan).dropna()
        if len(clean) < 3 or clean["TournamentsObserved"].nunique() < 2:
            rows.append(
                {
                    "Group": label,
                    "NPlayers": len(clean),
                    "Metric": "Tournois joués ↔ amélioration premier→dernier",
                    "Correlation": np.nan,
                    "PValue": np.nan,
                    "Interpretation": "Échantillon insuffisant",
                }
            )
            continue
        r_imp, p_imp = stats.pearsonr(clean["TournamentsObserved"], clean["ImprovementFirstToLatest"])
        r_slope, p_slope = stats.pearsonr(clean["TournamentsObserved"], clean["SlopePRPerTournament"])
        rows.extend(
            [
                {
                    "Group": label,
                    "NPlayers": len(clean),
                    "Metric": "Tournois joués ↔ amélioration premier→dernier",
                    "Correlation": float(r_imp),
                    "PValue": float(p_imp),
                    "Interpretation": interpret_correlation(float(r_imp), float(p_imp)),
                },
                {
                    "Group": label,
                    "NPlayers": len(clean),
                    "Metric": "Tournois joués ↔ pente PR par tournoi",
                    "Correlation": float(r_slope),
                    "PValue": float(p_slope),
                    "Interpretation": interpret_correlation(float(r_slope), float(p_slope)),
                },
            ]
        )
    return pd.DataFrame(rows)


def fit_participation_improvement_model(player_progress: pd.DataFrame):
    if player_progress.empty:
        return None, pd.DataFrame()
    df = player_progress[["ImprovementFirstToLatest", "TournamentsObserved", "OverallAvgPR", "MatchesObserved"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(df) < 12 or df["TournamentsObserved"].nunique() < 2:
        return None, df
    predictors = ["TournamentsObserved", "OverallAvgPR", "MatchesObserved"]
    usable = [c for c in predictors if df[c].nunique() > 1]
    X = sm.add_constant(df[usable])
    y = df["ImprovementFirstToLatest"]
    model = sm.OLS(y, X).fit(cov_type="HC3")
    return model, df


def tab_participation_progression(matches: pd.DataFrame, players_reference: pd.DataFrame) -> None:
    st.markdown("### 4) Participation et amélioration du PR")
    st.caption(
        "Cette section teste si jouer davantage de tournois est associé à une amélioration du PR dans le temps. "
        "Une amélioration positive signifie que le PR du dernier tournoi est meilleur que celui du premier tournoi observé."
    )

    player_tournament, player_progress, sequence_curve, category_summary = build_participation_progression(matches, players_reference)

    if player_tournament.empty:
        st.info("Pas assez de données pour analyser l'évolution du PR par participation.")
        return

    if player_progress.empty:
        st.info("Il faut au moins deux tournois observés par joueur pour mesurer une progression individuelle.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Joueurs analysables", num(player_progress["PlayerName"].nunique()))
    c2.metric("Amélioration moyenne", num(player_progress["ImprovementFirstToLatest"].mean(), 2))
    c3.metric("Pente moyenne PR/tournoi", num(player_progress["SlopePRPerTournament"].mean(), 3))
    c4.metric("Joueurs améliorés", pct((player_progress["ImprovementFirstToLatest"] > 0).mean()))

    st.markdown("#### Trajectoire moyenne par catégorie PR")
    st.caption("Chaque point représente le PR moyen au N-ième tournoi joué par les joueurs de cette catégorie. PR plus bas = meilleure performance.")
    curve_for_plot = sequence_curve[sequence_curve["Players"].ge(2)].copy()
    if curve_for_plot.empty:
        st.info("Pas assez de points avec au moins deux joueurs pour tracer une trajectoire moyenne fiable.")
    else:
        fig = px.line(
            curve_for_plot,
            x="TournamentNumber",
            y="AvgPR",
            color="PRCategory",
            markers=True,
            hover_data={"Players": True, "MedianPR": ":.2f", "AvgPR": ":.2f"},
            title="Évolution du PR moyen selon le nombre de tournois joués",
            labels=labels_fr({"TournamentNumber": "N-ième tournoi joué", "AvgPR": "PR moyen", "PRCategory": "Catégorie PR"}),
            category_orders={"PRCategory": PR_LABELS},
        )
        fig.update_yaxes(autorange="reversed")
        safe_plotly_chart(fig, "stats_participation_sequence_curve")

    st.markdown("#### Progression individuelle par catégorie")
    left, right = st.columns(2)
    with left:
        if not category_summary.empty:
            summary_display = category_summary.copy()
            for col in ["AvgTournaments", "AvgImprovement", "MedianImprovement", "AvgSlope", "MedianSlope", "ShareImproved"]:
                summary_display[col] = summary_display[col].map(lambda v: round(v, 3) if pd.notna(v) else np.nan)
            st.dataframe(display_for_ui(summary_display), use_container_width=True, hide_index=True)
    with right:
        fig = px.box(
            player_progress,
            x="PRCategory",
            y="ImprovementFirstToLatest",
            points="all",
            title="Distribution des améliorations par catégorie",
            labels=labels_fr({"PRCategory": "Catégorie PR globale", "ImprovementFirstToLatest": "Amélioration PR premier → dernier"}),
            category_orders={"PRCategory": PR_LABELS},
        )
        fig.add_hline(y=0, line_dash="dash")
        safe_plotly_chart(fig, "stats_participation_improvement_box")

    st.markdown("#### Pearson : nombre de tournois joués vs amélioration")
    pearson_df = participation_pearson_table(player_progress)
    if pearson_df.empty:
        st.info("Pas assez de données pour les tests Pearson.")
    else:
        pearson_display = pearson_df.copy()
        pearson_display["Correlation"] = pearson_display["Correlation"].map(lambda v: round(v, 3) if pd.notna(v) else np.nan)
        pearson_display["PValue"] = pearson_display["PValue"].map(format_p_value)
        st.dataframe(display_for_ui(pearson_display), use_container_width=True, hide_index=True)
        st.download_button(
            "Télécharger progression joueurs CSV",
            data=csv_bytes(player_progress),
            file_name="vbc_progression_participation_joueurs.csv",
            mime="text/csv",
        )

    st.markdown("#### Régression OLS exploratoire : amélioration du PR")
    st.caption(
        "Variable cible : amélioration entre premier et dernier tournoi observé. "
        "Coefficient positif = amélioration plus forte ; coefficient négatif = amélioration plus faible."
    )
    participation_model, model_df = fit_participation_improvement_model(player_progress)
    if participation_model is None:
        st.info("Pas assez d'observations pour ajuster une régression fiable sur l'amélioration individuelle.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Observations", num(len(model_df)))
        c2.metric("R²", num(participation_model.rsquared, 3))
        c3.metric("p-valeur globale", format_p_value(getattr(participation_model, "f_pvalue", np.nan)))
        table = coefficient_table(participation_model, logistic=False)
        display = table.copy()
        for col in ["Coefficient", "StdErr", "TValue", "CILow", "CIHigh"]:
            if col in display.columns:
                display[col] = display[col].map(lambda v: round(v, 4) if pd.notna(v) else np.nan)
        display["PValue"] = display["PValue"].map(format_p_value)
        st.dataframe(display_for_ui(display), use_container_width=True, hide_index=True)
        fig = px.bar(
            table[table["ModelTerm"].ne("const")].sort_values("Coefficient"),
            x="Coefficient",
            y="ModelTerm",
            orientation="h",
            title="Coefficients OLS : amélioration PR selon participation",
            labels=labels_fr({"ModelTerm": "Variable", "Coefficient": "Coefficient"}),
        )
        fig.add_vline(x=0, line_dash="dash")
        safe_plotly_chart(fig, "stats_participation_model")

    with st.expander("Comment lire cette analyse ?"):
        st.markdown(
            """
- **Amélioration premier → dernier** : PR du premier tournoi moins PR du dernier tournoi. Positif = le joueur a amélioré son PR.
- **Pente PR/tournoi** : pente de la régression individuelle du PR sur le numéro de participation. Négatif = amélioration progressive.
- **Catégorie PR** : basée sur le PR moyen global du joueur, pas sur un seul tournoi.
- **Attention** : les joueurs qui jouent souvent ne sont pas forcément comparables aux joueurs occasionnels. Le niveau initial, la motivation, la disponibilité et la sélection des participants peuvent fortement biaiser l'analyse.
"""
        )





def build_momentum_dataset(matches: pd.DataFrame, players_reference: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build one row per player-tournament-cutoff for momentum analysis.

    Cutoffs start at 2 because 100% wins/losses after one round is too trivial.
    Outcome PRChangeAfterCutoff = future PR - early PR.
    Positive values indicate worse technical performance in later rounds.
    """
    required = {"PlayerName", "TournamentDate", "TournamentFile", "Round", "PR", "Victory"}
    if matches.empty or not required.issubset(matches.columns):
        return pd.DataFrame()

    m = matches.dropna(subset=["PlayerName", "TournamentDate", "TournamentFile", "Round", "PR"]).copy()
    m["VictoryNumeric"] = pd.to_numeric(m["Victory"], errors="coerce")
    m["Loss"] = np.where(m["VictoryNumeric"].eq(0), 1, np.where(m["VictoryNumeric"].eq(1), 0, np.nan))
    m["Round"] = pd.to_numeric(m["Round"], errors="coerce")
    m = m.dropna(subset=["Round", "Loss", "VictoryNumeric"])
    if m.empty:
        return pd.DataFrame()

    if players_reference is not None and not players_reference.empty and {"PlayerName", "AvgPR"}.issubset(players_reference.columns):
        ref = players_reference[["PlayerName", "AvgPR"]].rename(columns={"AvgPR": "OverallAvgPR"})
    else:
        ref = m.groupby("PlayerName", as_index=False).agg(OverallAvgPR=("PR", "mean"))
    ref["PRCategory"] = pd.cut(ref["OverallAvgPR"], bins=PR_BINS, labels=PR_LABELS, right=False, include_lowest=True)
    ref["PRCategory"] = ref["PRCategory"].astype(str)

    round_counts = m.groupby("TournamentFile")["Round"].max().rename("RoundsPlayed").reset_index()
    rows: list[dict[str, object]] = []
    for (player, tournament_file), df in m.groupby(["PlayerName", "TournamentFile"]):
        df = df.sort_values("Round").copy()
        max_round = int(df["Round"].max())
        if max_round < 3:
            continue
        for cutoff in [2, 3, 4]:
            if max_round <= cutoff:
                continue
            early = df[df["Round"].le(cutoff)]
            future = df[df["Round"].gt(cutoff)]
            if early.empty or future.empty:
                continue
            early_losses = int(early["Loss"].sum())
            early_wins = int((early["VictoryNumeric"] == 1).sum())
            future_wins = int((future["VictoryNumeric"] == 1).sum())
            future_losses = int((future["VictoryNumeric"] == 0).sum())
            early_rounds = len(early)
            future_rounds = len(future)
            all_wins = int(early_wins == early_rounds)
            all_losses = int(early_losses == early_rounds)
            start_state = "Mixte"
            if all_wins:
                start_state = "100% victoires"
            elif all_losses:
                start_state = "100% défaites"
            early_avg_pr = float(early["PR"].mean())
            future_avg_pr = float(future["PR"].mean())
            early_avg_decisions = float(early["Decisions"].mean()) if "Decisions" in early.columns else np.nan
            future_avg_decisions = float(future["Decisions"].mean()) if "Decisions" in future.columns else np.nan
            rows.append(
                {
                    "PlayerName": player,
                    "TournamentFile": tournament_file,
                    "TournamentDate": df["TournamentDate"].iloc[0],
                    "CutoffRound": cutoff,
                    "RoundsPlayed": max_round,
                    "EarlyRounds": early_rounds,
                    "FutureRounds": future_rounds,
                    "EarlyWins": early_wins,
                    "EarlyLosses": early_losses,
                    "FutureWins": future_wins,
                    "FutureLosses": future_losses,
                    "EarlyWinRate": early_wins / early_rounds if early_rounds else np.nan,
                    "FutureWinRate": future_wins / future_rounds if future_rounds else np.nan,
                    "AllWinsEarly": all_wins,
                    "AllLossesEarly": all_losses,
                    "StartState": start_state,
                    "EarlyAvgPR": early_avg_pr,
                    "FutureAvgPR": future_avg_pr,
                    "PRChangeAfterCutoff": future_avg_pr - early_avg_pr,
                    "EarlyAvgDecisions": early_avg_decisions,
                    "FutureAvgDecisions": future_avg_decisions,
                }
            )
    momentum = pd.DataFrame(rows)
    if momentum.empty:
        return momentum

    momentum = momentum.merge(ref, on="PlayerName", how="left").merge(round_counts, on="TournamentFile", how="left", suffixes=("", "_Tournament"))
    momentum["VenueGroup"] = momentum["TournamentDate"].apply(derive_venue_group)
    momentum["VenueGalerie"] = (momentum["VenueGroup"] == "Galerie Loubat").astype(int)
    momentum["FuturePRVsOverall"] = momentum["FutureAvgPR"] - momentum["OverallAvgPR"]
    momentum["PRCategory"] = pd.Categorical(momentum["PRCategory"], categories=PR_LABELS, ordered=True)
    momentum = momentum.sort_values(["CutoffRound", "PRCategory", "TournamentDate", "PlayerName"])
    return momentum


def momentum_summary_tables(momentum: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if momentum.empty:
        return pd.DataFrame(), pd.DataFrame()

    rows: list[dict[str, object]] = []
    groups: list[tuple[object, object, pd.DataFrame]] = [("Toutes catégories", "Tous cutoffs", momentum)]
    groups.extend([("Toutes catégories", cutoff, df) for cutoff, df in momentum.groupby("CutoffRound")])
    groups.extend([(str(cat), cutoff, df) for (cat, cutoff), df in momentum.groupby(["PRCategory", "CutoffRound"], observed=False)])

    def ttest_or_nan(a: pd.Series, b: pd.Series) -> float:
        if len(a) >= 2 and len(b) >= 2:
            return stats.ttest_ind(a, b, equal_var=False, nan_policy="omit").pvalue
        return np.nan

    for category, cutoff, df in groups:
        clean = df[["AllWinsEarly", "AllLossesEarly", "PRChangeAfterCutoff", "FutureWinRate"]].replace([np.inf, -np.inf], np.nan).dropna()
        if clean.empty:
            continue
        aw_yes = clean[clean["AllWinsEarly"].eq(1)]
        aw_no = clean[clean["AllWinsEarly"].eq(0)]
        al_yes = clean[clean["AllLossesEarly"].eq(1)]
        al_no = clean[clean["AllLossesEarly"].eq(0)]
        rows.append(
            {
                "PRCategory": category,
                "CutoffRound": cutoff,
                "N": len(clean),
                "NAllWins": len(aw_yes),
                "NAllLosses": len(al_yes),
                "MeanPRChange_AllWins": aw_yes["PRChangeAfterCutoff"].mean() if len(aw_yes) else np.nan,
                "MeanPRChange_NotAllWins": aw_no["PRChangeAfterCutoff"].mean() if len(aw_no) else np.nan,
                "DiffPR_AllWinsMinusOther": (aw_yes["PRChangeAfterCutoff"].mean() - aw_no["PRChangeAfterCutoff"].mean()) if len(aw_yes) and len(aw_no) else np.nan,
                "PValuePR_AllWins": ttest_or_nan(aw_yes["PRChangeAfterCutoff"], aw_no["PRChangeAfterCutoff"]),
                "FutureWinRate_AllWins": aw_yes["FutureWinRate"].mean() if len(aw_yes) else np.nan,
                "FutureWinRate_NotAllWins": aw_no["FutureWinRate"].mean() if len(aw_no) else np.nan,
                "DiffFutureWinRate_AllWinsMinusOther": (aw_yes["FutureWinRate"].mean() - aw_no["FutureWinRate"].mean()) if len(aw_yes) and len(aw_no) else np.nan,
                "PValueWinRate_AllWins": ttest_or_nan(aw_yes["FutureWinRate"], aw_no["FutureWinRate"]),
                "MeanPRChange_AllLosses": al_yes["PRChangeAfterCutoff"].mean() if len(al_yes) else np.nan,
                "MeanPRChange_NotAllLosses": al_no["PRChangeAfterCutoff"].mean() if len(al_no) else np.nan,
                "DiffPR_AllLossesMinusOther": (al_yes["PRChangeAfterCutoff"].mean() - al_no["PRChangeAfterCutoff"].mean()) if len(al_yes) and len(al_no) else np.nan,
                "PValuePR_AllLosses": ttest_or_nan(al_yes["PRChangeAfterCutoff"], al_no["PRChangeAfterCutoff"]),
                "FutureWinRate_AllLosses": al_yes["FutureWinRate"].mean() if len(al_yes) else np.nan,
                "FutureWinRate_NotAllLosses": al_no["FutureWinRate"].mean() if len(al_no) else np.nan,
                "DiffFutureWinRate_AllLossesMinusOther": (al_yes["FutureWinRate"].mean() - al_no["FutureWinRate"].mean()) if len(al_yes) and len(al_no) else np.nan,
                "PValueWinRate_AllLosses": ttest_or_nan(al_yes["FutureWinRate"], al_no["FutureWinRate"]),
            }
        )
    summary = pd.DataFrame(rows)

    pearson_rows: list[dict[str, object]] = []
    groups2 = [("Toutes catégories", cutoff, df) for cutoff, df in momentum.groupby("CutoffRound")]
    groups2.extend([(str(cat), cutoff, df) for (cat, cutoff), df in momentum.groupby(["PRCategory", "CutoffRound"], observed=False)])
    for category, cutoff, df in groups2:
        clean = df[["AllWinsEarly", "AllLossesEarly", "PRChangeAfterCutoff", "FutureWinRate"]].replace([np.inf, -np.inf], np.nan).dropna()
        for state_col, label in [
            ("AllWinsEarly", "100% victoires précoces"),
            ("AllLossesEarly", "100% défaites précoces"),
        ]:
            for target_col, target_label in [
                ("PRChangeAfterCutoff", "PR futur − PR précoce"),
                ("FutureWinRate", "taux de victoire futur"),
            ]:
                if len(clean) >= 3 and clean[state_col].nunique() > 1 and clean[target_col].nunique() > 1:
                    r, p = stats.pearsonr(clean[state_col].astype(float), clean[target_col].astype(float))
                    pearson_rows.append({
                        "PRCategory": category,
                        "CutoffRound": cutoff,
                        "N": len(clean),
                        "Metric": f"{label} ↔ {target_label}",
                        "Correlation": float(r),
                        "PValue": float(p),
                        "Interpretation": interpret_correlation(float(r), float(p)),
                    })
                else:
                    pearson_rows.append({
                        "PRCategory": category,
                        "CutoffRound": cutoff,
                        "N": len(clean),
                        "Metric": f"{label} ↔ {target_label}",
                        "Correlation": np.nan,
                        "PValue": np.nan,
                        "Interpretation": "Échantillon ou variance insuffisante",
                    })
    pearson = pd.DataFrame(pearson_rows)
    return summary, pearson


def fit_momentum_model(momentum: pd.DataFrame, target: str = "PRChangeAfterCutoff"):
    if momentum.empty or target not in momentum.columns:
        return None, pd.DataFrame()
    cols = [
        target,
        "AllWinsEarly",
        "AllLossesEarly",
        "CutoffRound",
        "EarlyAvgPR",
        "OverallAvgPR",
        "FutureRounds",
        "FutureAvgDecisions",
        "VenueGalerie",
        "RoundsPlayed",
    ]
    available = [c for c in cols if c in momentum.columns]
    df = momentum[available].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(df) < 30 or (df["AllWinsEarly"].nunique() < 2 and df["AllLossesEarly"].nunique() < 2):
        return None, df
    predictors = [
        "AllWinsEarly",
        "AllLossesEarly",
        "CutoffRound",
        "EarlyAvgPR",
        "OverallAvgPR",
        "FutureRounds",
        "FutureAvgDecisions",
        "VenueGalerie",
        "RoundsPlayed",
    ]
    usable = [c for c in predictors if c in df.columns and df[c].nunique() > 1]
    X = sm.add_constant(df[usable])
    y = df[target]
    model = sm.OLS(y, X).fit(cov_type="HC3")
    return model, df


def _heatmap_from_summary(summary: pd.DataFrame, value_col: str, title: str, color_label: str, reverse: bool = False):
    heat = summary.copy()
    heat = heat[~heat["PRCategory"].eq("Toutes catégories")].copy()
    heat = heat[heat["CutoffRound"].apply(lambda x: str(x).isdigit())].copy()
    if heat.empty or value_col not in heat.columns:
        return None
    heat["CutoffRound"] = heat["CutoffRound"].astype(int)
    pivot = heat.pivot(index="PRCategory", columns="CutoffRound", values=value_col)
    pivot = pivot.reindex(index=PR_LABELS)
    pivot = pivot.reindex(columns=[2, 3, 4])
    if pivot.dropna(how="all").empty:
        return None
    fig = px.imshow(
        pivot,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r" if not reverse else "RdBu",
        origin="lower",
        title=title,
        labels=dict(x="Premiers tours considérés", y="Catégorie PR", color=color_label),
    )
    fig.update_xaxes(side="top")
    return fig


def _state_overview_charts(momentum: pd.DataFrame, state_col: str, state_label: str, chart_prefix: str) -> None:
    plot_df = momentum.copy()
    plot_df[state_label] = np.where(plot_df[state_col].eq(1), "Oui", "Non")
    col1, col2 = st.columns(2)
    with col1:
        fig = px.box(
            plot_df,
            x="CutoffRound",
            y="PRChangeAfterCutoff",
            color=state_label,
            points="all",
            title=f"Effet PR après {state_label.lower()}",
            labels=labels_fr({"CutoffRound": "Premiers tours considérés", "PRChangeAfterCutoff": "PR futur − PR précoce"}),
        )
        fig.add_hline(y=0, line_dash="dash")
        safe_plotly_chart(fig, f"{chart_prefix}_box_pr")
    with col2:
        wr = (
            plot_df.groupby(["CutoffRound", state_label], as_index=False)
            .agg(FutureWinRate=("FutureWinRate", "mean"), N=("PlayerName", "count"))
        )
        fig = px.bar(
            wr,
            x="CutoffRound",
            y="FutureWinRate",
            color=state_label,
            barmode="group",
            text=wr["FutureWinRate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
            title=f"Taux de victoire futur après {state_label.lower()}",
            labels=labels_fr({"CutoffRound": "Premiers tours considérés", "FutureWinRate": "Taux de victoire futur"}),
        )
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        safe_plotly_chart(fig, f"{chart_prefix}_future_wr")


def tab_morale_analysis(matches: pd.DataFrame, players_reference: pd.DataFrame) -> None:
    st.markdown("### 5) Momentum : départ parfait, départ catastrophique et performance ensuite")
    st.caption(
        "Question testée : après **100 % de victoires** ou **100 % de défaites** dans les premiers tours d'un tournoi, "
        "la performance technique et le taux de victoire futur changent-ils dans les rondes suivantes ? "
        "Le cutoff 1 est exclu : après une seule ronde, 100 % victoires/défaites est trop trivial."
    )

    momentum = build_momentum_dataset(matches, players_reference)
    if momentum.empty:
        st.info("Pas assez de données pour analyser l'effet des départs parfaits ou catastrophiques.")
        return

    summary, pearson = momentum_summary_tables(momentum)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations joueur-tournoi-cutoff", num(len(momentum)))
    c2.metric("Cas à 100% victoires", num(momentum["AllWinsEarly"].sum()))
    c3.metric("Cas à 100% défaites", num(momentum["AllLossesEarly"].sum()))
    c4.metric("Cutoffs analysés", "2, 3, 4")

    wins_tab, losses_tab, pearson_tab, model_tab, data_tab = st.tabs([
        "100% victoires",
        "100% défaites",
        "Pearson & p-valeurs",
        "Régressions",
        "Données",
    ])

    with wins_tab:
        st.markdown("#### Après 100% victoires dans les premiers tours")
        st.caption("On regarde à la fois l'évolution du PR et le taux de victoire dans les rondes restantes.")
        _state_overview_charts(momentum, "AllWinsEarly", "100% victoires précoces", "stats_momentum_wins")
        col1, col2 = st.columns(2)
        with col1:
            fig = _heatmap_from_summary(summary, "MeanPRChange_AllWins", "PR futur − PR précoce", "PR futur − PR précoce")
            if fig is None:
                st.info("Pas assez de données pour la heatmap PR.")
            else:
                safe_plotly_chart(fig, "stats_momentum_heatmap_wins_pr")
        with col2:
            fig = _heatmap_from_summary(summary, "FutureWinRate_AllWins", "Taux de victoire futur", "Taux de victoire futur", reverse=True)
            if fig is None:
                st.info("Pas assez de données pour la heatmap win rate.")
            else:
                fig.update_coloraxes(colorbar_tickformat=".0%")
                safe_plotly_chart(fig, "stats_momentum_heatmap_wins_wr")

    with losses_tab:
        st.markdown("#### Après 100% défaites dans les premiers tours")
        st.caption("On regarde si un départ catastrophique est suivi d'une baisse technique, d'une remontée, ou d'un changement de taux de victoire.")
        _state_overview_charts(momentum, "AllLossesEarly", "100% défaites précoces", "stats_momentum_losses")
        col1, col2 = st.columns(2)
        with col1:
            fig = _heatmap_from_summary(summary, "MeanPRChange_AllLosses", "PR futur − PR précoce", "PR futur − PR précoce")
            if fig is None:
                st.info("Pas assez de données pour la heatmap PR.")
            else:
                safe_plotly_chart(fig, "stats_momentum_heatmap_losses_pr")
        with col2:
            fig = _heatmap_from_summary(summary, "FutureWinRate_AllLosses", "Taux de victoire futur", "Taux de victoire futur", reverse=True)
            if fig is None:
                st.info("Pas assez de données pour la heatmap win rate.")
            else:
                fig.update_coloraxes(colorbar_tickformat=".0%")
                safe_plotly_chart(fig, "stats_momentum_heatmap_losses_wr")

    with pearson_tab:
        st.markdown("#### Pearson / point-bisérial avec p-valeurs")
        st.caption(
            "Les variables `100% victoires précoces` et `100% défaites précoces` sont binaires ; le Pearson correspond donc ici à une corrélation point-bisériale."
        )
        if pearson.empty:
            st.info("Pas assez de données pour calculer les corrélations.")
        else:
            pearson_display = pearson.copy()
            pearson_display["Correlation"] = pearson_display["Correlation"].map(lambda v: round(v, 3) if pd.notna(v) else np.nan)
            pearson_display["PValue"] = pearson_display["PValue"].map(format_p_value)
            st.dataframe(display_for_ui(pearson_display), use_container_width=True, hide_index=True)

    with model_tab:
        st.markdown("#### Régressions OLS exploratoires")
        st.caption(
            "Deux modèles sont affichés : un pour le changement de PR, un pour le taux de victoire futur. "
            "Ils contrôlent le PR précoce, le niveau global du joueur, le nombre de rondes restantes, la longueur des matchs, le lieu et le format."
        )
        pr_model, pr_df = fit_momentum_model(momentum, target="PRChangeAfterCutoff")
        wr_model, wr_df = fit_momentum_model(momentum, target="FutureWinRate")

        model1, model2 = st.columns(2)
        with model1:
            st.markdown("##### Modèle PR futur − PR précoce")
            if pr_model is None:
                st.info("Pas assez d'observations ou de variance pour ajuster ce modèle.")
            else:
                st.metric("Observations", num(len(pr_df)))
                st.metric("R²", num(pr_model.rsquared, 3))
                table = coefficient_table(pr_model, logistic=False)
                display = table.copy()
                for col in ["Coefficient", "StdErr", "TValue", "CILow", "CIHigh"]:
                    if col in display.columns:
                        display[col] = display[col].map(lambda v: round(v, 4) if pd.notna(v) else np.nan)
                display["PValue"] = display["PValue"].map(format_p_value)
                st.dataframe(display_for_ui(display), use_container_width=True, hide_index=True)
        with model2:
            st.markdown("##### Modèle taux de victoire futur")
            if wr_model is None:
                st.info("Pas assez d'observations ou de variance pour ajuster ce modèle.")
            else:
                st.metric("Observations", num(len(wr_df)))
                st.metric("R²", num(wr_model.rsquared, 3))
                table = coefficient_table(wr_model, logistic=False)
                display = table.copy()
                for col in ["Coefficient", "StdErr", "TValue", "CILow", "CIHigh"]:
                    if col in display.columns:
                        display[col] = display[col].map(lambda v: round(v, 4) if pd.notna(v) else np.nan)
                display["PValue"] = display["PValue"].map(format_p_value)
                st.dataframe(display_for_ui(display), use_container_width=True, hide_index=True)

    with data_tab:
        st.markdown("#### Résumé par catégorie PR")
        st.caption("Les colonnes `Diff...MinusOther` comparent le départ parfait/catastrophique à tous les autres départs.")
        if summary.empty:
            st.info("Pas assez de données pour produire le résumé par catégorie.")
        else:
            display_summary = summary.copy()
            numeric_cols = [
                "MeanPRChange_AllWins", "MeanPRChange_NotAllWins", "DiffPR_AllWinsMinusOther",
                "FutureWinRate_AllWins", "FutureWinRate_NotAllWins", "DiffFutureWinRate_AllWinsMinusOther",
                "MeanPRChange_AllLosses", "MeanPRChange_NotAllLosses", "DiffPR_AllLossesMinusOther",
                "FutureWinRate_AllLosses", "FutureWinRate_NotAllLosses", "DiffFutureWinRate_AllLossesMinusOther",
            ]
            for col in numeric_cols:
                if col in display_summary.columns:
                    display_summary[col] = display_summary[col].map(lambda v: round(v, 3) if pd.notna(v) else np.nan)
            for col in ["PValuePR_AllWins", "PValueWinRate_AllWins", "PValuePR_AllLosses", "PValueWinRate_AllLosses"]:
                if col in display_summary.columns:
                    display_summary[col] = display_summary[col].map(format_p_value)
            st.dataframe(display_for_ui(display_summary), use_container_width=True, hide_index=True)

        st.download_button(
            "Télécharger l'analyse momentum CSV",
            data=csv_bytes(momentum),
            file_name="vbc_momentum_depart_parfait_catastrophique.csv",
            mime="text/csv",
        )

    with st.expander("Comment interpréter cette analyse ?"):
        st.markdown(
            """
- **100% victoires précoces** : le joueur a gagné tous ses matchs dans les premiers 2, 3 ou 4 tours.
- **100% défaites précoces** : le joueur a perdu tous ses matchs dans les premiers 2, 3 ou 4 tours.
- **PR futur − PR précoce** : positif = performance technique plus faible ensuite ; négatif = amélioration ensuite.
- **Taux de victoire futur** : proportion de victoires dans les rondes restantes.
- **Heatmaps** : elles montrent si l'effet change selon la catégorie de PR et selon le nombre de tours observés au début du tournoi.
- **Limite importante** : un départ parfait ou catastrophique peut refléter le niveau de l'adversaire, un bon ou mauvais run, le format du tournoi, ou un état mental particulier. L'analyse teste une association, pas une causalité psychologique directe.
"""
        )


def tab_statistics(matches: pd.DataFrame, pairs: pd.DataFrame, players_reference: pd.DataFrame) -> None:
    st.header("Statistiques avancées")
    st.caption(
        "Tests statistiques exploratoires sur les données filtrées. Les p-valeurs indiquent si une association est compatible avec le hasard statistique, mais elles ne prouvent pas une causalité."
    )
    if matches.empty and pairs.empty:
        st.info("Aucune donnée disponible avec les filtres actuels.")
        return

    model_matches, model_pairs = prepare_stats_datasets(matches, pairs, players_reference)
    ok_pairs = model_pairs[model_pairs.get("QualityStatus", "OK").eq("OK")].copy() if "QualityStatus" in model_pairs.columns else model_pairs.copy()

    st.markdown("### 1) Corrélations Pearson")
    st.caption(
        "Pearson mesure une relation linéaire entre deux variables numériques. r varie de -1 à +1 ; p-value < 0,05 est généralement considérée comme statistiquement significative."
    )
    tests: list[dict[str, object]] = []
    if not model_matches.empty:
        tests.extend(
            [
                pearson_test(model_matches, "Decisions", "PR", "Décisions", "PR"),
                pearson_test(model_matches, "Round", "PR", "Ronde", "PR"),
                pearson_test(model_matches, "OverallAvgPR", "Victory", "PR moyen global du joueur", "Victoire"),
                pearson_test(model_matches, "OpponentOverallAvgPR", "PR", "PR moyen global de l'adversaire", "PR du joueur"),
            ]
        )
    if not ok_pairs.empty:
        tests.extend(
            [
                pearson_test(ok_pairs, "PRDiff", "BetterPRWonNumeric", "Écart de PR", "Victoire du meilleur PR"),
                pearson_test(ok_pairs, "AvgDecisionsPair", "BetterPRWonNumeric", "Décisions moyennes du match", "Victoire du meilleur PR"),
                pearson_test(ok_pairs, "AvgDecisionsPair", "PRDiff", "Décisions moyennes du match", "Écart de PR"),
            ]
        )
    corr_df = pd.DataFrame(tests)
    if corr_df.empty:
        st.info("Pas assez de données pour calculer les corrélations.")
    else:
        display_corr = corr_df.copy()
        display_corr["Correlation"] = display_corr["Correlation"].map(lambda v: np.nan if pd.isna(v) else round(v, 3))
        display_corr["PValue"] = display_corr["PValue"].map(format_p_value)
        st.dataframe(display_for_ui(display_corr), use_container_width=True, hide_index=True)
        st.download_button(
            "Télécharger les corrélations CSV",
            data=csv_bytes(corr_df),
            file_name="vbc_statistiques_pearson.csv",
            mime="text/csv",
        )

    st.markdown("### 2) Régression linéaire OLS : facteurs associés au PR")
    st.caption(
        "Variable cible : PR du joueur dans une ronde. Un coefficient positif signifie un PR plus élevé, donc une moins bonne performance. Les erreurs standards sont robustes HC3."
    )
    ols_model, ols_df = fit_ols_pr_model(model_matches)
    if ols_model is None:
        st.info("Pas assez de données ou variance insuffisante pour ajuster le modèle OLS avec les filtres actuels.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Observations", num(len(ols_df)))
        c2.metric("R²", num(ols_model.rsquared, 3))
        c3.metric("R² ajusté", num(ols_model.rsquared_adj, 3))
        c4.metric("p-valeur globale", format_p_value(getattr(ols_model, "f_pvalue", np.nan)))
        ols_table = coefficient_table(ols_model, logistic=False)
        ols_display = ols_table.copy()
        for col in ["Coefficient", "StdErr", "TValue", "CILow", "CIHigh"]:
            if col in ols_display.columns:
                ols_display[col] = ols_display[col].map(lambda v: round(v, 4) if pd.notna(v) else np.nan)
        ols_display["PValue"] = ols_display["PValue"].map(format_p_value)
        st.dataframe(display_for_ui(ols_display), use_container_width=True, hide_index=True)
        fig = px.bar(
            ols_table[ols_table["ModelTerm"].ne("const")].sort_values("Coefficient"),
            x="Coefficient",
            y="ModelTerm",
            orientation="h",
            title="Coefficients OLS : impact estimé sur le PR",
            labels=labels_fr({"ModelTerm": "Variable", "Coefficient": "Coefficient PR"}),
        )
        fig.add_vline(x=0, line_dash="dash")
        safe_plotly_chart(fig, "stats_ols_coefficients")
        with st.expander("Comment lire ce modèle OLS ?"):
            st.markdown(
                """
- **Round** : effet moyen d'une ronde supplémentaire, toutes choses égales par ailleurs.
- **Decisions** : effet d'une décision supplémentaire ; un coefficient faible peut tout de même compter sur un match très long.
- **OverallAvgPR** : contrôle le niveau habituel du joueur.
- **OpponentOverallAvgPR** : approxime le niveau habituel de l'adversaire.
- **VenueGalerie** : compare Galerie Loubat aux cafés, en tenant compte des autres variables.
- **RoundsPlayed** : contrôle grossièrement le format du tournoi.

Ce modèle est exploratoire : il identifie des associations, pas des causalités.
"""
            )

    st.markdown("### 3) Régression logistique : probabilité que le meilleur PR gagne")
    st.caption(
        "Variable cible : le joueur avec le meilleur PR gagne le match. Les coefficients sont aussi affichés en odds ratios : > 1 augmente les chances de victoire du meilleur PR ; < 1 les diminue."
    )
    logit_model, logit_df = fit_logit_better_pr_model(ok_pairs)
    if logit_model is None:
        st.info("Pas assez de données ou convergence impossible pour le modèle logistique avec les filtres actuels.")
    else:
        # Pseudo R2 is available on LogitResults, not always on GLMResults.
        pseudo_r2 = getattr(logit_model, "prsquared", np.nan)
        c1, c2, c3 = st.columns(3)
        c1.metric("Observations", num(len(logit_df)))
        c2.metric("Pseudo R²", num(pseudo_r2, 3))
        c3.metric("Taux de victoire moyen", pct(logit_df["BetterPRWonNumeric"].mean()))
        logit_table = coefficient_table(logit_model, logistic=True)
        logit_display = logit_table.copy()
        for col in ["Coefficient", "StdErr", "ZValue", "OddsRatio", "CILow", "CIHigh"]:
            if col in logit_display.columns:
                logit_display[col] = logit_display[col].map(lambda v: round(v, 4) if pd.notna(v) else np.nan)
        logit_display["PValue"] = logit_display["PValue"].map(format_p_value)
        st.dataframe(display_for_ui(logit_display), use_container_width=True, hide_index=True)
        fig = px.bar(
            logit_table[logit_table["ModelTerm"].ne("const")].sort_values("OddsRatio"),
            x="OddsRatio",
            y="ModelTerm",
            orientation="h",
            title="Odds ratios : victoire du meilleur PR",
            labels=labels_fr({"ModelTerm": "Variable", "OddsRatio": "Odds ratio"}),
        )
        fig.add_vline(x=1, line_dash="dash")
        safe_plotly_chart(fig, "stats_logit_odds_ratios")
        with st.expander("Comment lire la régression logistique ?"):
            st.markdown(
                """
- **Odds ratio > 1** : la variable est associée à une probabilité plus élevée que le meilleur PR gagne.
- **Odds ratio < 1** : la variable est associée à une probabilité plus faible.
- **Écart de PR** est la variable la plus intuitive : plus l'écart technique est grand, plus l'avantage devrait se convertir en victoire.
- Les p-valeurs dépendent de la taille d'échantillon et des variables incluses ; elles ne transforment pas une corrélation en causalité.
"""
            )

    tab_participation_progression(model_matches, players_reference)

    tab_morale_analysis(model_matches, players_reference)

    st.markdown("### 6) Résumé interprétatif")
    st.info(
        "Ces analyses permettent de distinguer trois niveaux : corrélation simple, effet ajusté dans une régression, et interprétation métier. "
        "Même si un coefficient est significatif, il faut vérifier la taille d'effet, la stabilité par sous-groupe et les biais possibles avant de conclure."
    )

def tab_report_cover() -> None:
    st.markdown(
        """
        <div class="vbc-cover">
            <div class="vbc-report-title">VBC Analytics</div>
            <div class="vbc-report-subtitle">
                Rapport d’analyse des 18 premiers tournois Videau Backgammon Championship :
                performance PR, réussite sportive, fatigue, contexte de jeu et évolution du niveau des participants.
            </div>
            <div class="vbc-report-meta">
                <span class="vbc-report-pill">James MacNaughtan</span>
                <span class="vbc-report-pill">jamesmacnaughtan@gmail.com</span>
                <span class="vbc-report-pill">Projet portfolio Data Analyst</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
## Introduction

Les tournois **Videau Backgammon Championship** représentent le pôle compétition du club de backgammon **Paris Videau**, un club qui fédère plus de 200 membres. Ils sont organisés plus ou moins six fois par an.

Chaque joueur joue généralement **4 ou 5 matchs**, selon la longueur des matchs. Chaque match est enregistré, transcrit avec le logiciel **Extreme Gammon**, exporté, puis soumis à la **Backgammon Masters Awarding Body (BMAB)**, l’organisation mondiale qui octroie les grades de Master, Grand-Master, etc.

Les joueurs expérimentés du club, ainsi que des joueurs venus d’ailleurs, participent à ces tournois pour alimenter leur profil BMAB, mesurer leur niveau technique et, à terme, tenter d’obtenir un titre.

Les données des **18 premiers tournois VBC** ont été collectées, nettoyées et traitées afin de répondre à plusieurs questions analytiques :

- Existe-t-il une vraie relation entre un bon **PR** — donc un meilleur niveau technique — et un taux de réussite élevé ?
- Quel est l’impact de la fatigue, de la température, de la longueur du match et du niveau de l’adversaire sur la performance ?
- Ces tournois génèrent-ils ou attirent-ils des joueurs plus performants sur la durée ?
- Ces tournois sont-ils un outil efficace pour améliorer sa performance ?

Ce rapport interactif combine donc deux objectifs : produire des conclusions utiles pour le club et démontrer une démarche complète de Data Analyst, depuis la donnée brute jusqu’au dashboard publié.
        """
    )

def build_rivalry_stats(pairs: pd.DataFrame) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame()

    cols = [
        "TournamentDate",
        "TournamentFile",
        "Round",
        "MatchID",
        "PlayerA",
        "PlayerB",
        "PlayerA_PR",
        "PlayerB_PR",
        "PlayerA_Decisions",
        "PlayerB_Decisions",
        "WinnerName",
        "PR_Difference_Abs",
        "BetterPRWon",
        "QualityStatus",
    ]
    available_cols = [c for c in cols if c in pairs.columns]
    base = pairs.dropna(subset=["PlayerA", "PlayerB"])[available_cols].copy()
    if base.empty:
        return pd.DataFrame()

    base[["Player1", "Player2"]] = pd.DataFrame(
        np.sort(base[["PlayerA", "PlayerB"]].astype(str).values, axis=1),
        index=base.index,
    )
    base["Rivalry"] = base["Player1"] + " vs " + base["Player2"]
    base["Player1Won"] = base["WinnerName"].eq(base["Player1"])
    base["Player2Won"] = base["WinnerName"].eq(base["Player2"])
    base["Player1_PR"] = np.where(base["PlayerA"].eq(base["Player1"]), base["PlayerA_PR"], base["PlayerB_PR"])
    base["Player2_PR"] = np.where(base["PlayerA"].eq(base["Player2"]), base["PlayerA_PR"], base["PlayerB_PR"])
    base["AvgDecisionsPair"] = base[["PlayerA_Decisions", "PlayerB_Decisions"]].mean(axis=1)

    stats = (
        base.groupby(["Player1", "Player2", "Rivalry"], as_index=False)
        .agg(
            Matches=("MatchID", "count"),
            TournamentsPlayed=("TournamentFile", "nunique"),
            FirstDate=("TournamentDate", "min"),
            LastDate=("TournamentDate", "max"),
            Player1Wins=("Player1Won", "sum"),
            Player2Wins=("Player2Won", "sum"),
            Player1AvgPR=("Player1_PR", "mean"),
            Player2AvgPR=("Player2_PR", "mean"),
            AvgPRDiff=("PR_Difference_Abs", "mean"),
            BetterPRWinRate=("BetterPRWon", "mean"),
            AvgDecisionsPair=("AvgDecisionsPair", "mean"),
        )
        .sort_values(["Matches", "LastDate"], ascending=[False, False])
    )
    stats["Player1WinRate"] = stats["Player1Wins"] / stats["Matches"]
    stats["BalanceScore"] = (stats["Player1WinRate"] - 0.5).abs()
    return stats


def tab_rivalries(pairs: pd.DataFrame) -> None:
    st.subheader("Rivalités entre joueurs")
    st.markdown(
        "Cette page transforme les matchs reconstruits en face-à-face : nombre de confrontations, équilibre des victoires, "
        "PR moyen de chaque joueur et historique des rencontres."
    )

    if pairs.empty:
        st.warning("Aucun match reconstruit ne correspond aux filtres. Active éventuellement les matchs à revoir dans la barre latérale.")
        return

    rivalry_stats = build_rivalry_stats(pairs)
    if rivalry_stats.empty:
        st.warning("Aucune rivalité exploitable avec les filtres actuels.")
        return

    max_matches = int(rivalry_stats["Matches"].max())
    min_matches = st.slider(
        "Nombre minimum de confrontations",
        min_value=1,
        max_value=max(1, max_matches),
        value=min(2, max(1, max_matches)),
        help="Augmente ce seuil pour isoler les rivalités les plus répétées.",
    )
    filtered = rivalry_stats[rivalry_stats["Matches"] >= min_matches].copy()
    if filtered.empty:
        st.info("Aucune rivalité n'atteint ce seuil avec les filtres actuels.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rivalités", num(len(filtered)))
    c2.metric("Confrontations max", num(filtered["Matches"].max()))
    top_rivalry = html.escape(str(filtered.iloc[0]["Rivalry"]))
    c3.markdown(
        f"""
        <div class="vbc-small-metric">
            <div class="vbc-small-metric-label">Rivalité la plus fréquente</div>
            <div class="vbc-small-metric-value">{top_rivalry}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c4.metric("Victoire meilleur PR", pct(filtered["BetterPRWinRate"].mean()))

    left, right = st.columns(2)
    with left:
        top = filtered.sort_values("Matches", ascending=False).head(15)
        fig = px.bar(
            top.sort_values("Matches"),
            x="Matches",
            y="Rivalry",
            orientation="h",
            title="Rivalités les plus fréquentes",
            labels=labels_fr(),
            hover_data=["Player1Wins", "Player2Wins", "Player1AvgPR", "Player2AvgPR", "BetterPRWinRate"],
        )
        safe_plotly_chart(fig, "rivalries_top_matches")
    with right:
        balanced = filtered.sort_values(["BalanceScore", "Matches"], ascending=[True, False]).head(15)
        fig = px.bar(
            balanced.sort_values("Player1WinRate"),
            x="Player1WinRate",
            y="Rivalry",
            orientation="h",
            title="Rivalités les plus équilibrées",
            labels=labels_fr({"Player1WinRate": "Part des victoires du joueur 1"}),
            hover_data=["Matches", "Player1Wins", "Player2Wins", "AvgPRDiff"],
        )
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        safe_plotly_chart(fig, "rivalries_balanced")

    st.markdown("### Détail d'une rivalité")
    rivalry_options = filtered["Rivalry"].tolist()
    selected = st.selectbox("Choisir une rivalité", options=rivalry_options)
    detail = filtered[filtered["Rivalry"].eq(selected)].iloc[0]
    player1, player2 = detail["Player1"], detail["Player2"]

    d1, d2, d3, d4, d5 = st.columns(5)
    d1.metric("Confrontations", num(detail["Matches"]))
    d2.metric(f"Victoires {player1}", num(detail["Player1Wins"]))
    d3.metric(f"Victoires {player2}", num(detail["Player2Wins"]))
    d4.metric("Écart PR moyen", num(detail["AvgPRDiff"], 2))
    d5.metric("Meilleur PR gagne", pct(detail["BetterPRWinRate"]))

    selected_matches = pairs[
        ((pairs["PlayerA"].eq(player1)) & (pairs["PlayerB"].eq(player2)))
        | ((pairs["PlayerA"].eq(player2)) & (pairs["PlayerB"].eq(player1)))
    ].copy()
    selected_matches = selected_matches.sort_values(["TournamentDate", "Round", "MatchID"]).reset_index(drop=True)
    selected_matches["Rencontre"] = np.arange(1, len(selected_matches) + 1)
    selected_matches["Libellé"] = selected_matches["TournamentDate"].dt.strftime("%Y-%m-%d") + " • R" + selected_matches["Round"].astype(str)

    left, right = st.columns(2)
    with left:
        outcome = pd.DataFrame(
            {"Joueur": [player1, player2], "Victoires": [detail["Player1Wins"], detail["Player2Wins"]]}
        )
        fig = px.pie(
            outcome,
            names="Joueur",
            values="Victoires",
            hole=0.42,
            title="Répartition des victoires dans ce face-à-face",
        )
        fig.update_traces(textposition="inside", textinfo="percent+label")
        safe_plotly_chart(fig, "rivalries_selected_win_split")
    with right:
        long_pr = []
        for _, row in selected_matches.iterrows():
            long_pr.append({"Rencontre": row["Rencontre"], "Libellé": row["Libellé"], "Joueur": row["PlayerA"], "PR": row["PlayerA_PR"]})
            long_pr.append({"Rencontre": row["Rencontre"], "Libellé": row["Libellé"], "Joueur": row["PlayerB"], "PR": row["PlayerB_PR"]})
        long_pr = pd.DataFrame(long_pr)
        fig = px.line(
            long_pr,
            x="Rencontre",
            y="PR",
            color="Joueur",
            markers=True,
            title="PR des joueurs au fil des confrontations",
            hover_data=["Libellé"],
            labels={"PR": "PR", "Rencontre": "Rencontre"},
        )
        safe_plotly_chart(fig, "rivalries_selected_pr_timeline")

    with st.expander("Voir la table des rivalités"):
        display = filtered.copy()
        for col in ["FirstDate", "LastDate"]:
            if col in display.columns:
                display[col] = pd.to_datetime(display[col], errors="coerce").dt.date
        st.dataframe(display_for_ui(display), use_container_width=True, hide_index=True)
        st.download_button(
            "Télécharger les rivalités CSV",
            data=csv_bytes(display),
            file_name="dashboard_rivalries_filtered.csv",
            mime="text/csv",
        )

    with st.expander("Voir les matchs de la rivalité sélectionnée"):
        display = selected_matches.copy()
        if "TournamentDate" in display.columns:
            display["TournamentDate"] = display["TournamentDate"].dt.date
        st.dataframe(display_for_ui(display), use_container_width=True, hide_index=True)





def auc_rank_score(y_true: pd.Series, y_score: pd.Series) -> float:
    clean = pd.DataFrame({"y": y_true, "score": y_score}).replace([np.inf, -np.inf], np.nan).dropna()
    if clean.empty or clean["y"].nunique() < 2:
        return np.nan
    ranks = clean["score"].rank(method="average")
    n_pos = int(clean["y"].sum())
    n_neg = len(clean) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    rank_sum_pos = ranks[clean["y"].eq(1)].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def build_field_strength(matches: pd.DataFrame, players_reference: pd.DataFrame | None = None) -> pd.DataFrame:
    if matches.empty:
        return pd.DataFrame()
    m = matches.copy()
    if players_reference is not None and not players_reference.empty and {"PlayerName", "AvgPR"}.issubset(players_reference.columns):
        ref = players_reference[["PlayerName", "AvgPR"]].rename(columns={"AvgPR": "OverallAvgPR"})
        m = m.merge(ref, on="PlayerName", how="left")
    else:
        m["OverallAvgPR"] = m.groupby("PlayerName")["PR"].transform("mean")
    if "VenueGroup" not in m.columns:
        m["VenueGroup"] = m["TournamentDate"].apply(derive_venue_group)
    if "Venue" not in m.columns:
        m["Venue"] = m["VenueGroup"]
    strength = (
        m.groupby(["TournamentDate", "TournamentFile"], as_index=False)
        .agg(
            Players=("PlayerName", "nunique"),
            PlayerRows=("MatchID", "count"),
            FieldAvgPR=("OverallAvgPR", "mean"),
            FieldMedianPR=("OverallAvgPR", "median"),
            TournamentAvgPR=("PR", "mean"),
            EliteShare=("OverallAvgPR", lambda s: (s < 4.5).mean()),
            M3PlusShare=("OverallAvgPR", lambda s: (s < 6.5).mean()),
            AdvancedShare=("OverallAvgPR", lambda s: (s < 8.5).mean()),
            Venue=("Venue", "first"),
            VenueGroup=("VenueGroup", "first"),
        )
        .sort_values("TournamentDate")
    )
    strength["TournamentLabel"] = strength["TournamentDate"].dt.strftime("%Y-%m-%d")
    strength["FieldStrengthIndex"] = (
        -strength["FieldAvgPR"].rank(pct=True)
        + strength["M3PlusShare"].rank(pct=True)
        + strength["EliteShare"].rank(pct=True)
    )
    return strength


def build_expected_win_model(matches: pd.DataFrame, players_reference: pd.DataFrame | None = None) -> pd.DataFrame:
    if matches.empty or "OpponentName" not in matches.columns:
        return pd.DataFrame()
    m = matches.copy()
    if players_reference is not None and not players_reference.empty and {"PlayerName", "AvgPR"}.issubset(players_reference.columns):
        ref = players_reference[["PlayerName", "AvgPR"]].rename(columns={"AvgPR": "OverallAvgPR"})
    else:
        ref = build_player_stats(m)[["PlayerName", "AvgPR"]].rename(columns={"AvgPR": "OverallAvgPR"})
    opp = ref.rename(columns={"PlayerName": "OpponentName", "OverallAvgPR": "OpponentOverallAvgPR"})
    m = m.merge(ref, on="PlayerName", how="left").merge(opp, on="OpponentName", how="left")
    m["PRAdvantage"] = m["OpponentOverallAvgPR"] - m["OverallAvgPR"]
    clean = m[["Victory", "PRAdvantage"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(clean) >= 30 and clean["Victory"].nunique() > 1 and clean["PRAdvantage"].nunique() > 1:
        try:
            model = sm.Logit(clean["Victory"].astype(float), sm.add_constant(clean[["PRAdvantage"]].astype(float))).fit(disp=False)
            m["ExpectedWinProb"] = model.predict(sm.add_constant(m[["PRAdvantage"]].astype(float), has_constant="add"))
        except Exception:
            m["ExpectedWinProb"] = 1 / (1 + np.exp(-0.16 * m["PRAdvantage"].astype(float)))
    else:
        m["ExpectedWinProb"] = 1 / (1 + np.exp(-0.16 * m["PRAdvantage"].astype(float)))
    return m


def build_deep_player_metrics(matches: pd.DataFrame, pairs: pd.DataFrame, players_reference: pd.DataFrame | None = None, bmab: pd.DataFrame | None = None) -> pd.DataFrame:
    if matches.empty:
        return pd.DataFrame()
    m = matches.copy()
    if "VenueGroup" not in m.columns:
        m["VenueGroup"] = m["TournamentDate"].apply(derive_venue_group)

    expected = build_expected_win_model(m, players_reference)
    expected_summary = pd.DataFrame()
    if not expected.empty and "ExpectedWinProb" in expected.columns:
        expected_summary = (
            expected.groupby("PlayerName", as_index=False)
            .agg(ExpectedWins=("ExpectedWinProb", "sum"), ExpectedWinRate=("ExpectedWinProb", "mean"))
        )

    rows: list[dict[str, object]] = []
    for player, df in m.groupby("PlayerName"):
        df = df.sort_values(["TournamentDate", "Round"])
        tournament_pr = (
            df.groupby(["TournamentDate", "TournamentFile"], as_index=False)
            .agg(AvgPR=("PR", "mean"), Matches=("MatchID", "count"), Wins=("Victory", "sum"))
            .sort_values("TournamentDate")
        )
        recent = tournament_pr.tail(3)
        avg_pr = df["PR"].mean()
        pr_std = df["PR"].std()
        recent_pr = recent["AvgPR"].mean() if not recent.empty else np.nan
        first_pr = tournament_pr.iloc[0]["AvgPR"] if len(tournament_pr) else np.nan
        latest_pr = tournament_pr.iloc[-1]["AvgPR"] if len(tournament_pr) else np.nan
        slope = np.nan
        p_slope = np.nan
        if len(tournament_pr) >= 3:
            x = np.arange(1, len(tournament_pr) + 1)
            y = tournament_pr["AvgPR"].astype(float).values
            if np.isfinite(y).all() and len(set(y)) > 1:
                slope, _, _, p_slope, _ = stats.linregress(x, y)

        early_pr = df.loc[df["Round"].isin([1, 2]), "PR"].mean()
        late_pr = df.loc[df["Round"].ge(3), "PR"].mean()
        fatigue_delta = late_pr - early_pr if pd.notna(early_pr) and pd.notna(late_pr) else np.nan

        cafes_pr = df.loc[df["VenueGroup"].eq("Cafés"), "PR"].mean()
        galerie_pr = df.loc[df["VenueGroup"].eq("Galerie Loubat"), "PR"].mean()
        venue_delta = galerie_pr - cafes_pr if pd.notna(cafes_pr) and pd.notna(galerie_pr) else np.nan

        crash_threshold = avg_pr + 1.5 * pr_std if pd.notna(pr_std) else np.nan
        peak_threshold = avg_pr - 1.5 * pr_std if pd.notna(pr_std) else np.nan
        crash_count = int((df["PR"] > crash_threshold).sum()) if pd.notna(crash_threshold) else 0
        peak_count = int((df["PR"] < peak_threshold).sum()) if pd.notna(peak_threshold) else 0

        opponent_avg = np.nan
        if players_reference is not None and not players_reference.empty and {"PlayerName", "AvgPR"}.issubset(players_reference.columns):
            opp_ref = players_reference[["PlayerName", "AvgPR"]].rename(columns={"PlayerName": "OpponentName", "AvgPR": "OpponentOverallAvgPR"})
            opp_df = df.merge(opp_ref, on="OpponentName", how="left")
            opponent_avg = opp_df["OpponentOverallAvgPR"].mean()

        rows.append(
            {
                "PlayerName": player,
                "TournamentsPlayed": df["TournamentDate"].nunique(),
                "MatchesPlayed": len(df),
                "Wins": df["Victory"].sum(),
                "WinRate": df["Victory"].mean(),
                "AvgPR": avg_pr,
                "MedianPR": df["PR"].median(),
                "PRStd": pr_std,
                "PRIQR": df["PR"].quantile(0.75) - df["PR"].quantile(0.25),
                "BestPR": df["PR"].min(),
                "WorstPR": df["PR"].max(),
                "RecentPR": recent_pr,
                "RecentDelta": recent_pr - avg_pr if pd.notna(recent_pr) and pd.notna(avg_pr) else np.nan,
                "FirstTournamentPR": first_pr,
                "LatestTournamentPR": latest_pr,
                "ImprovementFirstToLatest": first_pr - latest_pr if pd.notna(first_pr) and pd.notna(latest_pr) else np.nan,
                "SlopePRPerTournament": slope,
                "PValueSlope": p_slope,
                "FatigueDelta": fatigue_delta,
                "VenueDelta": venue_delta,
                "CrashCount": crash_count,
                "PeakCount": peak_count,
                "CrashRate": crash_count / len(df) if len(df) else np.nan,
                "PeakRate": peak_count / len(df) if len(df) else np.nan,
                "OpponentAvgPR": opponent_avg,
                "TotalDecisions": df["Decisions"].sum(),
                "AvgDecisions": df["Decisions"].mean(),
            }
        )
    player_metrics = pd.DataFrame(rows)
    if player_metrics.empty:
        return player_metrics

    global_opp_avg = player_metrics["OpponentAvgPR"].mean()
    player_metrics["DifficultyIndex"] = global_opp_avg - player_metrics["OpponentAvgPR"]
    player_metrics["AdjustedPR"] = player_metrics["AvgPR"] - 0.15 * player_metrics["DifficultyIndex"]

    if not expected_summary.empty:
        player_metrics = player_metrics.merge(expected_summary, on="PlayerName", how="left")
        player_metrics["WinsAboveExpected"] = player_metrics["Wins"] - player_metrics["ExpectedWins"]
    else:
        player_metrics["ExpectedWins"] = np.nan
        player_metrics["ExpectedWinRate"] = np.nan
        player_metrics["WinsAboveExpected"] = np.nan

    player_metrics["OverallPRCategory"] = pd.cut(player_metrics["AvgPR"], bins=PR_BINS, labels=PR_LABELS, right=False, include_lowest=True)

    if bmab is not None and not bmab.empty and "PlayerName" in bmab.columns:
        keep = [c for c in ["PlayerName", "BMABName", "BMABNo", "BMABTitle", "BMABLast300PR", "BMABExperiencePoints", "BMABRating", "BMABMatched", "ManualValidated"] if c in bmab.columns]
        player_metrics = player_metrics.merge(bmab[keep], on="PlayerName", how="left")
        if "BMABLast300PR" in player_metrics.columns:
            player_metrics["VBCMinusBMABLast300PR"] = player_metrics["AvgPR"] - pd.to_numeric(player_metrics["BMABLast300PR"], errors="coerce")
    return player_metrics


def fit_winner_prediction_model(pairs: pd.DataFrame) -> tuple[object | None, pd.DataFrame, pd.DataFrame]:
    if pairs.empty:
        return None, pd.DataFrame(), pd.DataFrame()
    p = pairs.copy()
    if "VenueGroup" not in p.columns and "TournamentDate" in p.columns:
        p["VenueGroup"] = p["TournamentDate"].apply(derive_venue_group)
    p["VenueGalerie"] = (p.get("VenueGroup", pd.Series(index=p.index, dtype=object)) == "Galerie Loubat").astype(int)
    if "RoundsPlayed" not in p.columns and "TournamentFile" in p.columns:
        p["RoundsPlayed"] = p.groupby("TournamentFile")["Round"].transform("max") if "Round" in p.columns else np.nan
    p["AvgDecisionsPair"] = p[["PlayerA_Decisions", "PlayerB_Decisions"]].mean(axis=1)
    p["PRDiff"] = pd.to_numeric(p["PR_Difference_Abs"], errors="coerce")
    p["Target"] = pd.to_numeric(p["BetterPRWon"], errors="coerce")
    features = ["PRDiff", "AvgDecisionsPair", "Round", "VenueGalerie", "RoundsPlayed"]
    model_df = p[["Target"] + features].replace([np.inf, -np.inf], np.nan).dropna().copy()
    if len(model_df) < 50 or model_df["Target"].nunique() < 2:
        return None, model_df, pd.DataFrame()
    usable = [f for f in features if model_df[f].nunique() > 1]
    X = sm.add_constant(model_df[usable].astype(float), has_constant="add")
    y = model_df["Target"].astype(float)
    try:
        model = sm.Logit(y, X).fit(disp=False)
        pred = model.predict(X)
        auc = auc_rank_score(y, pred)
        coef = coefficient_table(model, logistic=True)
        coef["AUC"] = auc
        # Standardized importance based on absolute standardized coefficient.
        importance_rows = []
        for term in usable:
            importance_rows.append(
                {
                    "Feature": term,
                    "Coefficient": model.params.get(term, np.nan),
                    "Std": model_df[term].std(),
                    "StdImportance": abs(model.params.get(term, np.nan) * model_df[term].std()),
                }
            )
        importance = pd.DataFrame(importance_rows).sort_values("StdImportance", ascending=False)
        return model, model_df.assign(Predicted=pred), importance
    except Exception:
        return None, model_df, pd.DataFrame()




def predict_better_pr_win_probability(model, scenario: dict[str, float]) -> float:
    if model is None:
        return np.nan
    exog_names = list(getattr(model.model, "exog_names", []))
    row = {}
    for name in exog_names:
        if name == "const":
            row[name] = 1.0
        else:
            row[name] = float(scenario.get(name, 0.0))
    try:
        return float(model.predict(pd.DataFrame([row], columns=exog_names)).iloc[0])
    except Exception:
        return np.nan


def scenario_probability_curve(model, base_scenario: dict[str, float], variable: str, values: list[float]) -> pd.DataFrame:
    rows = []
    for value in values:
        scenario = dict(base_scenario)
        scenario[variable] = value
        rows.append({"Variable": variable, "Value": value, "Probability": predict_better_pr_win_probability(model, scenario)})
    return pd.DataFrame(rows)


def normalize_person_name(name: str) -> str:
    if pd.isna(name):
        return ""
    txt = str(name).strip().lower()
    txt = unicodedata.normalize("NFKD", txt)
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    txt = re.sub(r"[^a-z0-9 ]+", " ", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def clean_bmab_number(value):
    if pd.isna(value):
        return np.nan
    txt = str(value).replace(",", "").strip()
    txt = re.sub(r"[^0-9.\-]+", "", txt)
    return pd.to_numeric(txt, errors="coerce")


def normalize_bmab_ratings_table(ratings: pd.DataFrame) -> pd.DataFrame:
    if ratings is None or ratings.empty:
        return pd.DataFrame()

    ratings = ratings.copy()
    ratings.columns = [str(c).strip() for c in ratings.columns]

    rename: dict[str, str] = {}
    for col in ratings.columns:
        c = str(col).strip().lower()
        if c == "name" or c.endswith(" name") or c in ["player", "player name"]:
            rename[col] = "BMABName"
        elif "bmab no" in c or "registration" in c:
            rename[col] = "BMABNo"
        elif "title" in c:
            rename[col] = "BMABTitle"
        elif "country" in c:
            rename[col] = "BMABCountry"
        elif "last 300" in c and "pr" in c:
            rename[col] = "BMABLast300PR"
        elif "bmab" in c and ("experience" in c or "exp" in c):
            rename[col] = "BMABExperiencePoints"
        elif c == "rating" or "rating" == c.split(".")[-1]:
            rename[col] = "BMABRating"
        elif c == "experience":
            rename[col] = "BMABExperience"
    ratings = ratings.rename(columns=rename)

    if "BMABName" not in ratings.columns:
        object_cols = [c for c in ratings.columns if ratings[c].dtype == "object"]
        if object_cols:
            candidate = max(object_cols, key=lambda c: ratings[c].astype(str).str.len().mean())
            ratings = ratings.rename(columns={candidate: "BMABName"})

    if "BMABName" not in ratings.columns:
        return pd.DataFrame()

    for col in ["BMABLast300PR", "BMABExperiencePoints", "BMABRating", "BMABExperience"]:
        if col in ratings.columns:
            ratings[col] = ratings[col].map(clean_bmab_number)

    keep = ["BMABName", "BMABNo", "BMABTitle", "BMABCountry", "BMABLast300PR", "BMABExperiencePoints", "BMABRating", "BMABExperience"]
    for col in keep:
        if col not in ratings.columns:
            ratings[col] = np.nan

    ratings = ratings[keep].dropna(subset=["BMABName"]).copy()
    ratings["NameNorm"] = ratings["BMABName"].map(normalize_person_name)
    ratings = ratings[ratings["NameNorm"].ne("")]
    return ratings


@st.cache_data(ttl=24 * 60 * 60, show_spinner=False)
def fetch_bmab_ratings_table() -> pd.DataFrame:
    url = "https://bgmastersab.com/ratings"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9,fr;q=0.8",
    }
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        html_text = response.read().decode("utf-8", errors="replace")

    tables = pd.read_html(io.StringIO(html_text))
    if not tables:
        return pd.DataFrame()

    ratings = max(tables, key=len).copy()
    return normalize_bmab_ratings_table(ratings)


def match_vbc_players_to_bmab(players_reference: pd.DataFrame, ratings: pd.DataFrame, cutoff: float = 0.88) -> pd.DataFrame:
    if players_reference is None or players_reference.empty or ratings.empty:
        return pd.DataFrame()

    names = sorted(players_reference["PlayerName"].dropna().unique().tolist())
    by_norm = ratings.drop_duplicates("NameNorm").set_index("NameNorm", drop=False)
    bmab_norms = ratings["NameNorm"].dropna().unique().tolist()
    rows: list[dict[str, object]] = []

    for player in names:
        norm = normalize_person_name(player)
        matched = False
        confidence = np.nan
        bmab_row = None

        if norm in by_norm.index:
            bmab_row = by_norm.loc[norm]
            matched = True
            confidence = 1.0
        else:
            candidates = difflib.get_close_matches(norm, bmab_norms, n=1, cutoff=cutoff)
            if candidates:
                bmab_row = by_norm.loc[candidates[0]]
                matched = True
                confidence = difflib.SequenceMatcher(None, norm, candidates[0]).ratio()

        rows.append(
            {
                "PlayerName": player,
                "BMABName": bmab_row.get("BMABName", "") if matched else "",
                "BMABNo": bmab_row.get("BMABNo", "") if matched else "",
                "BMABTitle": bmab_row.get("BMABTitle", "") if matched else "",
                "BMABCountry": bmab_row.get("BMABCountry", "") if matched else "",
                "BMABLast300PR": bmab_row.get("BMABLast300PR", np.nan) if matched else np.nan,
                "BMABExperiencePoints": bmab_row.get("BMABExperiencePoints", np.nan) if matched else np.nan,
                "BMABRating": bmab_row.get("BMABRating", np.nan) if matched else np.nan,
                "BMABExperience": bmab_row.get("BMABExperience", np.nan) if matched else np.nan,
                "BMABMatched": bool(matched),
                "MatchConfidence": confidence,
                "ManualValidated": bool(matched and confidence >= 0.98),
                "BMABSourceURL": "https://bgmastersab.com/ratings" if matched else "",
            }
        )

    return pd.DataFrame(rows)



def tab_performance_plus(matches: pd.DataFrame, pairs: pd.DataFrame, players_reference: pd.DataFrame, bmab: pd.DataFrame) -> None:
    st.subheader("Performance+")
    st.caption(
        "Analyses avancées orientées décision : force du plateau, classement ajusté, régularité, forme récente, sensibilité individuelle, performance attendue et modèle prédictif."
    )
    if matches.empty:
        st.warning("Aucune donnée ne correspond aux filtres.")
        return

    player_metrics = build_deep_player_metrics(matches, pairs, players_reference, bmab)
    field_strength = build_field_strength(matches, players_reference)

    field_tab, adjusted_tab, consistency_tab, sensitivity_tab, expected_tab, model_tab, bmab_tab = st.tabs(
        [
            "Force du plateau",
            "Classement ajusté",
            "Régularité & forme",
            "Sensibilités",
            "Attendu vs réel",
            "Modèle prédictif",
            "BMAB",
        ]
    )

    with field_tab:
        st.markdown("### Force du plateau par tournoi")
        st.caption("La force du plateau est mesurée par le PR moyen global des participants, la part de joueurs < 6.5 et la part de joueurs < 4.5.")
        if field_strength.empty:
            st.info("Pas assez de données pour calculer la force du plateau.")
        else:
            c1, c2 = st.columns(2)
            with c1:
                fig = px.line(
                    field_strength,
                    x="TournamentLabel",
                    y="FieldAvgPR",
                    color="VenueGroup",
                    markers=True,
                    title="PR moyen global des participants par tournoi",
                    labels=labels_fr({"TournamentLabel": "Tournoi", "FieldAvgPR": "PR moyen du plateau"}),
                )
                fig.update_yaxes(autorange="reversed")
                safe_plotly_chart(fig, "perf_field_avg_pr")
            with c2:
                fig = px.bar(
                    field_strength,
                    x="TournamentLabel",
                    y="M3PlusShare",
                    color="VenueGroup",
                    text=field_strength["M3PlusShare"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
                    title="Part de joueurs M3 ou plus forts (PR < 6.5)",
                    labels=labels_fr({"TournamentLabel": "Tournoi", "M3PlusShare": "Part PR < 6.5"}),
                )
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
                safe_plotly_chart(fig, "perf_field_m3_share")
            st.dataframe(display_for_ui(field_strength), use_container_width=True, hide_index=True)

    with adjusted_tab:
        st.markdown("### Classement ajusté par difficulté d'opposition")
        st.caption(
            "Le PR ajusté corrige légèrement le PR moyen selon la difficulté moyenne des adversaires. "
            "Ce n'est pas un rating officiel, mais un indicateur exploratoire de contexte."
        )
        if player_metrics.empty:
            st.info("Pas assez de données.")
        else:
            min_m = st.slider("Matchs minimum pour classement ajusté", 1, int(player_metrics["MatchesPlayed"].max()), 5, key="perf_adj_min_matches")
            ranked = player_metrics[player_metrics["MatchesPlayed"].ge(min_m)].sort_values("AdjustedPR").head(25)
            fig = px.bar(
                ranked.sort_values("AdjustedPR", ascending=False),
                x="AdjustedPR",
                y="PlayerName",
                orientation="h",
                color="DifficultyIndex",
                title="Top joueurs par PR ajusté",
                labels=labels_fr({"AdjustedPR": "PR ajusté", "DifficultyIndex": "Difficulté opposition"}),
                hover_data=["AvgPR", "OpponentAvgPR", "MatchesPlayed", "WinRate"],
            )
            fig.update_xaxes(autorange="reversed")
            safe_plotly_chart(fig, "perf_adjusted_rank")
            st.dataframe(display_for_ui(ranked), use_container_width=True, hide_index=True)

    with consistency_tab:
        st.markdown("### Régularité, forme récente, crashs et pics")
        if player_metrics.empty:
            st.info("Pas assez de données.")
        else:
            col1, col2 = st.columns(2)
            with col1:
                fig = px.scatter(
                    player_metrics,
                    x="AvgPR",
                    y="PRStd",
                    size="MatchesPlayed",
                    color="OverallPRCategory",
                    hover_name="PlayerName",
                    title="Niveau moyen vs régularité",
                    labels=labels_fr({"AvgPR": "PR moyen", "PRStd": "Écart-type PR"}),
                    category_orders={"OverallPRCategory": PR_CATEGORY_ORDER},
                )
                safe_plotly_chart(fig, "perf_consistency_scatter")
            with col2:
                form = player_metrics[player_metrics["MatchesPlayed"].ge(5)].sort_values("RecentDelta").head(25)
                fig = px.bar(
                    form.sort_values("RecentDelta", ascending=False),
                    x="RecentDelta",
                    y="PlayerName",
                    orientation="h",
                    title="Forme récente : PR 3 derniers tournois vs PR global",
                    labels=labels_fr({"RecentDelta": "PR récent − PR global"}),
                    hover_data=["RecentPR", "AvgPR", "TournamentsPlayed"],
                )
                fig.add_vline(x=0, line_dash="dash")
                safe_plotly_chart(fig, "perf_recent_form")
            cols = ["PlayerName", "MatchesPlayed", "AvgPR", "PRStd", "PRIQR", "RecentPR", "RecentDelta", "CrashCount", "CrashRate", "PeakCount", "PeakRate"]
            st.dataframe(display_for_ui(player_metrics[cols].sort_values(["PRStd", "MatchesPlayed"], ascending=[True, False])), use_container_width=True, hide_index=True)

    with sensitivity_tab:
        st.markdown("### Sensibilité individuelle au lieu et à la fatigue")
        if player_metrics.empty:
            st.info("Pas assez de données.")
        else:
            col1, col2 = st.columns(2)
            with col1:
                venue_sens = player_metrics.dropna(subset=["VenueDelta"]).sort_values("VenueDelta")
                fig = px.bar(
                    venue_sens,
                    x="VenueDelta",
                    y="PlayerName",
                    orientation="h",
                    title="Delta lieu par joueur : Galerie − Cafés",
                    labels=labels_fr({"VenueDelta": "Delta PR Galerie − Cafés"}),
                    hover_data=["AvgPR", "MatchesPlayed"],
                )
                fig.add_vline(x=0, line_dash="dash")
                safe_plotly_chart(fig, "perf_venue_sensitivity")
            with col2:
                fatigue = player_metrics.dropna(subset=["FatigueDelta"]).sort_values("FatigueDelta")
                fig = px.bar(
                    fatigue,
                    x="FatigueDelta",
                    y="PlayerName",
                    orientation="h",
                    title="Delta fatigue : rondes 3+ − rondes 1-2",
                    labels=labels_fr({"FatigueDelta": "Delta PR fin de journée − début"}),
                    hover_data=["AvgPR", "MatchesPlayed"],
                )
                fig.add_vline(x=0, line_dash="dash")
                safe_plotly_chart(fig, "perf_fatigue_sensitivity")
            st.caption("Valeur négative = meilleure performance dans le contexte de droite (Galerie ou fin de journée).")
            st.dataframe(display_for_ui(player_metrics[["PlayerName", "MatchesPlayed", "VenueDelta", "FatigueDelta", "AvgPR", "WinRate"]]), use_container_width=True, hide_index=True)

    with expected_tab:
        st.markdown("### Performance attendue vs performance réelle")
        st.caption("Le taux attendu est estimé à partir de l'avantage de PR global sur l'adversaire. L'écart réel-attendu aide à repérer la surperformance compétitive.")
        if player_metrics.empty or "ExpectedWinRate" not in player_metrics.columns:
            st.info("Pas assez de données.")
        else:
            expected = player_metrics.dropna(subset=["ExpectedWinRate", "WinRate"]).copy()
            expected["WinRateDelta"] = expected["WinRate"] - expected["ExpectedWinRate"]
            fig = px.scatter(
                expected,
                x="ExpectedWinRate",
                y="WinRate",
                size="MatchesPlayed",
                color="OverallPRCategory",
                hover_name="PlayerName",
                hover_data=["WinsAboveExpected", "AvgPR", "OpponentAvgPR"],
                title="Taux de victoire réel vs attendu",
                labels=labels_fr({"ExpectedWinRate": "Taux attendu", "WinRate": "Taux réel"}),
                category_orders={"OverallPRCategory": PR_CATEGORY_ORDER},
            )
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Réel = attendu", line=dict(dash="dash")))
            fig.update_xaxes(tickformat=".0%", range=[0, 1])
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            safe_plotly_chart(fig, "perf_expected_actual")
            table = expected.sort_values("WinsAboveExpected", ascending=False)
            st.dataframe(display_for_ui(table[["PlayerName", "MatchesPlayed", "WinRate", "ExpectedWinRate", "WinsAboveExpected", "AvgPR", "OpponentAvgPR"]]), use_container_width=True, hide_index=True)

    with model_tab:
        st.markdown("### Modèle prédictif interactif : le meilleur PR gagne-t-il ?")
        st.caption(
            "Modèle logistique exploratoire sur les matchs reconstruits. Les sliders ci-dessous permettent de simuler l'effet des facteurs sur la probabilité que le joueur avec le meilleur PR gagne."
        )
        ok_pairs = pairs.copy()
        if "QualityStatus" in ok_pairs.columns:
            ok_pairs = ok_pairs[ok_pairs["QualityStatus"].eq("OK")]
        model, model_df, importance = fit_winner_prediction_model(ok_pairs)
        if model is None:
            st.info("Pas assez de données ou variance insuffisante pour ajuster le modèle prédictif.")
        else:
            auc = auc_rank_score(model_df["Target"], model_df["Predicted"])
            c1, c2, c3 = st.columns(3)
            c1.metric("Observations", num(len(model_df)))
            c2.metric("AUC", num(auc, 3))
            c3.metric("Taux base", pct(model_df["Target"].mean()))

            st.markdown("#### Simulateur de scénario")
            sim1, sim2, sim3 = st.columns(3)
            with sim1:
                pr_diff_default = float(np.nanmedian(model_df["PRDiff"])) if "PRDiff" in model_df.columns else 2.0
                pr_diff = st.slider("Écart de PR", 0.0, float(max(15.0, model_df["PRDiff"].max() if "PRDiff" in model_df.columns else 15.0)), pr_diff_default, 0.25)
                round_value = st.slider("Ronde", 1, 5, int(round(np.nanmedian(model_df["Round"]))) if "Round" in model_df.columns else 3)
            with sim2:
                dec_default = float(np.nanmedian(model_df["AvgDecisionsPair"])) if "AvgDecisionsPair" in model_df.columns else 140.0
                decisions = st.slider("Décisions moyennes du match", 50.0, float(max(300.0, model_df["AvgDecisionsPair"].max() if "AvgDecisionsPair" in model_df.columns else 300.0)), dec_default, 5.0)
                rounds_played = st.select_slider("Format du tournoi", options=[3, 4, 5], value=int(round(np.nanmedian(model_df["RoundsPlayed"]))) if "RoundsPlayed" in model_df.columns and pd.notna(np.nanmedian(model_df["RoundsPlayed"])) else 5)
            with sim3:
                venue_choice = st.selectbox("Lieu", ["Cafés", "Galerie Loubat"], index=0)
                venue_galerie = 1 if venue_choice == "Galerie Loubat" else 0

            scenario = {
                "PRDiff": pr_diff,
                "AvgDecisionsPair": decisions,
                "Round": round_value,
                "VenueGalerie": venue_galerie,
                "RoundsPlayed": rounds_played,
            }
            probability = predict_better_pr_win_probability(model, scenario)
            st.metric("Probabilité prédite que le meilleur PR gagne", pct(probability))

            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100 if pd.notna(probability) else 0,
                    number={"suffix": "%"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#7EE7FF"},
                        "steps": [
                            {"range": [0, 50], "color": "rgba(255,255,255,0.08)"},
                            {"range": [50, 65], "color": "rgba(126,231,255,0.16)"},
                            {"range": [65, 100], "color": "rgba(139,124,255,0.20)"},
                        ],
                    },
                    title={"text": "Simulation du match"},
                )
            )
            gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
            safe_plotly_chart(gauge, "perf_model_scenario_gauge")

            st.markdown("#### Courbes de sensibilité")
            curve_col1, curve_col2 = st.columns(2)
            with curve_col1:
                pr_values = list(np.linspace(0, max(12, pr_diff + 4), 50))
                curve_pr = scenario_probability_curve(model, scenario, "PRDiff", pr_values)
                fig = px.line(
                    curve_pr,
                    x="Value",
                    y="Probability",
                    title="Effet simulé de l'écart PR",
                    labels={"Value": "Écart de PR", "Probability": "Probabilité meilleur PR gagne"},
                )
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
                fig.add_vline(x=pr_diff, line_dash="dash")
                safe_plotly_chart(fig, "perf_model_curve_prdiff")
            with curve_col2:
                decision_values = list(np.linspace(60, 280, 50))
                curve_dec = scenario_probability_curve(model, scenario, "AvgDecisionsPair", decision_values)
                fig = px.line(
                    curve_dec,
                    x="Value",
                    y="Probability",
                    title="Effet simulé de la longueur du match",
                    labels={"Value": "Décisions moyennes", "Probability": "Probabilité meilleur PR gagne"},
                )
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
                fig.add_vline(x=decisions, line_dash="dash")
                safe_plotly_chart(fig, "perf_model_curve_decisions")

            st.markdown("#### Importance des variables")
            if not importance.empty:
                fig = px.bar(
                    importance.sort_values("StdImportance"),
                    x="StdImportance",
                    y="Feature",
                    orientation="h",
                    title="Importance relative standardisée",
                    labels=labels_fr({"StdImportance": "Importance", "Feature": "Variable"}),
                )
                safe_plotly_chart(fig, "perf_model_importance")
                st.dataframe(display_for_ui(importance), use_container_width=True, hide_index=True)

            with st.expander("Comment lire le simulateur ?"):
                st.markdown(
                    """
- Le simulateur utilise les coefficients du modèle logistique ajusté sur les matchs reconstruits.
- La probabilité affichée est la probabilité que le joueur avec le meilleur PR gagne, pas la probabilité qu'un joueur précis gagne.
- Les courbes changent un facteur à la fois en gardant les autres sliders fixes.
- Le résultat est exploratoire : les matchs sont courts, bruités, et la variance naturelle du backgammon reste forte.
"""
                )

    with bmab_tab:
        tab_bmab(matches, pairs, players_reference, bmab)


def tab_bmab(matches: pd.DataFrame, pairs: pd.DataFrame, players_reference: pd.DataFrame, bmab: pd.DataFrame) -> None:
    st.markdown("### Enrichissement BMAB")
    st.caption(
        "Cette section compare les performances VBC aux données BMAB. Le fichier local `bmab_players.csv` peut rester vide au départ : "
        "tu peux soit lancer le script d'import, soit utiliser le bouton d'import live ci-dessous."
    )

    if bmab is None or bmab.empty:
        display_bmab = pd.DataFrame({"PlayerName": sorted(players_reference["PlayerName"].dropna().unique())}) if players_reference is not None and not players_reference.empty else pd.DataFrame()
    else:
        display_bmab = bmab.copy()

    numeric_cols = ["BMABLast300PR", "BMABExperiencePoints", "BMABRating", "BMABExperience", "MatchConfidence"]
    for col in numeric_cols:
        if col in display_bmab.columns:
            display_bmab[col] = pd.to_numeric(display_bmab[col], errors="coerce")

    if "BMABMatched" in display_bmab.columns:
        matched = display_bmab[display_bmab["BMABMatched"].astype(str).str.lower().isin(["true", "1", "yes"])]
    else:
        matched = display_bmab.dropna(subset=["BMABName"]) if "BMABName" in display_bmab.columns else pd.DataFrame()

    c1, c2, c3 = st.columns(3)
    c1.metric("Joueurs VBC dans fichier BMAB", num(display_bmab["PlayerName"].nunique() if "PlayerName" in display_bmab.columns else len(display_bmab)))
    c2.metric("Correspondances BMAB", num(len(matched)))
    c3.metric("Taux correspondance", pct(len(matched) / len(display_bmab) if len(display_bmab) else np.nan))

    import_tab, results_tab, audit_tab = st.tabs(["Importer BMAB", "Comparaison VBC vs BMAB", "Audit / fichier local"])

    with import_tab:
        st.markdown("#### Import live depuis BMAB")
        st.info(
            "Le fichier livré dans le ZIP est un modèle vide. Pour obtenir des valeurs, il faut importer la table publique BMAB puis valider les correspondances de noms."
        )
        st.code("python scripts/update_bmab_players.py", language="powershell")
        st.caption(
            "Alternative : clique sur le bouton ci-dessous. L'app essaiera de lire la table BMAB, de matcher les noms VBC, puis te proposera un CSV à télécharger."
        )

        cutoff = st.slider("Seuil fuzzy matching", 0.80, 1.00, 0.88, 0.01)
        if st.button("Importer maintenant depuis le site BMAB"):
            try:
                ratings = fetch_bmab_ratings_table()
                if ratings.empty:
                    st.error("Aucune table BMAB exploitable n'a été trouvée.")
                else:
                    live_bmab = match_vbc_players_to_bmab(players_reference, ratings, cutoff=cutoff)
                    st.success(f"Import terminé : {int(live_bmab['BMABMatched'].sum())} correspondances trouvées sur {len(live_bmab)} joueurs VBC.")
                    st.dataframe(display_for_ui(live_bmab), use_container_width=True, hide_index=True)
                    st.download_button(
                        "Télécharger bmab_players.csv mis à jour",
                        data=csv_bytes(live_bmab),
                        file_name="bmab_players.csv",
                        mime="text/csv",
                    )

                    if st.checkbox("Enregistrer aussi dans data/processed/bmab_players.csv sur cette machine"):
                        try:
                            live_bmab.to_csv(DATA_DIR / "bmab_players.csv", index=False)
                            st.success("Fichier local enregistré. Redémarre l'app pour recharger ces données partout.")
                        except Exception as exc:
                            st.error(f"Impossible d'écrire le fichier local : {exc}")
            except Exception as exc:
                st.error(f"Import BMAB impossible depuis l'app : {exc}")
                st.warning(
                    "Essaie alors la méthode PowerShell : `python scripts/update_bmab_players.py`. "
                    "Si cela échoue aussi, le site BMAB bloque peut-être l'accès automatisé ou la structure de la table a changé."
                )

    with results_tab:
        if matched.empty:
            st.warning(
                "Le fichier BMAB local est présent mais ne contient pas encore de correspondances validées. "
                "Utilise l'onglet `Importer BMAB`, puis remplace `data/processed/bmab_players.csv` par le fichier téléchargé."
            )
            return

        if players_reference is not None and not players_reference.empty and {"PlayerName", "AvgPR"}.issubset(players_reference.columns):
            merged = players_reference.merge(display_bmab, on="PlayerName", how="left")
            merged["BMABLast300PR"] = pd.to_numeric(merged.get("BMABLast300PR"), errors="coerce")
            merged["VBCMinusBMABLast300PR"] = merged["AvgPR"] - merged["BMABLast300PR"]
            matched_merged = merged.dropna(subset=["BMABLast300PR"]).copy()
            if matched_merged.empty:
                st.info("Des correspondances existent, mais aucune n'a de Last 300 PR exploitable.")
            else:
                col1, col2 = st.columns(2)
                with col1:
                    fig = px.scatter(
                        matched_merged,
                        x="BMABLast300PR",
                        y="AvgPR",
                        size="MatchesPlayed",
                        color="BMABTitle",
                        hover_name="PlayerName",
                        title="PR VBC vs Last 300 PR BMAB",
                        labels=labels_fr({"BMABLast300PR": "Last 300 PR BMAB", "AvgPR": "PR VBC moyen"}),
                    )
                    fig.update_yaxes(autorange="reversed")
                    fig.update_xaxes(autorange="reversed")
                    safe_plotly_chart(fig, "bmab_vbc_vs_last300")
                with col2:
                    fig = px.bar(
                        matched_merged.sort_values("VBCMinusBMABLast300PR"),
                        x="VBCMinusBMABLast300PR",
                        y="PlayerName",
                        orientation="h",
                        color="BMABTitle",
                        title="Écart PR VBC − Last 300 BMAB",
                        labels=labels_fr({"VBCMinusBMABLast300PR": "Écart PR"}),
                    )
                    fig.add_vline(x=0, line_dash="dash")
                    safe_plotly_chart(fig, "bmab_delta")
                st.dataframe(display_for_ui(matched_merged), use_container_width=True, hide_index=True)
        else:
            st.dataframe(display_for_ui(display_bmab), use_container_width=True, hide_index=True)

    with audit_tab:
        st.markdown("#### Fichier BMAB local")
        st.caption("Vérifie ici les correspondances incertaines, les accents et les homonymes. `ManualValidated=True` signifie que la ligne est considérée comme fiable.")
        st.dataframe(display_for_ui(display_bmab), use_container_width=True, hide_index=True)
        st.download_button(
            "Télécharger le fichier BMAB local actuel",
            data=csv_bytes(display_bmab),
            file_name="bmab_players_current.csv",
            mime="text/csv",
        )



def tab_venues(matches: pd.DataFrame, pairs: pd.DataFrame, venues: pd.DataFrame, players_reference: pd.DataFrame) -> None:
    st.subheader("Analyse approfondie des lieux")
    st.markdown(
        """
Cette page explore l'effet des lieux sur la performance : lieu exact, groupe de lieu, catégorie PR, ronde,
longueur des matchs, taux de victoire et comparaison à joueur comparable.

**Important :** le changement de lieu coïncide aussi avec une période différente de l'histoire des VBC. Les résultats ci-dessous
sont donc des associations exploratoires, pas une preuve causale que le lieu produit directement l'écart observé.
"""
    )

    if matches.empty:
        st.warning("Aucune donnée ne correspond aux filtres.")
        return

    m = matches.copy()
    p = pairs.copy()

    if "VenueGroup" not in m.columns:
        m["VenueGroup"] = m["TournamentDate"].apply(derive_venue_group)
    if "Venue" not in m.columns:
        m["Venue"] = m["VenueGroup"]
    if not p.empty:
        if "VenueGroup" not in p.columns:
            p["VenueGroup"] = p["TournamentDate"].apply(derive_venue_group)
        if "Venue" not in p.columns:
            p["Venue"] = p["VenueGroup"]

    if players_reference is not None and not players_reference.empty and {"PlayerName", "AvgPR"}.issubset(players_reference.columns):
        ref = players_reference[["PlayerName", "AvgPR", "TournamentsPlayed", "MatchesPlayed"]].rename(
            columns={"AvgPR": "OverallAvgPR", "TournamentsPlayed": "OverallTournamentsPlayed", "MatchesPlayed": "OverallMatchesPlayed"}
        )
    else:
        ref = build_player_stats(m)[["PlayerName", "AvgPR", "TournamentsPlayed", "MatchesPlayed"]].rename(
            columns={"AvgPR": "OverallAvgPR", "TournamentsPlayed": "OverallTournamentsPlayed", "MatchesPlayed": "OverallMatchesPlayed"}
        )
    ref["OverallPRCategory"] = pd.cut(ref["OverallAvgPR"], bins=PR_BINS, labels=PR_LABELS, right=False, include_lowest=True)
    m = m.merge(ref, on="PlayerName", how="left")
    m["OverallPRCategory"] = pd.Categorical(m["OverallPRCategory"], categories=PR_LABELS, ordered=True)

    if not p.empty:
        p["AvgDecisionsPair"] = p[["PlayerA_Decisions", "PlayerB_Decisions"]].mean(axis=1)
        p["PRDiff"] = pd.to_numeric(p["PR_Difference_Abs"], errors="coerce")

    st.markdown("### 1) Cartographie des lieux")
    if venues is not None and not venues.empty:
        venue_display = venues.copy()
        if "TournamentDate" in venue_display.columns:
            venue_display["TournamentDate"] = pd.to_datetime(venue_display["TournamentDate"], errors="coerce").dt.date
        st.dataframe(display_for_ui(venue_display.sort_values("TournamentDate")), use_container_width=True, hide_index=True)

    venue_summary = (
        m.groupby(["VenueGroup", "Venue"], as_index=False)
        .agg(
            Tournaments=("TournamentFile", "nunique"),
            Players=("PlayerName", "nunique"),
            PlayerRows=("MatchID", "count"),
            AvgPR=("PR", "mean"),
            MedianPR=("PR", "median"),
            AvgDecisions=("Decisions", "mean"),
            WinRate=("Victory", "mean"),
        )
        .sort_values(["VenueGroup", "Venue"])
    )
    if not p.empty:
        pair_summary = (
            p.groupby(["VenueGroup", "Venue"], as_index=False)
            .agg(
                PairMatches=("MatchID", "count"),
                BetterPRWinRate=("BetterPRWon", "mean"),
                AvgPRDiff=("PRDiff", "mean"),
                AvgDecisionsPair=("AvgDecisionsPair", "mean"),
            )
        )
        venue_summary = venue_summary.merge(pair_summary, on=["VenueGroup", "Venue"], how="left")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Lieux exacts", num(m["Venue"].nunique()))
    c2.metric("Groupes de lieu", num(m["VenueGroup"].nunique()))
    c3.metric("PR moyen cafés", num(m.loc[m["VenueGroup"].eq("Cafés"), "PR"].mean(), 2))
    c4.metric("PR moyen Galerie", num(m.loc[m["VenueGroup"].eq("Galerie Loubat"), "PR"].mean(), 2))

    st.dataframe(display_for_ui(venue_summary), use_container_width=True, hide_index=True)

    st.markdown("### 2) Performance par lieu et par niveau de joueur")
    left, right = st.columns(2)
    with left:
        fig = px.bar(
            venue_summary,
            x="Venue",
            y="AvgPR",
            color="VenueGroup",
            text=venue_summary["AvgPR"].map(lambda v: f"{v:.2f}" if pd.notna(v) else ""),
            title="PR moyen par lieu exact",
            labels=labels_fr({"Venue": "Lieu", "AvgPR": "PR moyen", "VenueGroup": "Groupe de lieu"}),
        )
        fig.update_yaxes(autorange="reversed")
        safe_plotly_chart(fig, "venues_avg_pr_exact")
    with right:
        cat_venue = (
            m.dropna(subset=["OverallPRCategory"])
            .groupby(["VenueGroup", "OverallPRCategory"], observed=False, as_index=False)
            .agg(AvgPR=("PR", "mean"), PlayerRows=("MatchID", "count"), Players=("PlayerName", "nunique"))
        )
        fig = px.bar(
            cat_venue,
            x="OverallPRCategory",
            y="AvgPR",
            color="VenueGroup",
            barmode="group",
            text=cat_venue["AvgPR"].map(lambda v: f"{v:.2f}" if pd.notna(v) else ""),
            title="PR moyen par catégorie globale et groupe de lieu",
            labels=labels_fr({"OverallPRCategory": "Catégorie PR globale", "AvgPR": "PR moyen", "VenueGroup": "Groupe de lieu"}),
            category_orders={"OverallPRCategory": PR_CATEGORY_ORDER},
        )
        fig.update_yaxes(autorange="reversed")
        safe_plotly_chart(fig, "venues_pr_by_category")

    st.markdown("### 3) Ronde, fatigue et longueur des matchs selon le lieu")
    col1, col2 = st.columns(2)
    with col1:
        round_venue = (
            m.groupby(["VenueGroup", "Round"], as_index=False)
            .agg(AvgPR=("PR", "mean"), AvgDecisions=("Decisions", "mean"), PlayerRows=("MatchID", "count"))
            .sort_values(["VenueGroup", "Round"])
        )
        fig = px.line(
            round_venue,
            x="Round",
            y="AvgPR",
            color="VenueGroup",
            markers=True,
            title="PR moyen par ronde et groupe de lieu",
            labels=labels_fr({"Round": "Ronde", "AvgPR": "PR moyen", "VenueGroup": "Groupe de lieu"}),
        )
        fig.add_vline(x=2.5, line_dash="dash", annotation_text="Pause déjeuner", annotation_position="top right")
        fig.update_yaxes(autorange="reversed")
        safe_plotly_chart(fig, "venues_round_pr")
    with col2:
        fig = px.line(
            round_venue,
            x="Round",
            y="AvgDecisions",
            color="VenueGroup",
            markers=True,
            title="Décisions moyennes par ronde et groupe de lieu",
            labels=labels_fr({"Round": "Ronde", "AvgDecisions": "Décisions moyennes", "VenueGroup": "Groupe de lieu"}),
        )
        fig.add_vline(x=2.5, line_dash="dash", annotation_text="Pause déjeuner", annotation_position="top right")
        safe_plotly_chart(fig, "venues_round_decisions")

    heat = (
        m.dropna(subset=["OverallPRCategory"])
        .groupby(["OverallPRCategory", "VenueGroup"], observed=False, as_index=False)
        .agg(AvgDecisions=("Decisions", "mean"), AvgPR=("PR", "mean"), PlayerRows=("MatchID", "count"))
    )
    pivot = heat.pivot(index="OverallPRCategory", columns="VenueGroup", values="AvgDecisions").reindex(index=PR_LABELS)
    if not pivot.dropna(how="all").empty:
        fig = px.imshow(
            pivot,
            text_auto=".1f",
            aspect="auto",
            title="Décisions moyennes par catégorie PR et groupe de lieu",
            labels=dict(x="Groupe de lieu", y="Catégorie PR globale", color="Décisions moyennes"),
        )
        safe_plotly_chart(fig, "venues_decisions_heatmap")

    st.markdown("### 4) Résultats de match par lieu")
    st.caption(
        "Pour éviter l'effet visuel trompeur d'un nuage de points sur une variable binaire 0/1, la relation écart PR → victoire est agrégée par tranches d'écart PR."
    )
    if p.empty:
        st.info("Aucun match reconstruit disponible avec les filtres actuels.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            pair_by_venue = (
                p.groupby("VenueGroup", as_index=False)
                .agg(
                    PairMatches=("MatchID", "count"),
                    BetterPRWinRate=("BetterPRWon", "mean"),
                    AvgPRDiff=("PRDiff", "mean"),
                    AvgDecisionsPair=("AvgDecisionsPair", "mean"),
                )
            )
            fig = px.bar(
                pair_by_venue,
                x="VenueGroup",
                y="BetterPRWinRate",
                text=pair_by_venue["BetterPRWinRate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
                title="Victoire du meilleur PR par groupe de lieu",
                labels=labels_fr({"VenueGroup": "Groupe de lieu", "BetterPRWinRate": "Taux de victoire du meilleur PR"}),
            )
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            safe_plotly_chart(fig, "venues_better_pr_win")
        with col2:
            binned = p.dropna(subset=["PRDiff", "BetterPRWon"]).copy()
            binned["PRDiffCategory"] = pd.cut(
                binned["PRDiff"],
                bins=PR_DIFF_BINS,
                labels=PR_DIFF_LABELS,
                right=False,
                include_lowest=True,
            )
            binned_stats = (
                binned.dropna(subset=["PRDiffCategory"])
                .groupby(["VenueGroup", "PRDiffCategory"], observed=False, as_index=False)
                .agg(
                    Matchs=("MatchID", "count"),
                    BetterPRWinRate=("BetterPRWon", "mean"),
                    AvgPRDiff=("PRDiff", "mean"),
                )
            )
            fig = px.bar(
                binned_stats,
                x="PRDiffCategory",
                y="BetterPRWinRate",
                color="VenueGroup",
                barmode="group",
                text=binned_stats["BetterPRWinRate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
                title="Victoire du meilleur PR par tranche d'écart PR",
                labels=labels_fr({
                    "PRDiffCategory": "Tranche d'écart PR",
                    "BetterPRWinRate": "Taux de victoire du meilleur PR",
                    "VenueGroup": "Groupe de lieu",
                }),
                hover_data=["Matchs", "AvgPRDiff"],
                category_orders={"PRDiffCategory": PR_DIFF_LABELS},
            )
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            safe_plotly_chart(fig, "venues_prdiff_binned_betterpr")
            st.caption(
                "Cette version est plus lisible que le scatter plot binaire : l'axe Y est un taux agrégé par tranche d'écart PR, pas une suite de points 0/1."
            )

    st.markdown("### 5) Comparaison à joueur comparable")
    st.caption(
        "Cette partie compare les joueurs qui ont joué dans les deux groupes de lieu. Elle réduit le biais de composition du plateau, sans l'éliminer complètement."
    )
    player_venue = (
        m.groupby(["PlayerName", "VenueGroup"], as_index=False)
        .agg(
            AvgPR=("PR", "mean"),
            Matches=("MatchID", "count"),
            AvgDecisions=("Decisions", "mean"),
            WinRate=("Victory", "mean"),
            FirstDate=("TournamentDate", "min"),
            LastDate=("TournamentDate", "max"),
        )
    )
    paired = player_venue.pivot(index="PlayerName", columns="VenueGroup", values="AvgPR")
    if {"Cafés", "Galerie Loubat"}.issubset(set(paired.columns)):
        paired = paired.dropna(subset=["Cafés", "Galerie Loubat"]).copy()
        paired["DeltaGalerieMinusCafes"] = paired["Galerie Loubat"] - paired["Cafés"]
    else:
        paired = pd.DataFrame()

    if paired.empty:
        st.info("Pas assez de joueurs présents dans les deux types de lieu pour une comparaison appariée.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Joueurs présents dans les deux lieux", num(len(paired)))
        c2.metric("Delta moyen Galerie − Cafés", num(paired["DeltaGalerieMinusCafes"].mean(), 2))
        if len(paired) >= 2:
            t_stat, p_val = stats.ttest_rel(paired["Galerie Loubat"], paired["Cafés"], nan_policy="omit")
            c3.metric("p-value test apparié", format_p_value(p_val))
        else:
            c3.metric("p-value test apparié", "—")

        paired_long = paired.reset_index().melt(
            id_vars="PlayerName",
            value_vars=["Cafés", "Galerie Loubat"],
            var_name="VenueGroup",
            value_name="AvgPR",
        )
        fig = px.line(
            paired_long,
            x="VenueGroup",
            y="AvgPR",
            color="PlayerName",
            markers=True,
            title="Même joueur : PR moyen cafés vs Galerie",
            labels=labels_fr({"VenueGroup": "Groupe de lieu", "AvgPR": "PR moyen"}),
        )
        fig.update_yaxes(autorange="reversed")
        safe_plotly_chart(fig, "venues_paired_players")
        with st.expander("Table comparaison appariée"):
            st.dataframe(display_for_ui(paired.reset_index()), use_container_width=True, hide_index=True)

    st.markdown("### 6) Tests statistiques exploratoires sur le lieu")
    st.caption(
        "Les tests ci-dessous évaluent des associations entre lieu et performance. Ils ne prouvent pas que le lieu cause directement la différence."
    )
    tests: list[dict[str, object]] = []
    cafes = m.loc[m["VenueGroup"].eq("Cafés"), "PR"].dropna()
    galerie = m.loc[m["VenueGroup"].eq("Galerie Loubat"), "PR"].dropna()
    if len(cafes) >= 2 and len(galerie) >= 2:
        t_stat, p_val = stats.ttest_ind(galerie, cafes, equal_var=False, nan_policy="omit")
        tests.append(
            {
                "Test": "Welch t-test",
                "Comparaison": "PR Galerie vs PR Cafés",
                "N_Cafés": len(cafes),
                "N_Galerie": len(galerie),
                "Moyenne_Cafés": cafes.mean(),
                "Moyenne_Galerie": galerie.mean(),
                "Diff_GalerieMinusCafes": galerie.mean() - cafes.mean(),
                "PValue": p_val,
                "Lecture": "Différence significative" if p_val < 0.05 else "Différence non significative",
            }
        )
    if not p.empty and "BetterPRWon" in p.columns:
        cafes_wr = p.loc[p["VenueGroup"].eq("Cafés"), "BetterPRWon"].dropna()
        galerie_wr = p.loc[p["VenueGroup"].eq("Galerie Loubat"), "BetterPRWon"].dropna()
        if len(cafes_wr) >= 2 and len(galerie_wr) >= 2:
            t_stat, p_val = stats.ttest_ind(galerie_wr, cafes_wr, equal_var=False, nan_policy="omit")
            tests.append(
                {
                    "Test": "Welch t-test",
                    "Comparaison": "Victoire meilleur PR Galerie vs Cafés",
                    "N_Cafés": len(cafes_wr),
                    "N_Galerie": len(galerie_wr),
                    "Moyenne_Cafés": cafes_wr.mean(),
                    "Moyenne_Galerie": galerie_wr.mean(),
                    "Diff_GalerieMinusCafes": galerie_wr.mean() - cafes_wr.mean(),
                    "PValue": p_val,
                    "Lecture": "Différence significative" if p_val < 0.05 else "Différence non significative",
                }
            )

    tests_df = pd.DataFrame(tests)
    if tests_df.empty:
        st.info("Pas assez de données pour les tests de lieu avec les filtres actuels.")
    else:
        display_tests = tests_df.copy()
        for col in ["Moyenne_Cafés", "Moyenne_Galerie", "Diff_GalerieMinusCafes"]:
            display_tests[col] = display_tests[col].map(lambda v: round(v, 4) if pd.notna(v) else np.nan)
        display_tests["PValue"] = display_tests["PValue"].map(format_p_value)
        st.dataframe(display_for_ui(display_tests), use_container_width=True, hide_index=True)

    # Use the original filtered tables here, not the display-enriched `m`,
    # because `m` already contains OverallAvgPR columns for the venue page.
    # Passing it again through prepare_stats_datasets would create suffixes and
    # remove the exact OverallAvgPR column expected by fit_ols_pr_model.
    base_matches_for_model = matches.copy()
    base_pairs_for_model = pairs.copy()
    model_matches, _ = prepare_stats_datasets(base_matches_for_model, base_pairs_for_model, players_reference)
    ols_model, ols_df = fit_ols_pr_model(model_matches)
    if ols_model is not None:
        st.markdown("#### Effet du lieu dans le modèle OLS général du PR")
        st.caption("Le coefficient `VenueGalerie` estime l'écart associé à la Galerie Loubat après contrôle du niveau joueur/adversaire, de la ronde, des décisions et du format.")
        table = coefficient_table(ols_model, logistic=False)
        venue_terms = table[table["ModelTerm"].isin(["VenueGalerie"])].copy()
        if not venue_terms.empty:
            venue_display = venue_terms.copy()
            for col in ["Coefficient", "StdErr", "TValue", "CILow", "CIHigh"]:
                venue_display[col] = venue_display[col].map(lambda v: round(v, 4) if pd.notna(v) else np.nan)
            venue_display["PValue"] = venue_display["PValue"].map(format_p_value)
            st.dataframe(display_for_ui(venue_display), use_container_width=True, hide_index=True)

    with st.expander("Télécharger / auditer les données enrichies par lieu"):
        display_m = m.copy()
        if "TournamentDate" in display_m.columns:
            display_m["TournamentDate"] = display_m["TournamentDate"].dt.date
        st.dataframe(display_for_ui(display_m), use_container_width=True, hide_index=True)
        st.download_button(
            "Télécharger matches enrichis par lieu",
            data=csv_bytes(display_m),
            file_name="dashboard_matches_with_venues.csv",
            mime="text/csv",
        )



def tab_advanced(matches: pd.DataFrame, pairs: pd.DataFrame) -> None:
    st.subheader("Analyse avancée")
    st.markdown(
        "Cette section transforme les intuitions métier en indicateurs testables : distribution par catégories de PR, effet du PR sur la victoire, "
        "progression dans le temps et relation entre durée de match, PR et résultat."
    )

    if matches.empty:
        st.warning("Aucune donnée ne correspond aux filtres.")
        return

    player_tournament = build_player_tournament_stats(matches)
    matches_with_cat = add_pr_category(matches.dropna(subset=["PR"]), "PR", "PRCategory")

    st.markdown("### 1) Distribution des PR moyens par tournoi")
    st.caption(
        "Chaque joueur est classé selon son PR moyen dans le tournoi. Le graphique montre combien de joueurs tombent dans chaque catégorie de PR."
    )
    if not player_tournament.empty:
        distribution = (
            player_tournament.dropna(subset=["AvgPRCategory"])
            .groupby(["TournamentDate", "TournamentLabel", "AvgPRCategory"], observed=False)
            .agg(Players=("PlayerName", "nunique"), AvgPR=("AvgPR", "mean"))
            .reset_index()
            .sort_values("TournamentDate")
        )
        fig = px.bar(
            distribution,
            x="TournamentLabel",
            y="Players",
            color="AvgPRCategory",
            barmode="stack",
            title="Distribution des joueurs par catégorie de PR moyen et par tournoi",
            labels=labels_fr({"Players": "Nombre de joueurs"}),
            category_orders={"AvgPRCategory": PR_CATEGORY_ORDER},
        )
        safe_plotly_chart(fig, "advanced_pr_distribution_by_tournament")

    st.markdown("### 2) Effet du PR sur le taux de victoire")
    left, right = st.columns(2)
    with left:
        pr_win = (
            matches_with_cat.groupby("PRCategory", observed=False)
            .agg(Matches=("MatchID", "count"), WinRate=("Victory", "mean"), AvgPR=("PR", "mean"))
            .reset_index()
        )
        fig = px.bar(
            pr_win,
            x="PRCategory",
            y="WinRate",
            text=pr_win["WinRate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
            title="Taux de victoire par catégorie de PR joueur-ronde",
            labels=labels_fr(),
            hover_data=["Matches", "AvgPR"],
            category_orders={"PRCategory": PR_CATEGORY_ORDER},
        )
        fig.update_yaxes(tickformat=".0%", range=[0, 1])
        safe_plotly_chart(fig, "advanced_pr_category_win_rate")
    with right:
        if pairs.empty:
            st.info("Aucun match reconstruit disponible avec les filtres actuels.")
        else:
            diff = pairs.dropna(subset=["PR_Difference_Abs", "BetterPRWon"]).copy()
            diff["PRDiffCategory"] = pd.cut(
                diff["PR_Difference_Abs"],
                bins=PR_DIFF_BINS,
                labels=PR_DIFF_LABELS,
                right=False,
                include_lowest=True,
            )
            diff_stats = (
                diff.groupby("PRDiffCategory", observed=False)
                .agg(Matches=("MatchID", "count"), BetterPRWinRate=("BetterPRWon", "mean"), AvgPRDiff=("PR_Difference_Abs", "mean"))
                .reset_index()
            )
            fig = px.bar(
                diff_stats,
                x="PRDiffCategory",
                y="BetterPRWinRate",
                text=diff_stats["BetterPRWinRate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
                title="Quand l'écart de PR augmente, le meilleur PR gagne-t-il plus souvent ?",
                labels=labels_fr({"PRDiffCategory": "Écart absolu de PR", "BetterPRWinRate": "Taux de victoire du meilleur PR"}),
                hover_data=["Matches", "AvgPRDiff"],
                category_orders={"PRDiffCategory": PR_DIFF_LABELS},
            )
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            safe_plotly_chart(fig, "advanced_pr_diff_better_pr_win_rate")

    st.markdown("### 3) Progression du PR moyen dans le temps selon catégorie de joueur")
    st.caption(
        "Les joueurs sont classés par leur PR moyen global dans les données filtrées, puis on suit le PR moyen de chaque groupe au fil des tournois."
    )
    player_stats = build_player_stats(matches)
    if not player_stats.empty and not player_tournament.empty:
        cohorts = add_pr_category(player_stats[["PlayerName", "AvgPR"]], "AvgPR", "OverallPRCategory").rename(columns={"AvgPR": "OverallAvgPR"})
        progression = player_tournament.merge(cohorts, on="PlayerName", how="left")
        progression = (
            progression.dropna(subset=["OverallPRCategory"])
            .groupby(["TournamentDate", "TournamentLabel", "OverallPRCategory"], observed=False)
            .agg(AvgPR=("AvgPR", "mean"), Players=("PlayerName", "nunique"))
            .reset_index()
            .sort_values("TournamentDate")
        )
        fig = px.line(
            progression,
            x="TournamentLabel",
            y="AvgPR",
            color="OverallPRCategory",
            markers=True,
            title="Évolution du PR moyen par catégorie de niveau global",
            labels=labels_fr({"OverallPRCategory": "Catégorie globale"}),
            hover_data=["Players"],
            category_orders={"OverallPRCategory": PR_CATEGORY_ORDER},
        )
        safe_plotly_chart(fig, "advanced_pr_progression_by_category")

    st.markdown("### 4) Corrélation entre durée de match et PR")
    duration_pr = matches.dropna(subset=["Decisions", "PR"]).copy()
    duration_pr = add_decision_category(duration_pr, "Decisions", "DecisionCategory")
    duration_summary = (
        duration_pr.groupby("DecisionCategory", observed=False)
        .agg(PlayerRounds=("MatchID", "count"), AvgPR=("PR", "mean"), MedianPR=("PR", "median"), AvgDecisions=("Decisions", "mean"))
        .reset_index()
    )
    corr_duration_pr = corr_value(duration_pr, "Decisions", "PR")
    c1, c2 = st.columns([1, 3])
    c1.metric("Corrélation décisions ↔ PR", num(corr_duration_pr, 3))
    with c2:
        fig = px.line(
            duration_summary,
            x="DecisionCategory",
            y="AvgPR",
            markers=True,
            title="PR moyen par tranche de durée de match",
            labels=labels_fr({"DecisionCategory": "Décisions"}),
            hover_data=["PlayerRounds", "MedianPR", "AvgDecisions"],
            category_orders={"DecisionCategory": DECISION_LABELS},
        )
        safe_plotly_chart(fig, "advanced_duration_pr_line")

    st.markdown("### 5) Durée du match et victoire du joueur avec le meilleur PR")
    if pairs.empty:
        st.info("Aucun match reconstruit disponible avec les filtres actuels.")
    else:
        duration_pairs = pairs.dropna(subset=["BetterPRWon"]).copy()
        duration_pairs["AvgDecisionsPair"] = duration_pairs[["PlayerA_Decisions", "PlayerB_Decisions"]].mean(axis=1)
        duration_pairs = duration_pairs.dropna(subset=["AvgDecisionsPair"])
        duration_pairs = add_decision_category(duration_pairs, "AvgDecisionsPair", "DecisionCategory")
        better_by_duration = (
            duration_pairs.groupby("DecisionCategory", observed=False)
            .agg(Matches=("MatchID", "count"), BetterPRWinRate=("BetterPRWon", "mean"), AvgDecisions=("AvgDecisionsPair", "mean"))
            .reset_index()
        )
        corr_duration_better = corr_value(duration_pairs, "AvgDecisionsPair", "BetterPRWon")
        c1, c2 = st.columns([1, 3])
        c1.metric("Corrélation durée ↔ victoire du meilleur PR", num(corr_duration_better, 3))
        with c2:
            fig = px.bar(
                better_by_duration,
                x="DecisionCategory",
                y="BetterPRWinRate",
                text=better_by_duration["BetterPRWinRate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
                title="Taux de victoire du meilleur PR par tranche de durée",
                labels=labels_fr({"DecisionCategory": "Décisions moyennes du match", "BetterPRWinRate": "Taux de victoire du meilleur PR"}),
                hover_data=["Matches", "AvgDecisions"],
                category_orders={"DecisionCategory": DECISION_LABELS},
            )
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            safe_plotly_chart(fig, "advanced_duration_better_pr_win")

    st.markdown("### 6) PR moyen < 6.5 et taux de victoire > 60 %")
    st.caption(
        "Chaque point représente un tournoi. L'axe X montre la part de joueurs avec PR moyen < 6.5 ; l'axe Y montre la part de joueurs avec taux de victoire > 60 %."
    )
    if not player_tournament.empty:
        threshold = player_tournament.copy()
        threshold["PRUnder65"] = threshold["AvgPR"] < 6.5
        threshold["WinRateOver60"] = threshold["WinRate"] > 0.60
        threshold["Both"] = threshold["PRUnder65"] & threshold["WinRateOver60"]
        threshold_stats = (
            threshold.groupby(["TournamentDate", "TournamentFile", "TournamentLabel"], as_index=False)
            .agg(
                Players=("PlayerName", "nunique"),
                PRUnder65Players=("PRUnder65", "sum"),
                WinRateOver60Players=("WinRateOver60", "sum"),
                BothPlayers=("Both", "sum"),
                SharePRUnder65=("PRUnder65", "mean"),
                ShareWinRateOver60=("WinRateOver60", "mean"),
            )
            .sort_values("TournamentDate")
        )
        corr_thresholds = corr_value(threshold_stats, "SharePRUnder65", "ShareWinRateOver60")
        c1, c2, c3 = st.columns(3)
        c1.metric("Corrélation tournoi", num(corr_thresholds, 3))
        c2.metric("Tournois analysés", num(len(threshold_stats)))
        c3.metric("Joueurs/tournoi moyen", num(threshold_stats["Players"].mean(), 1))
        fig = px.scatter(
            threshold_stats,
            x="SharePRUnder65",
            y="ShareWinRateOver60",
            size="Players",
            hover_name="TournamentLabel",
            hover_data=["PRUnder65Players", "WinRateOver60Players", "BothPlayers", "Players"],
            title="Lien par tournoi entre excellence PR et fort taux de victoire",
            labels=labels_fr({"SharePRUnder65": "Part des joueurs avec PR moyen < 6.5", "ShareWinRateOver60": "Part des joueurs avec taux de victoire > 60 %"}),
        )
        fig.update_xaxes(tickformat=".0%")
        fig.update_yaxes(tickformat=".0%")
        safe_plotly_chart(fig, "advanced_pr_under_65_win_over_60")

        with st.expander("Voir la table seuils PR < 6.5 / taux de victoire > 60 %"):
            display = threshold_stats.copy()
            display["TournamentDate"] = display["TournamentDate"].dt.date
            st.dataframe(display_for_ui(display), use_container_width=True, hide_index=True)
            st.download_button(
                "Télécharger cette table CSV",
                data=csv_bytes(display),
                file_name="dashboard_advanced_pr65_win60_by_tournament.csv",
                mime="text/csv",
            )

    st.markdown("### 7) PR moyen et température à Paris")
    st.caption(
        "La température moyenne journalière de Paris est récupérée via Open-Meteo pour la date de chaque tournoi. "
        "C'est une analyse exploratoire : corrélation ne signifie pas causalité."
    )
    weather_tournaments = build_tournament_stats(matches, pairs)
    if weather_tournaments.empty:
        st.info("Aucun tournoi disponible pour l'analyse météo.")
    else:
        start_date = weather_tournaments["TournamentDate"].min().date().isoformat()
        end_date = weather_tournaments["TournamentDate"].max().date().isoformat()
        try:
            weather = load_paris_weather(start_date, end_date)
            weather_tournaments["Date"] = weather_tournaments["TournamentDate"].dt.normalize()
            weather_joined = weather_tournaments.merge(weather, on="Date", how="left")
            weather_joined = weather_joined.dropna(subset=["TemperatureMeanC", "AveragePR"])
            if weather_joined.empty:
                st.info("Aucune donnée météo n'a pu être associée aux dates de tournoi.")
            else:
                corr_temp_pr = corr_value(weather_joined, "TemperatureMeanC", "AveragePR")
                c1, c2, c3 = st.columns(3)
                c1.metric("Corrélation température ↔ PR", num(corr_temp_pr, 3))
                c2.metric("Température moyenne", f"{weather_joined['TemperatureMeanC'].mean():.1f} °C")
                c3.metric("Tournois avec météo", num(len(weather_joined)))
                fig = px.scatter(
                    weather_joined,
                    x="TemperatureMeanC",
                    y="AveragePR",
                    size="Players",
                    hover_name="TournamentLabel",
                    hover_data=["TemperatureMinC", "TemperatureMaxC", "Players", "PairMatches"],
                    title="PR moyen du tournoi selon la température moyenne à Paris",
                    labels=labels_fr(),
                )
                add_regression_line(fig, weather_joined, "TemperatureMeanC", "AveragePR")
                safe_plotly_chart(fig, "advanced_paris_temperature_pr")
                with st.expander("Voir la table météo par tournoi"):
                    display = weather_joined[
                        [
                            "TournamentDate",
                            "TournamentFile",
                            "Players",
                            "AveragePR",
                            "TemperatureMeanC",
                            "TemperatureMinC",
                            "TemperatureMaxC",
                        ]
                    ].copy()
                    display["TournamentDate"] = display["TournamentDate"].dt.date
                    st.dataframe(display_for_ui(display), use_container_width=True, hide_index=True)
                    st.download_button(
                        "Télécharger la table météo CSV",
                        data=csv_bytes(display),
                        file_name="dashboard_paris_weather_by_tournament.csv",
                        mime="text/csv",
                    )
        except (urllib.error.URLError, TimeoutError, ValueError, json.JSONDecodeError) as exc:
            st.warning(
                "Impossible de récupérer les données météo de Paris pour l'instant. "
                "Vérifie la connexion internet, puis recharge l'application."
            )
            st.caption(f"Détail technique : {exc}")

    st.markdown("### 8) PR moyen selon la catégorie du joueur et celle de l'adversaire")
    st.caption(
        "Les joueurs sont classés selon leur PR moyen global dans les données filtrées. "
        "La heatmap montre si une catégorie joue mieux ou moins bien que sa moyenne habituelle contre chaque catégorie adverse. "
        "Une valeur négative est plutôt bonne : le PR est plus bas que la moyenne de la catégorie."
    )
    player_stats_for_cats = build_player_stats(matches)
    if player_stats_for_cats.empty:
        st.info("Pas assez de données pour construire les catégories joueur/adversaire.")
    else:
        cohorts = player_stats_for_cats[["PlayerName", "AvgPR"]].rename(columns={"AvgPR": "OverallAvgPR"})
        cohorts = add_pr_category(cohorts, "OverallAvgPR", "PlayerPRCategory")
        opp_cohorts = cohorts.rename(
            columns={
                "PlayerName": "OpponentName",
                "OverallAvgPR": "OpponentOverallAvgPR",
                "PlayerPRCategory": "OpponentPRCategory",
            }
        )
        matchup_cats = (
            matches.dropna(subset=["PR", "OpponentName"])
            .merge(cohorts[["PlayerName", "PlayerPRCategory"]], on="PlayerName", how="left")
            .merge(opp_cohorts[["OpponentName", "OpponentPRCategory"]], on="OpponentName", how="left")
            .dropna(subset=["PlayerPRCategory", "OpponentPRCategory"])
        )
        if matchup_cats.empty:
            st.info("Aucune confrontation catégorisée disponible avec les filtres actuels.")
        else:
            summary = (
                matchup_cats.groupby(["PlayerPRCategory", "OpponentPRCategory"], observed=False)
                .agg(PlayerRounds=("MatchID", "count"), AvgPR=("PR", "mean"), WinRate=("Victory", "mean"))
                .reset_index()
            )
            baseline = (
                matchup_cats.groupby("PlayerPRCategory", observed=False)
                .agg(CategoryBaselinePR=("PR", "mean"))
                .reset_index()
            )
            summary = summary.merge(baseline, on="PlayerPRCategory", how="left")
            summary["DeltaVsCategoryAverage"] = summary["AvgPR"] - summary["CategoryBaselinePR"]

            metric = st.radio(
                "Mesure à afficher",
                options=["Variation vs moyenne de la catégorie", "PR moyen"],
                horizontal=True,
            )
            value_col = "DeltaVsCategoryAverage" if metric.startswith("Variation") else "AvgPR"
            pivot = (
                summary.pivot(index="PlayerPRCategory", columns="OpponentPRCategory", values=value_col)
                .reindex(index=PR_CATEGORY_ORDER, columns=PR_CATEGORY_ORDER)
            )
            fig = px.imshow(
                pivot,
                text_auto=".2f",
                aspect="auto",
                title=(
                    "Variation du PR moyen selon la catégorie de l'adversaire"
                    if value_col == "DeltaVsCategoryAverage"
                    else "PR moyen selon la catégorie du joueur et de l'adversaire"
                ),
                labels={"x": "Catégorie PR de l'adversaire", "y": "Catégorie PR du joueur", "color": labels_fr().get(value_col, value_col)},
            )
            safe_plotly_chart(fig, "advanced_pr_by_own_and_opponent_category")

            with st.expander("Voir la table catégories joueur/adversaire"):
                st.dataframe(display_for_ui(summary), use_container_width=True, hide_index=True)
                st.download_button(
                    "Télécharger la table catégories CSV",
                    data=csv_bytes(summary),
                    file_name="dashboard_pr_by_player_and_opponent_category.csv",
                    mime="text/csv",
                )

def show_header() -> None:
    st.markdown(
        """
        <div class="vbc-hero">
            <div class="vbc-eyebrow">Backgammon • Performance • Données</div>
            <div class="vbc-title">VBC Analytics</div>
            <div class="vbc-subtitle">
                Rapport interactif pour explorer les tournois VBC, les performances PR,
                les résultats de match, les rivalités et la qualité des données.
            </div>
            <div class="vbc-badges">
                <span class="vbc-badge">Analyse joueurs</span>
                <span class="vbc-badge">Impact du PR</span>
                <span class="vbc-badge">Suivi des tournois</span>
                <span class="vbc-badge">Contrôle qualité</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_sidebar(data: dict[str, pd.DataFrame]) -> dict:
    matches = data["matches"]
    min_date = matches["TournamentDate"].min().date()
    max_date = matches["TournamentDate"].max().date()

    st.sidebar.header("Filtres")
    selected_dates = st.sidebar.date_input(
        "Période",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if not isinstance(selected_dates, tuple) or len(selected_dates) != 2:
        selected_dates = (min_date, max_date)
    date_range = (pd.Timestamp(selected_dates[0]), pd.Timestamp(selected_dates[1]))

    tournament_options = (
        matches[["TournamentDate", "TournamentFile"]]
        .drop_duplicates()
        .sort_values("TournamentDate")
    )
    tournament_labels = tournament_options["TournamentFile"].tolist()
    selected_tournaments = st.sidebar.multiselect(
        "Tournois",
        options=tournament_labels,
        default=[],
        help="Laisse vide pour inclure tous les tournois dans la période sélectionnée.",
    )

    player_options = sorted(matches["PlayerName"].dropna().unique().tolist())
    selected_players = st.sidebar.multiselect(
        "Joueurs",
        options=player_options,
        default=[],
        help="Laisse vide pour inclure tous les joueurs.",
    )

    round_options = sorted(matches["Round"].dropna().astype(int).unique().tolist())
    selected_rounds = st.sidebar.multiselect(
        "Rondes",
        options=round_options,
        default=round_options,
    )

    venue_group_options = sorted(matches["VenueGroup"].dropna().unique().tolist()) if "VenueGroup" in matches.columns else []
    selected_venue_groups = st.sidebar.multiselect(
        "Groupes de lieu",
        options=venue_group_options,
        default=[],
        help="Laisse vide pour inclure tous les groupes de lieu.",
    )

    venue_options = sorted(matches["Venue"].dropna().unique().tolist()) if "Venue" in matches.columns else []
    selected_venues = st.sidebar.multiselect(
        "Lieux exacts",
        options=venue_options,
        default=[],
        help="Laisse vide pour inclure tous les lieux exacts.",
    )

    include_review = st.sidebar.checkbox(
        "Inclure les matchs reconstruits à revoir",
        value=False,
        help="Désactivé par défaut pour éviter que les analyses de matchs reconstruits soient influencées par les appariements incomplets.",
    )

    st.sidebar.divider()
    st.sidebar.caption("Données : version v13 avec lieux enrichis, corrections d’alias joueurs et contrôles qualité consolidés.")

    return {
        "date_range": date_range,
        "tournaments": selected_tournaments,
        "players": selected_players,
        "rounds": selected_rounds,
        "venues": selected_venues,
        "venue_groups": selected_venue_groups,
        "include_review": include_review,
    }


def tab_overview(matches: pd.DataFrame, pairs: pd.DataFrame) -> None:
    st.subheader("Vue d’ensemble")

    if matches.empty:
        st.warning("Aucune donnée ne correspond aux filtres.")
        return

    tournaments = build_tournament_stats(matches, pairs)
    avg_pr = matches["PR"].mean()
    better_pr_win_rate = pairs["BetterPRWon"].mean() if not pairs.empty else np.nan

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tournois", num(matches["TournamentDate"].nunique()))
    c2.metric("Joueurs", num(matches["PlayerName"].nunique()))
    c3.metric("Matchs analysables", num(len(pairs)))
    c4.metric("PR moyen", num(avg_pr, 2))
    c5.metric("Victoires du meilleur PR", pct(better_pr_win_rate))

    left, right = st.columns(2)
    with left:
        if not tournaments.empty:
            fig = px.line(
                tournaments,
                x="TournamentLabel",
                y="AveragePR",
                markers=True,
                title="PR moyen par tournoi",
                labels=labels_fr(),
            )
            safe_plotly_chart(fig, "overview_avg_pr")
    with right:
        if not tournaments.empty:
            fig = px.bar(
                tournaments,
                x="TournamentLabel",
                y=["Players", "PairMatches"],
                barmode="group",
                title="Participants et matchs par tournoi",
                labels={"value": "Nombre", "TournamentLabel": "Tournoi", "variable": "Mesure"},
            )
            fig.for_each_trace(lambda trace: trace.update(name={"Players": "Joueurs", "PairMatches": "Matchs reconstruits"}.get(trace.name, trace.name)))
            safe_plotly_chart(fig, "overview_participants_matches")

    left, right = st.columns(2)
    with left:
        fig = px.histogram(
            matches.dropna(subset=["PR"]),
            x="PR",
            nbins=40,
            title="Distribution des PR joueur-ronde",
            labels=labels_fr(),
        )
        safe_plotly_chart(fig, "overview_pr_distribution")
    with right:
        round_stats = (
            matches.groupby("Round", as_index=False)
            .agg(AvgPR=("PR", "mean"), Matches=("MatchID", "count"), WinRate=("Victory", "mean"))
            .sort_values("Round")
        )
        fig = px.line(
            round_stats,
            x="Round",
            y="AvgPR",
            markers=True,
            title="PR moyen par ronde",
            labels=labels_fr(),
        )
        safe_plotly_chart(fig, "overview_round_pr")

    with st.expander("Voir le résumé par tournoi"):
        display = tournaments.copy()
        display["TournamentDate"] = display["TournamentDate"].dt.date
        st.dataframe(display_for_ui(display), use_container_width=True, hide_index=True)
        st.download_button(
            "Télécharger ce résumé CSV",
            data=csv_bytes(display),
            file_name="dashboard_tournament_summary_filtered.csv",
            mime="text/csv",
        )



def tab_players(matches: pd.DataFrame, pairs: pd.DataFrame | None = None, players_reference: pd.DataFrame | None = None, bmab: pd.DataFrame | None = None) -> None:
    st.subheader("Analyse des joueurs")
    if matches.empty:
        st.warning("Aucune donnée ne correspond aux filtres.")
        return

    if pairs is None:
        pairs = pd.DataFrame()

    player_stats = build_player_stats(matches)
    if player_stats.empty:
        st.warning("Aucune statistique joueur disponible.")
        return

    if players_reference is not None and not players_reference.empty and {"PlayerName", "AvgPR"}.issubset(players_reference.columns):
        ref = players_reference[["PlayerName", "AvgPR", "TournamentsPlayed", "MatchesPlayed"]].rename(
            columns={
                "AvgPR": "OverallAvgPRRef",
                "TournamentsPlayed": "OverallTournamentsPlayedRef",
                "MatchesPlayed": "OverallMatchesPlayedRef",
            }
        )
        player_stats = player_stats.merge(ref, on="PlayerName", how="left")
        player_stats["OverallPRCategory"] = pd.cut(player_stats["OverallAvgPRRef"].fillna(player_stats["AvgPR"]), bins=PR_BINS, labels=PR_LABELS, right=False, include_lowest=True)
    else:
        player_stats["OverallPRCategory"] = pd.cut(player_stats["AvgPR"], bins=PR_BINS, labels=PR_LABELS, right=False, include_lowest=True)

    max_matches = int(player_stats["MatchesPlayed"].max()) if not player_stats.empty else 1
    min_matches = st.slider("Nombre minimum de matchs pour le classement", 1, max(1, max_matches), min(5, max(1, max_matches)))
    ranked = player_stats[player_stats["MatchesPlayed"] >= min_matches].copy()

    metric_choice = st.selectbox(
        "Classement",
        options={
            "AvgPR": "Meilleur PR moyen",
            "WinRate": "Meilleur taux de victoire",
            "MatchesPlayed": "Joueurs les plus actifs",
            "BetterPRRate": "Plus souvent meilleur PR",
        }.keys(),
        format_func=lambda x: {
            "AvgPR": "Meilleur PR moyen",
            "WinRate": "Meilleur taux de victoire",
            "MatchesPlayed": "Joueurs les plus actifs",
            "BetterPRRate": "Plus souvent meilleur PR",
        }[x],
    )

    sort_ascending = metric_choice == "AvgPR"
    top = ranked.sort_values(metric_choice, ascending=sort_ascending).head(15)

    left, right = st.columns(2)
    with left:
        fig = px.bar(
            top.sort_values(metric_choice, ascending=not sort_ascending),
            x=metric_choice,
            y="PlayerName",
            orientation="h",
            title="Top joueurs",
            labels=labels_fr({metric_choice: COLUMN_LABELS_FR.get(metric_choice, metric_choice)}),
            hover_data=["MatchesPlayed", "WinRate", "AvgPR", "BetterPRRate", "OverallPRCategory"],
        )
        safe_plotly_chart(fig, "players_top")
    with right:
        fig = px.scatter(
            ranked,
            x="AvgPR",
            y="WinRate",
            size="MatchesPlayed",
            color="OverallPRCategory",
            hover_name="PlayerName",
            hover_data=["TournamentsPlayed", "MatchesPlayed", "BetterPRRate"],
            title="PR moyen vs taux de victoire",
            labels=labels_fr(),
            category_orders={"OverallPRCategory": PR_CATEGORY_ORDER},
        )
        safe_plotly_chart(fig, "players_scatter")

    st.markdown("#### Rapport joueur détaillé")
    player_options = sorted(matches["PlayerName"].dropna().unique().tolist())
    default_player = ranked.iloc[0]["PlayerName"] if not ranked.empty else player_options[0]
    selected_player = st.selectbox(
        "Sélectionner un joueur",
        options=player_options,
        index=player_options.index(default_player) if default_player in player_options else 0,
    )
    profile = matches[matches["PlayerName"].eq(selected_player)].copy().sort_values(["TournamentDate", "Round"])

    if profile.empty:
        st.info("Aucune donnée pour ce joueur avec les filtres actuels.")
        return

    venue_agg = ("Venue", "first") if "Venue" in profile.columns else ("TournamentFile", "first")
    venue_group_agg = ("VenueGroup", "first") if "VenueGroup" in profile.columns else ("TournamentFile", "first")
    tournament_profile = (
        profile.groupby(["TournamentDate", "TournamentFile"], as_index=False)
        .agg(
            Matches=("MatchID", "count"),
            Wins=("Victory", "sum"),
            AvgPR=("PR", "mean"),
            MedianPR=("PR", "median"),
            BestRoundPR=("PR", "min"),
            WorstRoundPR=("PR", "max"),
            AvgDecisions=("Decisions", "mean"),
            TotalDecisions=("Decisions", "sum"),
            BetterPRRate=("BetterPR", "mean"),
            Venue=venue_agg,
            VenueGroup=venue_group_agg,
        )
        .sort_values("TournamentDate")
    )
    tournament_profile["WinRate"] = tournament_profile["Wins"] / tournament_profile["Matches"]
    tournament_profile["TournamentLabel"] = tournament_profile["TournamentDate"].dt.strftime("%Y-%m-%d")

    first_pr = tournament_profile.iloc[0]["AvgPR"] if not tournament_profile.empty else np.nan
    latest_pr = tournament_profile.iloc[-1]["AvgPR"] if not tournament_profile.empty else np.nan
    improvement = first_pr - latest_pr if pd.notna(first_pr) and pd.notna(latest_pr) else np.nan
    slope = np.nan
    p_slope = np.nan
    if len(tournament_profile) >= 3:
        x = np.arange(1, len(tournament_profile) + 1)
        y = tournament_profile["AvgPR"].astype(float).values
        if np.isfinite(y).all() and len(set(y)) > 1:
            slope, _, _, p_slope, _ = stats.linregress(x, y)

    p1, p2, p3, p4, p5, p6 = st.columns(6)
    p1.metric("Tournois", num(profile["TournamentDate"].nunique()))
    p2.metric("Matchs", num(len(profile)))
    p3.metric("Taux de victoire", pct(profile["Victory"].mean()))
    p4.metric("PR moyen", num(profile["PR"].mean(), 2))
    p5.metric("Évolution 1er→dernier", num(improvement, 2))
    p6.metric("Pente PR/tournoi", num(slope, 3))

    st.caption(
        "Évolution positive = amélioration entre le premier et le dernier tournoi observé. "
        "Pente négative = PR qui baisse avec les participations, donc amélioration progressive."
    )

    overview_tab, progression_tab, venue_tab, rounds_tab, momentum_tab, opponents_tab, bmab_player_tab, raw_tab = st.tabs(
        ["Synthèse", "Progression", "Lieux", "Rondes & fatigue", "Momentum", "Adversaires", "BMAB", "Données"]
    )

    with overview_tab:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("##### Profil global")
            overall = pd.DataFrame(
                [
                    {
                        "Joueur": selected_player,
                        "Tournois": profile["TournamentDate"].nunique(),
                        "Matchs": len(profile),
                        "Victoires": profile["Victory"].sum(),
                        "TauxVictoire": profile["Victory"].mean(),
                        "PRMoyen": profile["PR"].mean(),
                        "PRMedian": profile["PR"].median(),
                        "MeilleurPRRonde": profile["PR"].min(),
                        "PirePRRonde": profile["PR"].max(),
                        "DecisionsMoyennes": profile["Decisions"].mean(),
                        "TotalDecisions": profile["Decisions"].sum(),
                        "TauxMeilleurPR": profile["BetterPR"].mean(),
                        "Lieux": profile["Venue"].nunique() if "Venue" in profile.columns else np.nan,
                    }
                ]
            )
            st.dataframe(display_for_ui(overall), use_container_width=True, hide_index=True)
        with col2:
            if len(tournament_profile) >= 2:
                fig = px.scatter(
                    tournament_profile,
                    x="AvgPR",
                    y="WinRate",
                    size="Matches",
                    color="VenueGroup",
                    hover_name="TournamentLabel",
                    hover_data=["Venue", "AvgDecisions", "BetterPRRate"],
                    title="Tournois du joueur : PR moyen vs taux de victoire",
                    labels=labels_fr({"AvgPR": "PR moyen", "WinRate": "Taux de victoire", "VenueGroup": "Groupe de lieu"}),
                )
                fig.update_yaxes(tickformat=".0%", range=[-0.05, 1.05])
                safe_plotly_chart(fig, "player_detail_pr_win_scatter")
            else:
                st.info("Il faut au moins deux tournois pour ce graphique.")

        st.markdown("##### Forces / signaux rapides")
        best_tournament = tournament_profile.sort_values("AvgPR", ascending=True).head(1)
        worst_tournament = tournament_profile.sort_values("AvgPR", ascending=False).head(1)
        notes = []
        if not best_tournament.empty:
            row = best_tournament.iloc[0]
            notes.append(f"Meilleur tournoi PR : **{row['TournamentLabel']}** avec PR moyen **{row['AvgPR']:.2f}**.")
        if not worst_tournament.empty:
            row = worst_tournament.iloc[0]
            notes.append(f"Tournoi le plus difficile : **{row['TournamentLabel']}** avec PR moyen **{row['AvgPR']:.2f}**.")
        if pd.notna(improvement):
            notes.append(f"Évolution premier → dernier tournoi : **{improvement:+.2f} PR**.")
        if pd.notna(p_slope):
            notes.append(f"Pente estimée : **{slope:+.3f} PR/tournoi**, p-value **{format_p_value(p_slope)}**.")
        st.info(" ".join(notes) if notes else "Pas assez de données pour générer une synthèse robuste.")

    with progression_tab:
        left, right = st.columns(2)
        with left:
            fig = px.line(
                tournament_profile,
                x="TournamentLabel",
                y="AvgPR",
                color="VenueGroup",
                markers=True,
                title=f"Évolution du PR — {selected_player}",
                labels=labels_fr({"TournamentLabel": "Tournoi", "AvgPR": "PR moyen", "VenueGroup": "Groupe de lieu"}),
                hover_data=["Venue", "Matches", "WinRate", "AvgDecisions"],
            )
            fig.update_yaxes(autorange="reversed")
            safe_plotly_chart(fig, "player_profile_pr_deep")
        with right:
            fig = px.bar(
                tournament_profile,
                x="TournamentLabel",
                y="WinRate",
                color="VenueGroup",
                text=tournament_profile["WinRate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
                title=f"Taux de victoire par tournoi — {selected_player}",
                labels=labels_fr({"TournamentLabel": "Tournoi", "WinRate": "Taux de victoire"}),
            )
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            safe_plotly_chart(fig, "player_profile_winrate_deep")

        st.markdown("##### Détail par tournoi")
        display_tournament = tournament_profile.copy()
        if "TournamentDate" in display_tournament.columns:
            display_tournament["TournamentDate"] = display_tournament["TournamentDate"].dt.date
        st.dataframe(display_for_ui(display_tournament), use_container_width=True, hide_index=True)

    with venue_tab:
        if "VenueGroup" not in profile.columns:
            st.info("Aucune donnée de lieu disponible pour ce joueur.")
        else:
            venue_stats = (
                profile.groupby(["VenueGroup", "Venue"], as_index=False)
                .agg(
                    Tournois=("TournamentDate", "nunique"),
                    Matchs=("MatchID", "count"),
                    PRMoyen=("PR", "mean"),
                    PRMedian=("PR", "median"),
                    TauxVictoire=("Victory", "mean"),
                    DecisionsMoyennes=("Decisions", "mean"),
                    TauxMeilleurPR=("BetterPR", "mean"),
                )
                .sort_values(["VenueGroup", "Venue"])
            )
            c1, c2 = st.columns(2)
            with c1:
                fig = px.bar(
                    venue_stats,
                    x="Venue",
                    y="PRMoyen",
                    color="VenueGroup",
                    text=venue_stats["PRMoyen"].map(lambda v: f"{v:.2f}" if pd.notna(v) else ""),
                    title=f"PR moyen par lieu — {selected_player}",
                    labels=labels_fr({"Venue": "Lieu", "PRMoyen": "PR moyen"}),
                )
                fig.update_yaxes(autorange="reversed")
                safe_plotly_chart(fig, "player_venue_pr")
            with c2:
                fig = px.bar(
                    venue_stats,
                    x="Venue",
                    y="TauxVictoire",
                    color="VenueGroup",
                    text=venue_stats["TauxVictoire"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
                    title=f"Taux de victoire par lieu — {selected_player}",
                    labels=labels_fr({"Venue": "Lieu", "TauxVictoire": "Taux de victoire"}),
                )
                fig.update_yaxes(tickformat=".0%", range=[0, 1])
                safe_plotly_chart(fig, "player_venue_winrate")
            st.dataframe(display_for_ui(venue_stats), use_container_width=True, hide_index=True)

            if set(["Cafés", "Galerie Loubat"]).issubset(set(venue_stats["VenueGroup"])):
                cafes_pr = profile.loc[profile["VenueGroup"].eq("Cafés"), "PR"].mean()
                galerie_pr = profile.loc[profile["VenueGroup"].eq("Galerie Loubat"), "PR"].mean()
                st.info(f"Comparaison personnelle : Galerie − Cafés = **{galerie_pr - cafes_pr:+.2f} PR**. Négatif = meilleure performance en Galerie.")

    with rounds_tab:
        round_stats = (
            profile.groupby("Round", as_index=False)
            .agg(
                Matchs=("MatchID", "count"),
                PRMoyen=("PR", "mean"),
                TauxVictoire=("Victory", "mean"),
                DecisionsMoyennes=("Decisions", "mean"),
                TauxMeilleurPR=("BetterPR", "mean"),
            )
            .sort_values("Round")
        )
        c1, c2 = st.columns(2)
        with c1:
            fig = px.line(
                round_stats,
                x="Round",
                y="PRMoyen",
                markers=True,
                title=f"PR moyen par ronde — {selected_player}",
                labels=labels_fr({"Round": "Ronde", "PRMoyen": "PR moyen"}),
            )
            fig.add_vline(x=2.5, line_dash="dash", annotation_text="Pause déjeuner", annotation_position="top right")
            fig.update_yaxes(autorange="reversed")
            safe_plotly_chart(fig, "player_round_pr")
        with c2:
            fig = px.bar(
                round_stats,
                x="Round",
                y="DecisionsMoyennes",
                text=round_stats["DecisionsMoyennes"].map(lambda v: f"{v:.0f}" if pd.notna(v) else ""),
                title=f"Décisions moyennes par ronde — {selected_player}",
                labels=labels_fr({"Round": "Ronde", "DecisionsMoyennes": "Décisions moyennes"}),
            )
            fig.add_vline(x=2.5, line_dash="dash", annotation_text="Pause déjeuner", annotation_position="top right")
            safe_plotly_chart(fig, "player_round_decisions")
        st.dataframe(display_for_ui(round_stats), use_container_width=True, hide_index=True)

    with momentum_tab:
        momentum = build_momentum_dataset(profile, players_reference)
        if momentum.empty:
            st.info("Pas assez de tournois/rounds pour analyser le momentum de ce joueur.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Cas analysés", num(len(momentum)))
            c2.metric("Départs 100% victoires", num(momentum["AllWinsEarly"].sum()))
            c3.metric("Départs 100% défaites", num(momentum["AllLossesEarly"].sum()))

            momentum_long = momentum.copy()
            momentum_long["Départ"] = momentum_long["StartState"]
            fig = px.box(
                momentum_long,
                x="CutoffRound",
                y="PRChangeAfterCutoff",
                color="Départ",
                points="all",
                title=f"Momentum PR futur — {selected_player}",
                labels=labels_fr({"CutoffRound": "Premiers tours considérés", "PRChangeAfterCutoff": "PR futur − PR précoce"}),
                category_orders={"Départ": ["100% victoires", "Mixte", "100% défaites"]},
            )
            fig.add_hline(y=0, line_dash="dash")
            safe_plotly_chart(fig, "player_momentum_pr")

            wr = (
                momentum.groupby(["CutoffRound", "StartState"], as_index=False)
                .agg(FutureWinRate=("FutureWinRate", "mean"), N=("PlayerName", "count"))
            )
            fig = px.bar(
                wr,
                x="CutoffRound",
                y="FutureWinRate",
                color="StartState",
                barmode="group",
                text=wr["FutureWinRate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
                title=f"Taux de victoire futur selon le départ — {selected_player}",
                labels=labels_fr({"CutoffRound": "Premiers tours considérés", "FutureWinRate": "Taux de victoire futur", "StartState": "Type de départ"}),
                category_orders={"StartState": ["100% victoires", "Mixte", "100% défaites"]},
            )
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            safe_plotly_chart(fig, "player_momentum_wr")

    with opponents_tab:
        opponents = (
            profile.groupby("OpponentName", dropna=False)
            .agg(
                Matchs=("MatchID", "count"),
                Victoires=("Victory", "sum"),
                PRMoyen=("PR", "mean"),
                DecisionsMoyennes=("Decisions", "mean"),
                TauxMeilleurPR=("BetterPR", "mean"),
            )
            .reset_index()
        )
        opponents["TauxVictoire"] = opponents["Victoires"] / opponents["Matchs"]
        opponents = opponents.sort_values(["Matchs", "TauxVictoire"], ascending=[False, False])

        col1, col2 = st.columns(2)
        with col1:
            top_opp = opponents.head(15).copy()
            fig = px.bar(
                top_opp.sort_values("Matchs"),
                x="Matchs",
                y="OpponentName",
                orientation="h",
                color="TauxVictoire",
                title=f"Adversaires les plus fréquents — {selected_player}",
                labels=labels_fr({"OpponentName": "Adversaire", "Matchs": "Matchs", "TauxVictoire": "Taux de victoire"}),
            )
            safe_plotly_chart(fig, "player_opponents_freq")
        with col2:
            if players_reference is not None and not players_reference.empty and {"PlayerName", "AvgPR"}.issubset(players_reference.columns):
                opp_ref = players_reference[["PlayerName", "AvgPR"]].rename(columns={"PlayerName": "OpponentName", "AvgPR": "OpponentOverallAvgPR"})
                opp_cat = opponents.merge(opp_ref, on="OpponentName", how="left")
                opp_cat["OpponentCategory"] = pd.cut(opp_cat["OpponentOverallAvgPR"], bins=PR_BINS, labels=PR_LABELS, right=False, include_lowest=True)
                cat_perf = (
                    opp_cat.dropna(subset=["OpponentCategory"])
                    .groupby("OpponentCategory", observed=False, as_index=False)
                    .agg(Matchs=("Matchs", "sum"), PRMoyen=("PRMoyen", "mean"), TauxVictoire=("TauxVictoire", "mean"))
                )
                fig = px.bar(
                    cat_perf,
                    x="OpponentCategory",
                    y="PRMoyen",
                    text=cat_perf["PRMoyen"].map(lambda v: f"{v:.2f}" if pd.notna(v) else ""),
                    title=f"PR moyen selon catégorie d'adversaire — {selected_player}",
                    labels=labels_fr({"OpponentCategory": "Catégorie adversaire", "PRMoyen": "PR moyen"}),
                    category_orders={"OpponentCategory": PR_CATEGORY_ORDER},
                )
                fig.update_yaxes(autorange="reversed")
                safe_plotly_chart(fig, "player_opponent_category")
            else:
                st.info("Référence joueurs indisponible pour catégoriser les adversaires.")

        st.dataframe(display_for_ui(opponents), use_container_width=True, hide_index=True)

    with bmab_player_tab:
        st.markdown("##### Profil BMAB")
        if bmab is None or bmab.empty or "PlayerName" not in bmab.columns:
            st.info("Aucune donnée BMAB chargée. Utilise `scripts/update_bmab_players.py` pour créer/enrichir `bmab_players.csv`.")
        else:
            bmab_row = bmab[bmab["PlayerName"].eq(selected_player)].copy()
            if bmab_row.empty:
                st.info("Ce joueur n'est pas présent dans le fichier BMAB local.")
            else:
                for col in ["BMABLast300PR", "BMABExperiencePoints", "BMABRating", "BMABExperience", "MatchConfidence"]:
                    if col in bmab_row.columns:
                        bmab_row[col] = pd.to_numeric(bmab_row[col], errors="coerce")
                row = bmab_row.iloc[0]
                matched_value = str(row.get("BMABMatched", "")).lower()
                is_matched = matched_value in ["true", "1", "yes"]
                if not is_matched and not str(row.get("BMABName", "")).strip():
                    st.warning("Aucune correspondance BMAB validée pour ce joueur.")
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Titre BMAB", row.get("BMABTitle", "—") if pd.notna(row.get("BMABTitle", np.nan)) and str(row.get("BMABTitle", "")).strip() else "—")
                b2.metric("Last 300 PR", num(row.get("BMABLast300PR", np.nan), 2))
                b3.metric("Exp. BMAB", num(row.get("BMABExperiencePoints", np.nan), 0))
                b4.metric("Rating BMAB", num(row.get("BMABRating", np.nan), 1))
                if pd.notna(row.get("BMABLast300PR", np.nan)):
                    delta = profile["PR"].mean() - float(row.get("BMABLast300PR"))
                    st.info(f"Comparaison VBC vs BMAB : PR VBC moyen − Last 300 PR BMAB = **{delta:+.2f} PR**. Négatif = meilleure performance aux VBC que sur le Last 300 BMAB.")
                st.dataframe(display_for_ui(bmab_row), use_container_width=True, hide_index=True)

    with raw_tab:
        display_profile = profile.copy()
        if "TournamentDate" in display_profile.columns:
            display_profile["TournamentDate"] = display_profile["TournamentDate"].dt.date
        st.dataframe(display_for_ui(display_profile), use_container_width=True, hide_index=True)
        st.download_button(
            f"Télécharger le rapport joueur CSV — {selected_player}",
            data=csv_bytes(display_profile),
            file_name=f"vbc_player_report_{selected_player.replace(' ', '_')}.csv",
            mime="text/csv",
        )



def tab_matches(matches: pd.DataFrame, pairs: pd.DataFrame) -> None:
    st.subheader("Analyse des matchs")
    if pairs.empty:
        st.warning("Aucun match reconstruit ne correspond aux filtres. Active éventuellement les matchs à revoir dans la barre latérale.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Matchs reconstruits", num(len(pairs)))
        c2.metric("Victoires du meilleur PR", pct(pairs["BetterPRWon"].mean()))
        c3.metric("Écart PR moyen", num(pairs["PR_Difference_Abs"].mean(), 2))
        c4.metric("Matchs OK", num(pairs["QualityStatus"].eq("OK").sum()))

        left, right = st.columns(2)
        with left:
            outcome = pairs.dropna(subset=["BetterPRWon"]).copy()
            outcome["Résultat"] = np.where(
                outcome["BetterPRWon"].eq(1),
                "Le meilleur PR a gagné",
                "Le meilleur PR n'a pas gagné",
            )
            outcome_counts = outcome["Résultat"].value_counts().rename_axis("Résultat").reset_index(name="Matchs")
            fig = px.pie(
                outcome_counts,
                names="Résultat",
                values="Matchs",
                hole=0.42,
                title="Le joueur avec le meilleur PR gagne-t-il le match ?",
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            safe_plotly_chart(fig, "matches_better_pr_pie")
        with right:
            diff = pairs.dropna(subset=["PR_Difference_Abs"]).copy()
            fig = px.histogram(
                diff,
                x="PR_Difference_Abs",
                nbins=35,
                title="Distribution des écarts absolus de PR",
                labels=labels_fr(),
            )
            safe_plotly_chart(fig, "matches_pr_diff")

    if not matches.empty:
        st.markdown("#### Performance par ronde")
        round_stats = (
            matches.groupby("Round", as_index=False)
            .agg(
                PlayerRows=("MatchID", "count"),
                AvgPR=("PR", "mean"),
                WinRate=("Victory", "mean"),
                BetterPRRate=("BetterPR", "mean"),
                AvgDecisions=("Decisions", "mean"),
            )
            .sort_values("Round")
        )
        st.dataframe(display_for_ui(round_stats), use_container_width=True, hide_index=True)

    with st.expander("Table des matchs reconstruits filtrée"):
        display = pairs.copy()
        if "TournamentDate" in display.columns:
            display["TournamentDate"] = display["TournamentDate"].dt.date
        st.dataframe(display_for_ui(display), use_container_width=True, hide_index=True)
        st.download_button(
            "Télécharger les matchs filtrés CSV",
            data=csv_bytes(display),
            file_name="dashboard_match_pairs_filtered.csv",
            mime="text/csv",
        )


def tab_quality(data: dict[str, pd.DataFrame], filters: dict) -> None:
    st.subheader("Qualité des données")
    pair_quality = data["pair_quality"].copy()
    numeric_issues = data["numeric_issues"].copy()
    unmatched = data["unmatched_names"].copy()
    aliases = data["aliases"].copy()

    for df in [pair_quality, numeric_issues]:
        if "TournamentDate" in df.columns:
            df["TournamentDate"] = pd.to_datetime(df["TournamentDate"], errors="coerce")
            df.dropna(subset=["TournamentDate"], inplace=True)
            start, end = filters["date_range"]
            df.drop(df[~((df["TournamentDate"] >= start) & (df["TournamentDate"] <= end))].index, inplace=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Appariements à revoir", num(len(pair_quality)))
    c2.metric("Anomalies numériques", num(len(numeric_issues)))
    c3.metric("Noms non matchés", num(len(unmatched)))
    c4.metric("Alias appliqués", num(len(aliases)))

    st.markdown(
        "Les analyses principales utilisent par défaut les matchs reconstruits avec `QualityStatus = OK`. "
        "Les lignes à revoir restent disponibles pour audit et amélioration continue."
    )

    qtab1, qtab2, qtab3, qtab4 = st.tabs([
        "Appariements",
        "Anomalies numériques",
        "Noms non matchés",
        "Alias",
    ])
    with qtab1:
        if "TournamentDate" in pair_quality.columns:
            pair_quality["TournamentDate"] = pair_quality["TournamentDate"].dt.date
        st.dataframe(display_for_ui(pair_quality), use_container_width=True, hide_index=True)
    with qtab2:
        if "TournamentDate" in numeric_issues.columns:
            numeric_issues["TournamentDate"] = numeric_issues["TournamentDate"].dt.date
        st.dataframe(display_for_ui(numeric_issues), use_container_width=True, hide_index=True)
    with qtab3:
        st.dataframe(display_for_ui(unmatched), use_container_width=True, hide_index=True)
    with qtab4:
        st.dataframe(display_for_ui(aliases), use_container_width=True, hide_index=True)




def tab_insights(matches: pd.DataFrame, pairs: pd.DataFrame) -> None:
    st.subheader("Insights clés enrichis")
    st.caption(
        "Synthèse dynamique construite sur l'ensemble des données consolidées. "
        "Les chiffres s'actualisent avec les nouvelles données, mais restent exploratoires : corrélation ≠ causalité."
    )

    if matches.empty:
        st.warning("Aucune donnée disponible pour les insights.")
        return

    ok_pairs = pairs.copy()
    if "QualityStatus" in ok_pairs.columns:
        ok_pairs = ok_pairs[ok_pairs["QualityStatus"].eq("OK")]

    better_pr_rate = ok_pairs["BetterPRWon"].mean() if not ok_pairs.empty and "BetterPRWon" in ok_pairs.columns else np.nan
    round_pr = matches.groupby("Round", as_index=False).agg(PRMoyen=("PR", "mean"), Matchs=("MatchID", "count"), DecisionsMoyennes=("Decisions", "mean")).sort_values("Round")
    best_round = round_pr.sort_values("PRMoyen", ascending=True).iloc[0] if not round_pr.empty else None
    worst_round = round_pr.sort_values("PRMoyen", ascending=False).iloc[0] if not round_pr.empty else None

    venue_delta = np.nan
    paired_delta = np.nan
    venue_p_value = np.nan
    if "VenueGroup" in matches.columns:
        cafes = matches.loc[matches["VenueGroup"].eq("Cafés"), "PR"].dropna()
        galerie = matches.loc[matches["VenueGroup"].eq("Galerie Loubat"), "PR"].dropna()
        if len(cafes) and len(galerie):
            venue_delta = galerie.mean() - cafes.mean()
        if len(cafes) >= 2 and len(galerie) >= 2:
            venue_p_value = stats.ttest_ind(galerie, cafes, equal_var=False, nan_policy="omit").pvalue

        player_venue = (
            matches.groupby(["PlayerName", "VenueGroup"], as_index=False)
            .agg(AvgPR=("PR", "mean"), Matchs=("MatchID", "count"))
        )
        paired = player_venue.pivot(index="PlayerName", columns="VenueGroup", values="AvgPR")
        if {"Cafés", "Galerie Loubat"}.issubset(set(paired.columns)):
            paired = paired.dropna(subset=["Cafés", "Galerie Loubat"])
            if not paired.empty:
                paired_delta = (paired["Galerie Loubat"] - paired["Cafés"]).mean()

    participation_note = "Pas assez de données"
    participation_r = np.nan
    participation_p = np.nan
    participation_improvement = np.nan
    participation_share = np.nan
    try:
        player_tournament, player_progress, sequence_curve, category_summary = build_participation_progression(matches, None)
        if not player_progress.empty:
            participation_improvement = player_progress["ImprovementFirstToLatest"].mean()
            participation_share = (player_progress["ImprovementFirstToLatest"] > 0).mean()
            clean = player_progress[["TournamentsObserved", "ImprovementFirstToLatest"]].replace([np.inf, -np.inf], np.nan).dropna()
            if len(clean) >= 3 and clean["TournamentsObserved"].nunique() > 1:
                participation_r, participation_p = stats.pearsonr(clean["TournamentsObserved"], clean["ImprovementFirstToLatest"])
                participation_note = interpret_correlation(float(participation_r), float(participation_p))
    except Exception:
        player_progress = pd.DataFrame()
        sequence_curve = pd.DataFrame()
        category_summary = pd.DataFrame()

    momentum_note = "Pas assez de données"
    momentum_wr_loss = np.nan
    momentum_wr_win = np.nan
    momentum_pr_loss = np.nan
    momentum_pr_win = np.nan
    try:
        momentum = build_momentum_dataset(matches, None)
        if not momentum.empty:
            momentum_wr_win = momentum.loc[momentum["AllWinsEarly"].eq(1), "FutureWinRate"].mean()
            momentum_wr_loss = momentum.loc[momentum["AllLossesEarly"].eq(1), "FutureWinRate"].mean()
            momentum_pr_win = momentum.loc[momentum["AllWinsEarly"].eq(1), "PRChangeAfterCutoff"].mean()
            momentum_pr_loss = momentum.loc[momentum["AllLossesEarly"].eq(1), "PRChangeAfterCutoff"].mean()
            if momentum["AllLossesEarly"].nunique() > 1:
                r_m, p_m = stats.pearsonr(momentum["AllLossesEarly"].astype(float), momentum["FutureWinRate"].astype(float))
                momentum_note = interpret_correlation(float(r_m), float(p_m))
    except Exception:
        momentum = pd.DataFrame()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Victoire du meilleur PR", pct(better_pr_rate))
    if best_round is not None:
        c2.metric("Meilleure ronde PR", f"R{int(best_round['Round'])} · {best_round['PRMoyen']:.2f}")
    else:
        c2.metric("Meilleure ronde PR", "—")
    c3.metric("Delta Galerie − Cafés", num(venue_delta, 2))
    c4.metric("Joueurs améliorés", pct(participation_share))

    st.markdown("### Lecture exécutive")
    insight_blocks = [
        (
            "1. Technique vs hasard",
            f"Le joueur avec le meilleur PR gagne **{pct(better_pr_rate)}** des matchs reconstruits OK. "
            "La compétence technique se convertit donc bien en avantage, mais de manière imparfaite : matchs courts, écarts de niveau parfois faibles et variance du backgammon gardent un poids important."
        ),
        (
            "2. Lieu et conditions de jeu",
            f"Le delta global **Galerie − Cafés** est de **{num(venue_delta, 2)} PR** "
            f"(p-value Welch : **{format_p_value(venue_p_value)}**). "
            f"À joueur comparable, le delta moyen est **{num(paired_delta, 2)} PR**. "
            "Une valeur négative indique une meilleure performance en Galerie."
        ),
        (
            "3. Fatigue et rythme de journée",
            f"La meilleure ronde moyenne est **R{int(best_round['Round']) if best_round is not None else '—'}**, "
            f"la plus difficile est **R{int(worst_round['Round']) if worst_round is not None else '—'}**. "
            "La pause déjeuner reste un point d'attention, mais son effet dépend du lieu, du format et de la longueur des matchs."
        ),
        (
            "4. Participation et progression",
            f"Les joueurs analysables améliorent en moyenne leur PR de **{num(participation_improvement, 2)}** entre premier et dernier tournoi, "
            f"avec **{pct(participation_share)}** de joueurs en amélioration. "
            f"Relation participation ↔ amélioration : **r={num(participation_r, 3)}**, p-value **{format_p_value(participation_p)}** ({participation_note})."
        ),
        (
            "5. Momentum / moral",
            f"Après un départ à 100% victoires, le taux de victoire futur moyen est **{pct(momentum_wr_win)}** ; "
            f"après 100% défaites, il est **{pct(momentum_wr_loss)}**. "
            f"Côté PR, les changements moyens sont respectivement **{num(momentum_pr_win, 2)}** et **{num(momentum_pr_loss, 2)}**. "
            f"Le signal statistique reste : {momentum_note}."
        ),
    ]

    for title, body in insight_blocks:
        st.markdown(
            f"""
<div class="vbc-insight-card">
<h4>{title}</h4>
<p>{body}</p>
</div>
""",
            unsafe_allow_html=True,
        )

    st.markdown("### Graphiques de synthèse")
    g1, g2 = st.columns(2)
    with g1:
        if "VenueGroup" in matches.columns:
            venue_round = (
                matches.groupby(["VenueGroup", "Round"], as_index=False)
                .agg(PRMoyen=("PR", "mean"), DecisionsMoyennes=("Decisions", "mean"), Matchs=("MatchID", "count"))
                .sort_values(["VenueGroup", "Round"])
            )
            fig = px.line(
                venue_round,
                x="Round",
                y="PRMoyen",
                color="VenueGroup",
                markers=True,
                title="PR moyen par ronde et lieu",
                labels=labels_fr({"Round": "Ronde", "PRMoyen": "PR moyen", "VenueGroup": "Groupe de lieu"}),
            )
            fig.add_vline(x=2.5, line_dash="dash", annotation_text="Pause déjeuner", annotation_position="top right")
            fig.update_yaxes(autorange="reversed")
            safe_plotly_chart(fig, "insights_round_venue")
    with g2:
        if not ok_pairs.empty and "PR_Difference_Abs" in ok_pairs.columns:
            diff = ok_pairs.dropna(subset=["PR_Difference_Abs", "BetterPRWon"]).copy()
            diff["PRDiffCategory"] = pd.cut(diff["PR_Difference_Abs"], bins=PR_DIFF_BINS, labels=PR_DIFF_LABELS, right=False, include_lowest=True)
            diff_stats = (
                diff.dropna(subset=["PRDiffCategory"])
                .groupby("PRDiffCategory", observed=False, as_index=False)
                .agg(Matchs=("MatchID", "count"), BetterPRWinRate=("BetterPRWon", "mean"))
            )
            fig = px.bar(
                diff_stats,
                x="PRDiffCategory",
                y="BetterPRWinRate",
                text=diff_stats["BetterPRWinRate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
                title="Victoire du meilleur PR par écart de niveau",
                labels=labels_fr({"PRDiffCategory": "Tranche d'écart PR", "BetterPRWinRate": "Taux de victoire"}),
                category_orders={"PRDiffCategory": PR_DIFF_LABELS},
            )
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            safe_plotly_chart(fig, "insights_prdiff_winrate")

    g3, g4 = st.columns(2)
    with g3:
        if "sequence_curve" in locals() and not sequence_curve.empty:
            curve = sequence_curve[sequence_curve["Players"].ge(2)].copy()
            if not curve.empty:
                fig = px.line(
                    curve,
                    x="TournamentNumber",
                    y="AvgPR",
                    color="PRCategory",
                    markers=True,
                    title="Progression moyenne par participation",
                    labels=labels_fr({"TournamentNumber": "N-ième tournoi joué", "AvgPR": "PR moyen", "PRCategory": "Catégorie PR"}),
                    category_orders={"PRCategory": PR_LABELS},
                )
                fig.update_yaxes(autorange="reversed")
                safe_plotly_chart(fig, "insights_participation_curve")
    with g4:
        if "momentum" in locals() and not momentum.empty:
            mom = (
                momentum.groupby(["CutoffRound", "StartState"], as_index=False)
                .agg(FutureWinRate=("FutureWinRate", "mean"), N=("PlayerName", "count"))
            )
            fig = px.bar(
                mom,
                x="CutoffRound",
                y="FutureWinRate",
                color="StartState",
                barmode="group",
                text=mom["FutureWinRate"].map(lambda v: f"{v:.0%}" if pd.notna(v) else ""),
                title="Taux de victoire futur selon le départ",
                labels=labels_fr({"CutoffRound": "Premiers tours considérés", "FutureWinRate": "Taux de victoire futur"}),
                category_orders={"StartState": ["100% victoires", "Mixte", "100% défaites"]},
            )
            fig.update_yaxes(tickformat=".0%", range=[0, 1])
            safe_plotly_chart(fig, "insights_momentum_wr")

    st.markdown("### Lecture synthétique")
    st.info(
        "Les VBC documentent bien la relation entre niveau technique et résultat, mais les nouveaux angles d'analyse montrent que la performance dépend aussi du contexte : "
        "lieu, fatigue, dynamique de journée, participation dans le temps et profils individuels. "
        "Les signaux les plus utiles sont ceux qui restent visibles à joueur comparable ou par catégorie PR ; les autres doivent rester exploratoires."
    )

    with st.expander("Tables utilisées pour ces insights"):
        if not round_pr.empty:
            st.markdown("#### PR moyen par ronde")
            st.dataframe(round_pr, use_container_width=True, hide_index=True)
        if "player_progress" in locals() and not player_progress.empty:
            st.markdown("#### Progression individuelle")
            st.dataframe(display_for_ui(player_progress), use_container_width=True, hide_index=True)
        if "momentum" in locals() and not momentum.empty:
            st.markdown("#### Momentum")
            st.dataframe(display_for_ui(momentum), use_container_width=True, hide_index=True)



def tab_methodology() -> None:
    st.subheader("Méthodologie")
    st.markdown(
        """
### Objectif
Transformer des exports de tournois de backgammon en un rapport analytique interactif, exploitable à la fois par le club et comme projet portfolio Data Analyst.

### Modèle de données
- `matches.csv` : une ligne = un joueur dans une ronde d'un tournoi.
- `match_pairs.csv` : une ligne = un match réel entre deux joueurs, reconstruit à partir des deux lignes joueur/adversaire.
- `tournament_summary.csv` : synthèse par tournoi.
- `player_overall.csv` : synthèse globale par joueur.
- `tournament_venues.csv` : métadonnées des lieux par tournoi.
- `bmab_players.csv` : enrichissement optionnel depuis les ratings publics BMAB, avec validation manuelle recommandée.
- `pair_quality_checks.csv` et `numeric_issues.csv` : tables d'audit qualité.

### Choix de nettoyage importants
- Les fichiers de tournoi d'origine étaient en format large : `Adv1`, `PR1`, `Victory1`, etc. Ils ont été normalisés en format long.
- Les dates de tournoi viennent des noms de fichiers CSV.
- Des corrections d’identité ont été appliquées : `Sami Tamim El Jarkas` → `Sami Tamim`, `Gildas Bouiilland` / `Gildas Bouiillland` → `Gildas Bouilland`, `Antoine Cantaloup` → `Antoine Canteloup`, `Eric Benichou` → `Eric Bénichou`, `Francois Tissot` → `François Tissot`.
- La valeur PR brute `7016` a été conservée en audit mais corrigée en `7.016` pour les analyses.
- Les matchs avec une seule ligne joueur/adversaire sont signalés comme `À revoir` (`Review`) et exclus par défaut des analyses de matchs reconstruits.

### Limites statistiques
- **Taille d’échantillon encore modeste** : les 18 premiers tournois donnent une base exploitable, mais certaines sous-analyses deviennent rapidement fragiles lorsqu’on filtre par joueur, ronde, catégorie PR, température ou rivalité.
- **Matchs relativement courts** : beaucoup de matchs sont joués sur des longueurs de 7 à 9 points. À cette échelle, un joueur peut mieux jouer techniquement mais perdre le match à cause de la variance naturelle du backgammon.
- **Variance naturelle élevée** : le backgammon combine compétence, décisions de cube, volatilité des dés et dynamique de match. Le PR mesure la qualité technique, mais le résultat d’un match reste bruité.
- **Biais de sélection des participants** : les joueurs qui participent aux VBC sont souvent déjà motivés par la compétition et le profil BMAB. L’amélioration observée du plateau peut donc venir d’une attraction de bons joueurs plutôt que d’un effet direct du tournoi sur le niveau.
- **Effet des joueurs très réguliers** : certains joueurs participent beaucoup plus souvent que d’autres. Ils pèsent donc davantage dans les moyennes globales et peuvent masquer les tendances des joueurs occasionnels.
- **Corrélation ≠ causalité** : les graphiques sur la fatigue, le lieu, la température, la durée de match ou le niveau adverse signalent des associations exploratoires. Ils ne prouvent pas à eux seuls une relation causale.
- **Proxy imparfaits** : le nombre de décisions est utilisé comme approximation de la durée ou complexité du match, et la météo extérieure de Paris ne représente pas nécessairement la température réelle dans la salle.

### Idées d'amélioration
- **Automatiser l’ingestion des nouveaux tournois** : dépôt CSV, validation du format, correction d’alias, contrôles qualité, puis régénération automatique des tables propres.
- **Renforcer les rapports joueurs** : suivre pour chaque joueur la progression, les lieux, les rondes, le momentum, les adversaires, BMAB, la régularité, la forme récente et la performance attendue vs réelle.
- **Ajouter une validation BMAB régulière** : relancer `scripts/update_bmab_players.py`, vérifier les correspondances, puis analyser les écarts entre PR VBC et Last 300 PR BMAB.
- **Ajouter un modèle de rating type Elo ou Glicko** pour suivre la force relative des joueurs dans le temps, en complément du PR technique.
- **Améliorer l’analyse fatigue** : ajouter les horaires réels des rondes, la durée réelle des pauses, l’ordre exact des matchs et la longueur cible de chaque match.
- **Enrichir la météo** : utiliser la température intérieure réelle si disponible, ou ajouter humidité, pression et saisonnalité en plus de la température extérieure de Paris.
- **Ajouter les données BMAB historiques** pour comparer la performance VBC avec le profil BMAB global de chaque joueur.
- **Comparer joueurs réguliers et occasionnels** : créer des cohortes de participation afin de séparer effet d’apprentissage, effet d’attraction et effet de composition du plateau.
- **Publier deux formats** : une version complète pour le club et une version courte “recruteur” orientée portfolio, avec lien vers GitHub et les graphiques clés.
        """
    )


def main() -> None:
    data = load_data()
    show_header()
    st.caption("Version full v16b — simulateur prédictif et import BMAB corrigé")
    filters = show_sidebar(data)

    matches = filter_matches(
        data["matches"],
        tournaments=filters["tournaments"],
        players=filters["players"],
        rounds=filters["rounds"],
        date_range=filters["date_range"],
        venues=filters["venues"],
        venue_groups=filters["venue_groups"],
    )
    pairs = filter_pairs(
        data["pairs"],
        tournaments=filters["tournaments"],
        players=filters["players"],
        rounds=filters["rounds"],
        date_range=filters["date_range"],
        include_review=filters["include_review"],
        venues=filters["venues"],
        venue_groups=filters["venue_groups"],
    )

    report, overview, venues_tab, players, rivalries, match_tab, advanced, performance_plus, statistics, insights, quality, methodology = st.tabs(
        ["Rapport", "Vue d'ensemble", "Lieux", "Joueurs", "Rivalités", "Matchs", "Analyse avancée", "Performance+", "Statistiques avancées", "Insights", "Qualité données", "Méthodologie"]
    )
    with report:
        tab_report_cover()
    with overview:
        tab_overview(matches, pairs)
    with venues_tab:
        tab_venues(matches, pairs, data.get("venues", pd.DataFrame()), data["players"])
    with players:
        tab_players(matches, pairs, data["players"], data.get("bmab", pd.DataFrame()))
    with rivalries:
        tab_rivalries(pairs)
    with match_tab:
        tab_matches(matches, pairs)
    with advanced:
        tab_advanced(matches, pairs)
    with performance_plus:
        tab_performance_plus(matches, pairs, data["players"], data.get("bmab", pd.DataFrame()))
    with statistics:
        tab_statistics(matches, pairs, data["players"])
    with insights:
        tab_insights(data["matches"], data["pairs"])
    with quality:
        tab_quality(data, filters)
    with methodology:
        tab_methodology()


if __name__ == "__main__":
    main()
