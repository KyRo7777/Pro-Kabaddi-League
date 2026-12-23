"""Cleaning and analysis helpers for the Pro Kabaddi League project (seasons 1-10)."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

CHAMPIONS = {1: "Jaipur Pink Panthers", 2: "U Mumba", 3: "Patna Pirates", 4: "Patna Pirates",
             5: "Patna Pirates", 6: "Bengaluru Bulls", 7: "Bengal Warriors",
             8: "Dabang Delhi K.C.", 9: "Jaipur Pink Panthers", 10: "Puneri Paltan"}

# ---------- cleaning helpers ----------
_CANON = {"dabangdelhi": "Dabang Delhi K.C.", "dabangdelhikc": "Dabang Delhi K.C.",
          "upyoddha": "U.P. Yoddha", "upyoddhas": "U.P. Yoddha"}


def clean_team(name):
    """Map every spelling of a franchise to one canonical name (Tie stays Tie)."""
    s = str(name).strip()
    return _CANON.get(re.sub(r"[^a-z]", "", s.lower()), s)


def fix_text(s):
    """Repair UTF-8 text that was read as cp1252 (mojibake in the venue names)."""
    if not isinstance(s, str):
        return s
    try:
        return s.encode("cp1252").decode("utf8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return s


_CITY_RULES = [("shaheed vijay", "Greater Noida"), ("noida", "Noida"), ("dome", "Mumbai"),
               ("nsci", "Mumbai"), ("kanteerava", "Bengaluru"), ("sheraton", "Bengaluru"),
               ("netaji", "Kolkata"), ("patliputra", "Patna"), ("sawai man", "Jaipur"),
               ("sms indoor", "Jaipur"), ("thyagaraj", "Delhi"), ("chhatrapati", "Pune"),
               ("shivchhatrapati", "Pune"), ("balewadi", "Pune"), ("gachibowli", "Hyderabad"),
               ("balayogi", "Hyderabad"), ("jawaharlal", "Chennai"), ("sdat", "Chennai"),
               ("motilal", "Sonepat"), ("babu banarasi", "Lucknow"), ("mankapur", "Gonda"),
               ("transstadia", "Ahmedabad"), ("tau devilal", "Panchkula")]


def venue_city(v):
    """Keyword -> city map; 'Unknown' when the source has no venue."""
    if not isinstance(v, str) or not v.strip():
        return "Unknown"
    low = fix_text(v).lower()
    for key, city in _CITY_RULES:
        if key in low:
            return city
    if "rajiv gandhi" in low:
        return "Kochi" if "kochi" in low else "Hyderabad"
    return low.split(",")[-1].strip().title()


HOME_CITIES = {"U Mumba": {"Mumbai"}, "Jaipur Pink Panthers": {"Jaipur"}, "Dabang Delhi K.C.": {"Delhi"},
               "Bengaluru Bulls": {"Bengaluru"}, "Bengal Warriors": {"Kolkata"}, "Patna Pirates": {"Patna"},
               "Puneri Paltan": {"Pune"}, "Telugu Titans": {"Hyderabad"}, "Tamil Thalaivas": {"Chennai"},
               "Gujarat Giants": {"Ahmedabad"}, "Haryana Steelers": {"Sonepat", "Panchkula"},
               "U.P. Yoddha": {"Lucknow", "Gonda", "Greater Noida", "Noida"}}


def norm_role(r):
    """Collapse the 25 spellings of player_role to Raider / Defender / All-rounder (else NaN)."""
    if not isinstance(r, str):
        return np.nan
    t = re.sub(r"[^a-z]", "", fix_text(r).lower().replace("\xa0", " "))
    if "allround" in t:
        return "All-rounder"
    if "defender" in t or "cover" in t or "corner" in t:
        return "Defender"
    if "raider" in t:
        return "Raider"
    return np.nan


# ---------- loaders ----------
def load_matches():
    m = pd.read_csv(DATA / "pkl_matches_s1_s10.csv")
    for c in ("team_1", "team_2", "winner"):
        m[c] = m[c].map(clean_team)
    m["match_date"] = pd.to_datetime(m["match_date"])
    m["venue"] = m["venue"].map(fix_text)
    m["city"] = m["venue"].map(venue_city)
    m["total"] = m.score_1 + m.score_2
    m["is_tie"] = m.winner.eq("Tie")
    home1 = [(c in HOME_CITIES.get(t, set())) and s != 8 for t, c, s in zip(m.team_1, m.city, m.season)]
    home2 = [(c in HOME_CITIES.get(t, set())) and s != 8 for t, c, s in zip(m.team_2, m.city, m.season)]
    m["home_team"] = np.where(home1 & ~np.array(home2), m.team_1, np.where(np.array(home2) & ~np.array(home1), m.team_2, ""))
    return m


def team_matches(m):
    """Wide match table -> long team-match table (2 rows per match)."""
    a = m.rename(columns={"team_1": "team", "score_1": "pf", "team_2": "opp", "score_2": "pa"})
    b = m.rename(columns={"team_2": "team", "score_2": "pf", "team_1": "opp", "score_1": "pa"})
    cols = ["season", "game_id", "match_date", "stage", "team", "opp", "pf", "pa", "winner", "home_team"]
    t = pd.concat([a[cols], b[cols]], ignore_index=True)
    t["result"] = np.where(t.pf > t.pa, "W", np.where(t.pf < t.pa, "L", "T"))
    t["is_home"] = t.team.eq(t.home_team)
    return t.drop(columns=["winner"]).sort_values(["season", "game_id", "team"]).reset_index(drop=True)


def load_players():
    p = pd.read_csv(DATA / "pkl_player_match_points.csv")
    p["team"] = p["team"].map(clean_team)
    p["role_raw"] = p["player_role"]
    p["player_role"] = p["player_role"].map(norm_role)
    ps = pd.read_csv(DATA / "all_seasons_player_stats_rounded.csv")
    ps["role"] = ps["player_position_name"].map(norm_role)
    lookup = ps.dropna(subset=["role"]).groupby("player_id_clean")["role"].agg(lambda s: s.mode().iat[0])
    miss = p.player_role.isna()
    p.loc[miss, "player_role"] = p.loc[miss, "player_id"].map(lookup)
    p["player_role"] = p["player_role"].fillna("Unknown")
    return p


def load_player_stats():
    ps = pd.read_csv(DATA / "all_seasons_player_stats_rounded.csv")
    ps["team_full_name"] = ps["team_full_name"].map(clean_team)
    return ps


def load_agg():
    a = pd.read_csv(DATA / "PKL_AggregatedTeamStats.csv")
    a = a[a.season.astype(str) != "all"].copy()
    a["season"] = a.season.astype(int)
    a["team_name"] = a.team_name.map(clean_team)
    return a


def _pct_to_num(s):
    return pd.to_numeric(s.astype(str).str.rstrip("%"), errors="coerce")


def load_raiders():
    r = pd.read_csv(DATA / "AllSeasons_AllTeams_RaiderSuccessRate.csv")
    r = r.loc[:, ~r.columns.str.startswith("Unnamed")].copy()
    r["team"] = r["team"].map(clean_team)
    r["raw_successful"] = r["Successful Raids"]
    r["Successful Raids"] = (_pct_to_num(r["Successful Raids"]) / 100).round().astype(int)
    r["success_pct"] = (100 * r["Successful Raids"] / r["Total Raids"]).round(1)
    return r


def load_defenders():
    d = pd.read_csv(DATA / "AllSeasons_AllTeams_DefenderSuccessRate.csv")
    d = d.loc[:, ~d.columns.str.startswith("Unnamed")].copy()
    d["Team"] = d["Team"].map(clean_team)
    d["success_pct"] = (100 * d["Successful Tackles"] / d["Total Tackles"]).round(1)
    return d


# ---------- derived tables ----------
def standings(t):
    g = t.groupby(["season", "team"])
    s = g.agg(played=("result", "size"), wins=("result", lambda x: (x == "W").sum()),
              losses=("result", lambda x: (x == "L").sum()), ties=("result", lambda x: (x == "T").sum()),
              pf=("pf", "sum"), pa=("pa", "sum")).reset_index()
    s["win_pct"] = 100 * s.wins / s.played
    return s


def all_time(s):
    a = s.groupby("team")[["played", "wins", "losses", "ties"]].sum()
    a["win_pct"] = 100 * a.wins / a.played
    a["season_std"] = s.groupby("team").win_pct.std()
    a["seasons"] = s.groupby("team").size()
    return a.sort_values("win_pct", ascending=False)


def player_totals(p):
    names = p.groupby("player_id")["player_name"].agg(lambda s: s.mode().iat[0])
    g = p.groupby("player_id")
    o = pd.DataFrame({"points": g.points.sum(), "matches": g.size(),
                      "super10": g.points.apply(lambda x: int((x >= 10).sum()))})
    o["name"] = names
    return o.sort_values("points", ascending=False)


def star_share(p, m):
    """Share of a team's score taken by its top-2 scorers in each team-match."""
    top = (p.sort_values("points", ascending=False).groupby(["game_id", "team"]).head(2)
            .groupby(["game_id", "team"]).points.sum().rename("top2"))
    tot = p.groupby(["game_id", "team"]).points.sum().rename("player_sum")
    x = pd.concat([top, tot], axis=1).reset_index()
    sc = pd.concat([m[["game_id", "team_1", "score_1"]].set_axis(["game_id", "team", "score"], axis=1),
                    m[["game_id", "team_2", "score_2"]].set_axis(["game_id", "team", "score"], axis=1)])
    x = x.merge(sc, on=["game_id", "team"], how="left")
    x["share_of_score"] = x.top2 / x.score
    x["share_of_player_pts"] = x.top2 / x.player_sum
    x["player_share_of_score"] = x.player_sum / x.score
    return x


# ---------- statistical tests ----------
def welch_totals(m):
    a = m.loc[m.season <= 4, "total"]
    b = m.loc[m.season >= 5, "total"]
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return dict(mean_s1_4=a.mean(), mean_s5_10=b.mean(), t=t, p=p, n1=len(a), n2=len(b))


def home_binomial(m):
    d = m[(m.home_team != "") & (~m.is_tie)]
    wins = int((d.winner == d.home_team).sum())
    r = stats.binomtest(wins, len(d), 0.5)
    return dict(n=len(d), home_wins=wins, rate=wins / len(d), p=r.pvalue)


def normality(m):
    w, p = stats.shapiro(m.total)
    return dict(W=w, p=p, skew=float(stats.skew(m.total)), n=len(m))


def tie_chi2(m):
    ct = pd.crosstab(m.season, m.is_tie)
    chi, p, dof, _ = stats.chi2_contingency(ct)
    return dict(chi2=chi, p=p, dof=dof)


def corr_table(standing, agg):
    x = standing.merge(agg, left_on=["season", "team"], right_on=["season", "team_name"], how="inner")
    cols = {"tackle points / match": "team-tackle-points_per-match",
            "tackle success %": "team-successful-tackle-percent_value",
            "raid points / match": "team-raid-points_per-match",
            "raid success %": "team-successful-raid-percent_value",
            "points conceded / match": "team-total-points-conceded_per-match",
            "points scored / match": "team-total-points_per-match",
            "all-outs inflicted / match": "team-all-outs-inflicted_per-match",
            "all-outs conceded / match": "team-all-outs-conceded_per-match"}
    rows = []
    for k, c in cols.items():
        d = x[["win_pct", c]].dropna()
        r, p = stats.pearsonr(d.win_pct, d[c])
        rows.append(dict(metric=k, r=r, p=p, n=len(d)))
    return pd.DataFrame(rows), x
