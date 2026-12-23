"""Builds and executes pkl_eda.ipynb (cleaning log -> EDA -> tests table -> what wins).

The notebook is self-contained: the helper code from src/pkl_lib.py and src/claims.py is copied into its cells,
so it also runs on Kaggle or anywhere else that has the data folder.
Usage: python src/build_notebook.py [--no-run]
"""
import re
import sys
from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
lib = (ROOT / "src" / "pkl_lib.py").read_text()
lib = lib.replace('ROOT = Path(__file__).resolve().parents[1]\nDATA = ROOT / "data"\n', "ROOT = DATA.parent\n")
lib = lib.replace('"""Cleaning and analysis helpers for the Pro Kabaddi League project (seasons 1-10)."""\n', "")
clm = (ROOT / "src" / "claims.py").read_text()
clm = clm[clm.index("def run():"):clm.index('if __name__ == "__main__":')]

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
C = []
C.append(md("""# Pro Kabaddi League: what wins matches?

Seasons 1-10 (2014 - March 2024). This notebook follows the project guide: **cleaning log -> EDA -> tests table -> "what wins" analysis**.
Every number in the guide is recomputed and compared in the last section.

| Part | What it does |
|---|---|
| 1 | Load the eight CSV files and check the match table is not the broken Kaggle file |
| 2 | Cleaning log: ten data problems, each with evidence before and after |
| 3 | Exploratory analysis: seasons, teams, players, venues |
| 4 | Data-validation tests and statistical tests |
| 5 | What wins matches: raiding or tackling? |
| 6 | Every guide claim recomputed (match / close / differ) |"""))
C.append(code("""import sys
import types
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

pd.set_option("display.width", 160, "display.max_columns", 30, "display.max_rows", 60)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E6E9EF",
                     "axes.titleweight": "bold", "figure.dpi": 100})
NAVY, SAFFRON, TEAL, GREY, RED = "#1B2A49", "#F28C28", "#1B998B", "#8A94A6", "#C8553D"


def find_data():
    here = [Path("data"), Path("../data"), Path("/kaggle/working/data")] + sorted(Path("/kaggle/input").glob("*/data"))
    for p in here:
        if (p / "pkl_matches_s1_s10.csv").exists():
            return p.resolve()
    raise FileNotFoundError("data folder with pkl_matches_s1_s10.csv not found")


DATA = find_data()
print("data folder:", DATA)"""))
C.append(md("## Helper code\nThe same functions live in `src/pkl_lib.py` (cleaning, derived tables, tests). They are shown here so the notebook stands on its own."))
C.append(code(lib))
C.append(md("## 1. Data\nEight files. The guide warns that the suggested Kaggle \"all seasons\" file is broken (all ten seasons are copies of season 10), so the match table here was rebuilt from kabaddiPy's match JSON with `scripts/build_matches.py`. The check below must show zero duplicates."))
C.append(code("""files = ["pkl_matches_s1_s10", "pkl_player_match_points", "all_seasons_player_stats_rounded", "AllSeasons_AllTeams_RaiderSuccessRate",
         "AllSeasons_AllTeams_DefenderSuccessRate", "PKL_AggregatedTeamStats", "ALL_Raider_Skills_Merged", "ALL_Defensive_Skills_Merged"]
inv = pd.DataFrame([(f, *pd.read_csv(DATA / (f + ".csv")).shape) for f in files], columns=["file", "rows", "columns"])
raw_m = pd.read_csv(DATA / "pkl_matches_s1_s10.csv")
print("duplicated matches once the season column is dropped:", raw_m.drop(columns="season").duplicated().sum(), "(guide: 0)")
inv"""))
C.append(md("## 2. Cleaning log\nEach row of the guide's cleaning table, with the evidence that the problem exists and that the fix worked."))
C.append(code("""m, t, p, agg = load_matches(), None, load_players(), load_agg()
t = team_matches(m)
raw_p = pd.read_csv(DATA / "pkl_player_match_points.csv")
rr, dd = pd.read_csv(DATA / "AllSeasons_AllTeams_RaiderSuccessRate.csv"), pd.read_csv(DATA / "AllSeasons_AllTeams_DefenderSuccessRate.csv")
raid, dfn = load_raiders(), load_defenders()
raw_agg = pd.read_csv(DATA / "PKL_AggregatedTeamStats.csv")
log = [
    (1, "Broken Kaggle file (duplicated seasons)", "rebuilt from source JSON", f"{raw_m.drop(columns='season').duplicated().sum()} duplicate rows"),
    (2, "Team names change over time", f"{len(set(raw_m.team_1) | set(raw_m.team_2))} spellings", f"{len(set(m.team_1) | set(m.team_2))} franchises"),
    (3, "Venue names inconsistent", f"{raw_m.venue.nunique()} spellings, {raw_m.venue.isna().sum()} missing", f"{m.city.nunique()} host cities (incl. Unknown)"),
    (4, "Dates in two source formats", "text, ISO in the CSV", f"{m.match_date.dt.year.min()} to {m.match_date.dt.year.max()} parsed as dates"),
    (5, "Ties stored as a scoreline", "winner = 'Tie'", f"{int(m.is_tie.sum())} ties; result W/L/T per team"),
    (6, "Wide match table", f"{len(m)} rows", f"{len(t)} team-match rows"),
    (7, "Aggregate file has season = 'all' rows", f"{(raw_agg.season.astype(str) == 'all').sum()} summary rows", f"{len(agg)} team-seasons, season is int"),
    (8, "Success-rate files: % as text, corrupted counts, Unnamed columns", f"{rr['Successful Raids'].astype(str).str.endswith('%').sum()} raider counts like 13200%, {sum(c.startswith('Unnamed') for c in rr.columns)+sum(c.startswith('Unnamed') for c in dd.columns)} Unnamed columns",
     f"recomputed rate; max successful/total = {(raid['Successful Raids'] / raid['Total Raids']).max():.2f}"),
    (9, "player_role blank", f"{100 * raw_p.player_role.isna().mean():.1f}% blank, {raw_p.player_role.nunique()} spellings", f"{(p.player_role == 'Unknown').sum()} rows Unknown; roles: {sorted(p.player_role.unique())}"),
    (10, "Join keys", "player names vary", f"joined on player_id ({p.player_id.nunique()} ids, {p.player_name.nunique()} names)"),
]
pd.DataFrame(log, columns=["#", "issue", "before", "after"])"""))
C.append(md("## 3. Exploratory analysis\n### 3.1 Seasons: scoring, margins, ties"))
C.append(code("""season = m.groupby("season").agg(matches=("game_id", "size"), avg_total=("total", "mean"), avg_margin=("margin", "mean"),
                                 tie_pct=("is_tie", lambda x: 100 * x.mean()), close_pct=("margin", lambda x: 100 * (x <= 3).mean())).round(2)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
ax[0].plot(season.index, season.avg_total, marker="o", color=NAVY); ax[0].set(title="Average points per match", xlabel="Season")
ax[1].plot(season.index, season.avg_margin, marker="o", color=TEAL); ax[1].set(title="Average winning margin", xlabel="Season")
ax[2].plot(season.index, season.tie_pct, marker="o", color=SAFFRON, label="Ties %"); ax[2].plot(season.index, season.close_pct, marker="s", color=NAVY, label="Margin <= 3 %")
ax[2].set(title="Ties and close games", xlabel="Season"); ax[2].legend(frameon=False)
plt.tight_layout(); plt.show()
season"""))
C.append(md("### 3.2 Teams: standings, champions, consistency"))
C.append(code("""s = standings(t)
at = all_time(s)
finals = m[m.stage == "Final"].sort_values("season")
champs = dict(zip(finals.season, finals.winner))
at["titles"] = pd.Series(champs).value_counts().reindex(at.index).fillna(0).astype(int)
print("champions:", {int(k): v for k, v in champs.items()})
pv = s.pivot(index="team", columns="season", values="win_pct").loc[at.index]
fig, ax = plt.subplots(1, 2, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
im = ax[0].imshow(pv.values, cmap="RdYlGn", vmin=15, vmax=85, aspect="auto"); ax[0].grid(False)
ax[0].set_xticks(range(10), range(1, 11)); ax[0].set_yticks(range(12), pv.index, fontsize=8)
for i in range(12):
    for j in range(10):
        if not np.isnan(pv.values[i, j]):
            ax[0].text(j, i, f"{pv.values[i, j]:.0f}" + ("*" if champs.get(j + 1) == pv.index[i] else ""), ha="center", va="center", fontsize=8)
ax[0].set_title("Win % by team and season (* = champion)")
ax[1].scatter(at.win_pct, at.season_std, color=TEAL, s=60)
for k, r in at.iterrows():
    ax[1].annotate(k.split()[0], (r.win_pct, r.season_std), xytext=(4, 3), textcoords="offset points", fontsize=8)
ax[1].set(title="Consistency", xlabel="All-time win %", ylabel="Std of season win % (pp)")
plt.tight_layout(); plt.show()
at.round(1)"""))
C.append(md("### 3.3 Players: top scorers, Super-10s, star dependence"))
C.append(code("""pt = player_totals(p)
ss = star_share(p, m)
print(f"A team's top-2 scorers make {100 * ss.share_of_player_pts.mean():.1f}% of its player points in a match (guide: 68%)")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
x = pt.head(12).iloc[::-1]; ax[0].barh(x["name"], x.points, color=NAVY); ax[0].set(title="Top scorers (points)")
x = pt.sort_values("super10", ascending=False).head(10).iloc[::-1]; ax[1].barh(x["name"], x.super10, color=SAFFRON); ax[1].set(title="Super-10 leaders")
q = raid[raid["Total Raids"] >= 100]; ax[2].scatter(q["Total Raids"], q.success_pct, color=TEAL, s=20); ax[2].set(title="Raid success % vs volume (100+ raids)", xlabel="Raids")
plt.tight_layout(); plt.show()
pt.head(10)[["name", "points", "matches", "super10"]]"""))
C.append(md("### 3.4 Venues: host cities and neutral venues"))
C.append(code("""cities = m.groupby(["city", "season"]).size().unstack(fill_value=0)
cities["total"] = cities.sum(axis=1)
cities.sort_values("total", ascending=False)"""))
C.append(md("## 4. Tests\n### 4.1 Data-validation tests"))
C.append(code("""pm = p.groupby(["game_id", "team"]).points.sum().rename("ps").reset_index()
sc = pd.concat([m[["game_id", "team_1", "score_1"]].set_axis(["game_id", "team", "score"], axis=1), m[["game_id", "team_2", "score_2"]].set_axis(["game_id", "team", "score"], axis=1)])
pm = pm.merge(sc, on=["game_id", "team"])
bad = pm[pm.ps > pm.score]
expect = np.where(m.score_1 > m.score_2, m.team_1, np.where(m.score_2 > m.score_1, m.team_2, "Tie"))
val = pd.DataFrame([
    ("No duplicated matches (date, teams, scores)", "0", str(int(m.duplicated(["match_date", "team_1", "team_2", "score_1", "score_2"]).sum()))),
    ("Every final's winner is the known champion", "10 of 10", f"{sum(champs.get(k) == v for k, v in CHAMPIONS.items())} of 10"),
    ("winner is consistent with the scores", "0 mismatches", f"{int((m.winner != expect).sum())} mismatches"),
    ("Player points per team-match <= team score", "2,092 of 2,094", f"{len(pm) - len(bad):,} of {len(pm):,}"),
    ("Distinct teams after name mapping", "12", str(len(set(m.team_1) | set(m.team_2)))),
], columns=["test", "guide", "this run"])
print("the exceptions:"); print(bad.merge(m[["game_id", "season", "match_name"]].drop_duplicates("game_id"), on="game_id"))
val"""))
C.append(md("### 4.2 Statistical tests"))
C.append(code("""w, h, nrm, tie = welch_totals(m), home_binomial(m), normality(m), tie_chi2(m)
corr, cx = corr_table(s, agg)
cr = corr.set_index("metric").r
tests = pd.DataFrame([
    ("1", "Average match total is the same in S1-4 and S5-10", "Welch t-test", f"{w['mean_s1_4']:.1f} vs {w['mean_s5_10']:.1f} points, p = {w['p']:.1e}", "Reject: scoring went up"),
    ("2", "No home advantage (home win rate = 50%)", "Binomial test", f"home won {100 * h['rate']:.1f}% of {h['n']} decisive games, p = {h['p']:.2f}", "No home advantage"),
    ("3", "Match totals are normal", "Shapiro-Wilk + Q-Q", f"p = {nrm['p']:.1e}, skew {nrm['skew']:.2f}", "Reject: mildly right-skewed"),
    ("4", "Win % unrelated to tackle points", "Pearson", f"r = {cr['tackle points / match']:.2f} (tackle success %: {cr['tackle success %']:.2f})", "Related"),
    ("5", "Win % unrelated to raid points", "Pearson", f"r = {cr['raid points / match']:.2f} (raid success %: {cr['raid success %']:.2f})", "Weakly related"),
    ("6", "Win % unrelated to points conceded", "Pearson", f"r = {cr['points conceded / match']:.2f}", "Strongly related (negative)"),
    ("7", "Tie rate is the same across seasons", "Chi-square", f"chi2 = {tie['chi2']:.1f}, p = {tie['p']:.2f}", "Fail to reject: stable"),
], columns=["#", "H0", "test", "result", "decision"])
tests"""))
C.append(md("### 4.3 Is the normality problem a worry? Q-Q plot"))
C.append(code("""fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
stats.probplot(m.total, dist="norm", plot=ax[0]); ax[0].set_title("Q-Q plot of match totals")
ax[1].hist(m.total, bins=30, color=NAVY); ax[1].set(title="Match totals", xlabel="Points")
plt.tight_layout(); plt.show()"""))
C.append(md("## 5. What wins: raiding or tackling?\nSeason win % against team statistics (team-seasons from the aggregate file)."))
C.append(code("""names = {"win_pct": "Win %", "team-tackle-points_per-match": "Tackle pts", "team-successful-tackle-percent_value": "Tackle succ %", "team-raid-points_per-match": "Raid pts",
         "team-successful-raid-percent_value": "Raid succ %", "team-total-points-conceded_per-match": "Conceded", "team-total-points_per-match": "Scored",
         "team-all-outs-inflicted_per-match": "All-outs for", "team-all-outs-conceded_per-match": "All-outs against"}
cm = cx[list(names)].rename(columns=names).corr()
fig, ax = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1.3, 1, 1]})
ax[0].imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1); ax[0].grid(False)
ax[0].set_xticks(range(len(cm)), cm.columns, rotation=45, ha="right", fontsize=8); ax[0].set_yticks(range(len(cm)), cm.columns, fontsize=8)
for i in range(len(cm)):
    for j in range(len(cm)):
        ax[0].text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=7)
for a, c, lab, col in ((ax[1], "team-successful-tackle-percent_value", "Tackle success %", TEAL), (ax[2], "team-successful-raid-percent_value", "Raid success %", SAFFRON)):
    z = cx[["win_pct", c]].dropna(); a.scatter(z[c], z.win_pct, color=col, s=24)
    k, b = np.polyfit(z[c], z.win_pct, 1); xs = np.linspace(z[c].min(), z[c].max(), 10); a.plot(xs, k * xs + b, color=NAVY)
    a.set(title=f"Win % vs {lab} (r = {z.win_pct.corr(z[c]):.2f})", xlabel=lab, ylabel="Win %")
plt.tight_layout(); plt.show()
corr.round(3)"""))
C.append(md("**Reading.** Tackle success % (r = 0.66) and conceding fewer points (r = -0.57) track winning much more closely than raid success % (r = 0.29) or raid points (r = 0.20). In this data, defence wins matches; raiding adds less. Correlation across team-seasons is not causation, and the tackle-rate columns exist for the later seasons only (n is in the table above)."))
C.append(md("## 6. Every guide claim, recomputed\n`match` = within rounding, `close` = small difference, `differ` = the guide's number is not reproduced. Notes explain each difference."))
C.append(code("""OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
L = types.SimpleNamespace(**{k: v for k, v in globals().items() if not k.startswith("_")})
""" + clm.replace("def run():", "def run_claims():", 1) + """
checks, _ = run_claims()
print(checks.status.value_counts().to_dict())
checks[["id", "claim", "guide", "computed", "status", "note"]]"""))
nb = nbf.v4.new_notebook(cells=C)
nb.metadata = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
if "--no-run" not in sys.argv:
    NotebookClient(nb, timeout=600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
for c in nb.cells:
    c.metadata.pop("execution", None)
nb.metadata.pop("widgets", None)
nbf.write(nb, str(ROOT / "pkl_eda.ipynb"))
print("wrote pkl_eda.ipynb", len(nb.cells), "cells")
