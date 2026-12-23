"""Every numeric claim of the project guide, recomputed. Writes outputs/guide_checks.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pkl_lib as L

OUT = L.ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def run():
    m = L.load_matches()
    t = L.team_matches(m)
    p = L.load_players()
    agg = L.load_agg()
    s = L.standings(t)
    at = L.all_time(s)
    pt = L.player_totals(p)
    ss = L.star_share(p, m)
    w, h, nrm, tie = L.welch_totals(m), L.home_binomial(m), L.normality(m), L.tie_chi2(m)
    corr, _ = L.corr_table(s, agg)
    cr = corr.set_index("metric").r
    per_season = m.groupby("season").agg(avg_total=("total", "mean"), tie_pct=("is_tie", lambda x: 100 * x.mean()),
                                         close_pct=("margin", lambda x: 100 * (x <= 3).mean()))
    finals = m[m.stage == "Final"].sort_values("season")
    champs = dict(zip(finals.season, finals.winner))
    pm = p.groupby(["game_id", "team"]).points.sum().rename("ps").reset_index()
    sc = pd.concat([m[["game_id", "team_1", "score_1"]].set_axis(["game_id", "team", "score"], axis=1),
                    m[["game_id", "team_2", "score_2"]].set_axis(["game_id", "team", "score"], axis=1)])
    pm = pm.merge(sc, on=["game_id", "team"])
    expect = np.where(m.score_1 > m.score_2, m.team_1, np.where(m.score_2 > m.score_1, m.team_2, "Tie"))
    wrong_winner = int((m.winner != expect).sum())
    rows = []

    def add(id_, claim, guide, got, tol=None, kind="num", note=""):
        if kind == "num":
            diff = abs(got - guide)
            status = "match" if diff <= tol[0] else ("close" if diff <= tol[1] else "differ")
        elif kind == "info":
            status = "info"
        else:
            status = "match" if got == guide else "differ"
        rows.append(dict(id=id_, claim=claim, guide=guide, computed=float(f"{got:.6g}") if kind == "num" else got,
                         status=status, note=note))

    # A. validation tests
    add("A1", "duplicated matches across seasons (date, teams, scores)", 0, int(m.duplicated(["match_date", "team_1", "team_2", "score_1", "score_2"]).sum()), kind="eq")
    add("A1b", "duplicates after dropping the season column", 0, int(m.drop(columns="season").duplicated().sum()), kind="eq")
    add("A2", "finals whose winner equals the known champion (of 10)", 10, int(sum(champs.get(k) == v for k, v in L.CHAMPIONS.items())), kind="eq")
    add("A3", "matches where winner disagrees with the scores", 0, wrong_winner, kind="eq")
    add("A4a", "team-matches with player data", 2094, len(pm), (0, 5))
    add("A4b", "team-matches where player points <= team score", 2092, int((pm.ps <= pm.score).sum()), (0, 5))
    add("A4c", "median player share of team score (%)", 77, 100 * (pm.ps / pm.score).median(), (1, 3))
    add("A5", "distinct teams after name mapping", 12, int(len(set(m.team_1) | set(m.team_2))), kind="eq")
    # data facts
    add("D1", "rows in matches / player points", "1064/13737", f"{len(m)}/{len(p)}", kind="eq")
    add("D2", "matches per season in S1-S4", 60, int(m[m.season <= 4].groupby("season").size().mean()), kind="eq")
    add("D3", "ties in total", 101, int(m.is_tie.sum()), (0, 3))
    # B. statistical tests
    add("B1a", "mean match total S1-4", 61.9, w["mean_s1_4"], (0.05, 0.3))
    add("B1b", "mean match total S5-10", 68.4, w["mean_s5_10"], (0.05, 0.3))
    add("B1c", "Welch p, log10 (guide: about 2e-16)", np.log10(2e-16), np.log10(max(w["p"], 1e-300)), (1, 3), note="order of magnitude only")
    add("B2a", "decisive home games", 335, h["n"], (3, 25), note="home = team whose home city equals the venue city; S8 bubble excluded")
    add("B2b", "home win rate (%)", 46.3, 100 * h["rate"], (0.5, 2))
    add("B2c", "binomial p", 0.19, h["p"], (0.02, 0.08))
    add("B3a", "Shapiro-Wilk p", 0.002, nrm["p"], (0.0005, 0.005), note="both reject normality")
    add("B3b", "skewness", 0.44, nrm["skew"], (0.02, 0.1))
    add("B4a", "r win% vs tackle points/match", 0.50, cr["tackle points / match"], (0.01, 0.05))
    add("B4b", "r win% vs tackle success %", 0.67, cr["tackle success %"], (0.01, 0.05))
    add("B5a", "r win% vs raid points/match", 0.20, cr["raid points / match"], (0.01, 0.05))
    add("B5b", "r win% vs raid success %", 0.29, cr["raid success %"], (0.01, 0.05))
    add("B6", "r win% vs points conceded/match", -0.57, cr["points conceded / match"], (0.01, 0.05))
    add("B6b", "r win% vs points scored/match", 0.48, cr["points scored / match"], (0.01, 0.05))
    add("B7", "tie-rate chi-square p", 0.96, tie["p"], (0.01, 0.05))
    # observations
    add("O1", "avg points per match S1", 68, per_season.avg_total[1], (0.6, 2))
    for sn in (2, 3, 4):
        add(f"O1s{sn}", f"avg points per match S{sn} (guide: about 59-60)", 59.5, per_season.avg_total[sn], (1.5, 3))
    add("O1b", "avg points per match S9", 72, per_season.avg_total[9], (0.6, 2))
    add("O1c", "avg points per match S10", 72, per_season.avg_total[10], (0.6, 2))
    add("O2", "matches decided by <= 3 points (%)", 34, 100 * (m.margin <= 3).mean(), (0.6, 2))
    add("O3a", "lowest season tie rate (%)", 6.7, per_season.tie_pct.min(), (0.1, 0.6))
    add("O3b", "highest season tie rate (%)", 11.7, per_season.tie_pct.max(), (0.1, 0.6))
    for tm, g in (("U Mumba", 53.8), ("Patna Pirates", 52.5), ("Gujarat Giants", 52.5), ("Tamil Thalaivas", 29.1), ("Telugu Titans", 29.2)):
        add(f"O4 {tm}", f"all-time win % {tm}", g, at.loc[tm, "win_pct"], (0.06, 0.5))
    add("O5a", "Tamil Thalaivas season-to-season std (pp)", 10, at.loc["Tamil Thalaivas", "season_std"], (0.5, 2))
    add("O5b", "Puneri Paltan season-to-season std (pp)", 21.5, at.loc["Puneri Paltan", "season_std"], (0.1, 1))
    add("O5c", "most volatile team", "Puneri Paltan", at.season_std.idxmax(), kind="eq")
    top = pt.head(3)
    add("O6a", "Pardeep Narwal points", 1236, top.iloc[0].points, (0, 20))
    add("O6b", "Pardeep Narwal Super-10s", 65, top.iloc[0].super10, (0, 3))
    add("O6c", "second scorer points (Maninder Singh)", 1021, top.iloc[1].points, (0, 20))
    add("O6d", "third scorer points (Rahul Chaudhari)", 953, top.iloc[2].points, (0, 20))
    add("O6e", "top scorer name", "Pardeep Narwal", top.iloc[0]["name"], kind="eq")
    add("O7", "top-2 scorers' share of team points (%)", 68, 100 * ss.share_of_player_pts.mean(), (1, 3),
        note=f"share of summed player points; as share of the team score it is {100 * ss.share_of_score.mean():.1f}%")
    add("O8", "largest correlation among the four main drivers", "tackle success %",
        cr[["tackle points / match", "tackle success %", "raid points / match", "raid success %"]].idxmax(), kind="eq")
    # cleaning claims
    raw = pd.read_csv(L.DATA / "pkl_player_match_points.csv")
    add("C1", "venue spellings in the source", 42, int(pd.read_csv(L.DATA / "pkl_matches_s1_s10.csv").venue.nunique()), (0, 1), note="DATA_PROFILE.md also lists 43 unique venues")
    add("C2", "player_role blank (%)", 35, 100 * raw.player_role.isna().mean(), (1, 3))
    add("C3", "player rows still Unknown after filling (guide: else Unknown)", "n/a", int((p.player_role == "Unknown").sum()), kind="info")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "guide_checks.csv", index=False)
    return df, dict(m=m, t=t, p=p, agg=agg, s=s, at=at, pt=pt, ss=ss, corr=corr, per_season=per_season,
                    w=w, h=h, nrm=nrm, tie=tie, champs=champs, pm=pm)


if __name__ == "__main__":
    df, _ = run()
    print(df.status.value_counts().to_dict())
    (OUT / "claims_dump.txt").write_text(df.to_string())
