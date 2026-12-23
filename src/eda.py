"""Charts and tables for the PKL analysis. Writes images/*.png, outputs/*.csv and outputs/results.json."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import claims
import pkl_lib as L

IMG, OUT = L.ROOT / "images", L.ROOT / "outputs"
IMG.mkdir(exist_ok=True)
NAVY, SAFFRON, TEAL, GREY, RED = "#1B2A49", "#F28C28", "#1B998B", "#8A94A6", "#C8553D"
plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GREY, "axes.labelcolor": NAVY, "xtick.color": NAVY, "ytick.color": NAVY,
                     "axes.titleweight": "bold", "axes.titlesize": 11, "axes.titlecolor": NAVY,
                     "axes.grid": True, "grid.color": "#E6E9EF", "grid.linewidth": 0.7, "axes.axisbelow": True})
SHORT = {"Bengal Warriors": "Bengal", "Bengaluru Bulls": "Bengaluru", "Dabang Delhi K.C.": "Delhi",
         "Gujarat Giants": "Gujarat", "Haryana Steelers": "Haryana", "Jaipur Pink Panthers": "Jaipur",
         "Patna Pirates": "Patna", "Puneri Paltan": "Pune", "Tamil Thalaivas": "Tamil",
         "Telugu Titans": "Telugu", "U Mumba": "Mumbai", "U.P. Yoddha": "UP"}


def save(fig, name):
    fig.savefig(IMG / name, dpi=140, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def tables(d):
    m, s, at, pt, corr, ps = d["m"], d["s"], d["at"], d["pt"], d["corr"], d["per_season"]
    season = m.groupby("season").agg(matches=("game_id", "size"), avg_total=("total", "mean"),
                                     avg_margin=("margin", "mean"), tie_pct=("is_tie", lambda x: 100 * x.mean()),
                                     close_pct=("margin", lambda x: 100 * (x <= 3).mean())).round(2)
    season["champion"] = pd.Series(d["champs"])
    season.to_csv(OUT / "season_summary.csv")
    titles = pd.Series(d["champs"]).value_counts()
    a = at.copy()
    a["titles"] = [int(titles.get(k, 0)) for k in a.index]
    a.round(2).to_csv(OUT / "team_alltime.csv")
    s.round(2).to_csv(OUT / "standings_by_season.csv", index=False)
    pt.head(25).to_csv(OUT / "top_players.csv", index=False)
    corr.round(4).to_csv(OUT / "correlations.csv", index=False)
    return season, a


def fig_dashboard(d, season, a):
    m, pt, corr = d["m"], d["pt"], d["corr"]
    fig = plt.figure(figsize=(15, 9.4))
    fig.text(0.02, 0.965, "Pro Kabaddi League, seasons 1-10: what wins matches", fontsize=21, fontweight="bold", color=NAVY, va="center")
    fig.text(0.02, 0.925, f"{len(m):,} matches   |   12 franchises   |   {int(m.is_tie.sum())} ties   |   {100 * (m.margin <= 3).mean():.0f}% decided by 3 points or fewer   |   tackling matters more than raiding",
             fontsize=11.5, color=GREY, va="center")
    gs = fig.add_gridspec(2, 3, top=0.87, bottom=0.06, hspace=0.45, wspace=0.32, left=0.05, right=0.98)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(season.index, season.avg_total, marker="o", color=NAVY, lw=2.2)
    ax.axhline(d["w"]["mean_s1_4"], color=GREY, ls="--", lw=1)
    ax.axhline(d["w"]["mean_s5_10"], color=SAFFRON, ls="--", lw=1)
    ax.set(title="Points per match by season", xlabel="Season", ylabel="Total points", xticks=range(1, 11))
    ax.text(10, d["w"]["mean_s5_10"] + 0.4, f"S5-10 avg {d['w']['mean_s5_10']:.1f}", ha="right", color=SAFFRON, fontsize=9)
    ax.text(10, d["w"]["mean_s1_4"] - 1.4, f"S1-4 avg {d['w']['mean_s1_4']:.1f}", ha="right", color=GREY, fontsize=9)
    ax = fig.add_subplot(gs[0, 1])
    b = a.sort_values("win_pct")
    ax.barh([SHORT[i] for i in b.index], b.win_pct, color=[TEAL if i >= 9 else (RED if i < 2 else "#B8C4D6") for i in range(12)])
    ax.axvline(50, color=NAVY, lw=1, ls=":")
    ax.set(title="All-time win % (ties count as not won)", xlabel="Win %")
    ax.grid(axis="y", visible=False)
    ax = fig.add_subplot(gs[0, 2])
    c = corr.set_index("metric").r.sort_values()
    ax.barh(c.index, c.values, color=[TEAL if v > 0 else RED for v in c.values])
    ax.axvline(0, color=NAVY, lw=1)
    ax.set(title="What wins? Correlation with season win %", xlabel="Pearson r (team-seasons)")
    ax.grid(axis="y", visible=False)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(season.index, season.tie_pct, marker="o", color=SAFFRON, lw=2, label="Ties %")
    ax.plot(season.index, season.close_pct, marker="s", color=NAVY, lw=2, label="Margin of 3 or less %")
    ax.set(title="Close games and ties", xlabel="Season", ylabel="% of matches", xticks=range(1, 11))
    ax.legend(frameon=False, fontsize=9)
    ax = fig.add_subplot(gs[1, 1])
    t = pt.head(10).iloc[::-1]
    ax.barh(t["name"], t.points, color=NAVY)
    for y, (v, k) in enumerate(zip(t.points, t.super10)):
        ax.text(v + 8, y, f"{int(v):,}  ({k} Super-10s)", va="center", fontsize=8.5, color=NAVY)
    ax.set(title="Top scorers, all seasons (Super-10 matches)", xlabel="Points", xlim=(0, t.points.max() * 1.3))
    ax.grid(axis="y", visible=False)
    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    ax.set_title("Champions", loc="left")
    for i, (sn, tm) in enumerate(sorted(d["champs"].items())):
        ax.text(0.02, 0.92 - i * 0.092, f"S{sn}", fontweight="bold", color=SAFFRON, fontsize=11, transform=ax.transAxes)
        ax.text(0.16, 0.92 - i * 0.092, tm, color=NAVY, fontsize=11, transform=ax.transAxes)
    save(fig, "01_dashboard.png")


def fig_trends(d, season):
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    axs[0].plot(season.index, season.avg_total, marker="o", color=NAVY, lw=2)
    axs[0].set(title="Average points per match", xlabel="Season", xticks=range(1, 11))
    axs[1].plot(season.index, season.avg_margin, marker="o", color=TEAL, lw=2)
    axs[1].set(title="Average winning margin", xlabel="Season", xticks=range(1, 11))
    axs[2].bar(season.index - 0.2, season.tie_pct, 0.4, color=SAFFRON, label="Ties %")
    axs[2].bar(season.index + 0.2, season.close_pct, 0.4, color=NAVY, label="Margin of 3 or less %")
    axs[2].set(title="Ties and close games", xlabel="Season", xticks=range(1, 11))
    axs[2].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "02_season_trends.png")


def fig_teams(d, a):
    s, champs = d["s"], d["champs"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    b = a.sort_values("win_pct")
    axs[0].barh([SHORT[i] for i in b.index], b.win_pct, color=NAVY)
    axs[0].axvline(50, color=SAFFRON, ls=":")
    axs[0].set(title="All-time win %", xlabel="Win %")
    axs[0].grid(axis="y", visible=False)
    axs[1].scatter(a.win_pct, a.season_std, s=70, color=TEAL)
    for k, r in a.iterrows():
        axs[1].annotate(SHORT[k], (r.win_pct, r.season_std), xytext=(5, 4), textcoords="offset points", fontsize=8.5)
    axs[1].set(title="Consistency: win % vs season-to-season std", xlabel="All-time win %", ylabel="Std of season win % (pp)")
    x = s.assign(ppg=s.pf / s.played, apg=s.pa / s.played, champ=[champs.get(k) == tm for k, tm in zip(s.season, s.team)])
    axs[2].scatter(x.ppg[~x.champ], x.apg[~x.champ], s=22, color="#B8C4D6")
    axs[2].scatter(x.ppg[x.champ], x.apg[x.champ], s=60, color=SAFFRON, label="Champion")
    lim = [x[["ppg", "apg"]].min().min() - 1, x[["ppg", "apg"]].max().max() + 1]
    axs[2].plot(lim, lim, color=NAVY, lw=1, ls=":")
    axs[2].set(title="Points for vs against (per match, team-seasons)", xlabel="Scored", ylabel="Conceded")
    axs[2].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    save(fig, "03_team_performance.png")


def fig_heat(d, a):
    s = d["s"]
    pv = s.pivot(index="team", columns="season", values="win_pct").loc[a.index]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    im = ax.imshow(pv.values, cmap="RdYlGn", vmin=15, vmax=85, aspect="auto")
    ax.set_xticks(range(10), range(1, 11))
    ax.set_yticks(range(12), [SHORT[i] for i in pv.index])
    ax.grid(False)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            v = pv.values[i, j]
            if not np.isnan(v):
                champ = d["champs"].get(j + 1) == pv.index[i]
                ax.text(j, i, f"{v:.0f}" + ("*" if champ else ""), ha="center", va="center", fontsize=9,
                        fontweight="bold" if champ else None, color=NAVY)
    ax.set(title="Win % by team and season (* = champion; blank = franchise not yet in the league)", xlabel="Season")
    fig.colorbar(im, ax=ax, fraction=0.025, label="Win %")
    save(fig, "04_standings_heatmap.png")


def fig_players(d):
    pt, ss = d["pt"], d["ss"]
    r = claims.L.load_raiders()
    fig, axs = plt.subplots(2, 2, figsize=(14, 9))
    t = pt.head(12).iloc[::-1]
    axs[0, 0].barh(t["name"], t.points, color=NAVY)
    axs[0, 0].set(title="Top 12 scorers, all seasons", xlabel="Points")
    axs[0, 0].grid(axis="y", visible=False)
    t = pt.sort_values("super10", ascending=False).head(10).iloc[::-1]
    axs[0, 1].barh(t["name"], t.super10, color=SAFFRON)
    axs[0, 1].set(title="Super-10 leaders (matches with 10+ points)", xlabel="Matches")
    axs[0, 1].grid(axis="y", visible=False)
    q = r[r["Total Raids"] >= 100]
    axs[1, 0].scatter(q["Total Raids"], q.success_pct, s=22, color=TEAL, alpha=0.7)
    for _, x in q.sort_values("Total Raids", ascending=False).head(5).iterrows():
        axs[1, 0].annotate(f"{x['Raider Name']} (S{x.season})", (x["Total Raids"], x.success_pct), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axs[1, 0].set(title="Raid success % vs volume (100+ raids, seasons 5-9)", xlabel="Total raids", ylabel="Success %")
    axs[1, 1].hist(100 * ss.share_of_player_pts, bins=30, color=NAVY)
    axs[1, 1].axvline(100 * ss.share_of_player_pts.mean(), color=SAFFRON, lw=2)
    axs[1, 1].set(title="Star dependence: top-2 scorers' share of team player points", xlabel="% of a team's player points in one match", ylabel="Team-matches")
    fig.tight_layout()
    save(fig, "05_players.png")


def fig_whatwins(d):
    _, x = claims.L.corr_table(d["s"], d["agg"])
    cols = {"win_pct": "Win %", "team-tackle-points_per-match": "Tackle pts", "team-successful-tackle-percent_value": "Tackle succ %",
            "team-raid-points_per-match": "Raid pts", "team-successful-raid-percent_value": "Raid succ %",
            "team-total-points-conceded_per-match": "Conceded", "team-total-points_per-match": "Scored",
            "team-all-outs-inflicted_per-match": "All-outs for", "team-all-outs-conceded_per-match": "All-outs against"}
    cm = x[list(cols)].rename(columns=cols).corr()
    fig, axs = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    axs[0].imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
    axs[0].set_xticks(range(len(cm)), cm.columns, rotation=45, ha="right", fontsize=8.5)
    axs[0].set_yticks(range(len(cm)), cm.columns, fontsize=8.5)
    axs[0].grid(False)
    for i in range(len(cm)):
        for j in range(len(cm)):
            axs[0].text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=7.5)
    axs[0].set_title("Correlation heat map (team-seasons)")
    for ax, c, lab, col in ((axs[1], "team-successful-tackle-percent_value", "Tackle success %", TEAL), (axs[2], "team-successful-raid-percent_value", "Raid success %", SAFFRON)):
        z = x[["win_pct", c]].dropna()
        ax.scatter(z[c], z.win_pct, s=28, color=col, alpha=0.85)
        k, b = np.polyfit(z[c], z.win_pct, 1)
        xs = np.linspace(z[c].min(), z[c].max(), 20)
        ax.plot(xs, k * xs + b, color=NAVY, lw=1.5)
        ax.set(title=f"Win % vs {lab} (r = {z.win_pct.corr(z[c]):.2f})", xlabel=lab, ylabel="Season win %")
    fig.tight_layout()
    save(fig, "06_what_wins.png")


def fig_home(d):
    m, h = d["m"], d["h"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.4))
    axs[0].bar(["Home", "Away"], [100 * h["rate"], 100 - 100 * h["rate"]], color=[SAFFRON, NAVY])
    axs[0].axhline(50, color=GREY, ls="--")
    axs[0].set(title=f"Decisive games with a home side (n = {h['n']}, p = {h['p']:.2f})", ylabel="Win %", ylim=(0, 70))
    for i, v in enumerate([100 * h["rate"], 100 - 100 * h["rate"]]):
        axs[0].text(i, v + 1, f"{v:.1f}%", ha="center", color=NAVY, fontweight="bold")
    c = m[m.city != "Unknown"].city.value_counts().head(12).iloc[::-1]
    axs[1].barh(c.index, c.values, color=TEAL)
    axs[1].set(title="Matches by host city (all seasons)", xlabel="Matches")
    axs[1].grid(axis="y", visible=False)
    (osm, osr), (slope, icpt, _) = stats.probplot(m.total, dist="norm")
    axs[2].scatter(osm, osr, s=8, color=NAVY)
    axs[2].plot(osm, slope * osm + icpt, color=SAFFRON, lw=1.5)
    axs[2].set(title=f"Q-Q plot of match totals (skew {d['nrm']['skew']:.2f})", xlabel="Theoretical quantiles", ylabel="Match total")
    fig.tight_layout()
    save(fig, "07_home_venues_normality.png")


def main():
    df, d = claims.run()
    season, a = tables(d)
    for f in (lambda: fig_dashboard(d, season, a), lambda: fig_trends(d, season), lambda: fig_teams(d, a),
              lambda: fig_heat(d, a), lambda: fig_players(d), lambda: fig_whatwins(d), lambda: fig_home(d)):
        f()
    m, pt, w, h = d["m"], d["pt"], d["w"], d["h"]
    res = dict(matches=len(m), player_rows=len(d["p"]), ties=int(m.is_tie.sum()), close_pct=100 * float((m.margin <= 3).mean()),
               welch=w, home=h, normality=d["nrm"], tie_chi2=d["tie"], champions={int(k): v for k, v in d["champs"].items()},
               corr=d["corr"].set_index("metric").r.round(4).to_dict(), top_players=pt.head(5)[["name", "points", "super10"]].to_dict("records"),
               top2_share=100 * float(d["ss"].share_of_player_pts.mean()),
               checks=df.status.value_counts().to_dict(), win_pct=a.win_pct.round(1).to_dict(), season_std=a.season_std.round(1).to_dict(),
               season_avg_total=season.avg_total.round(1).to_dict())
    (OUT / "results.json").write_text(json.dumps(res, indent=2, default=float))
    print("charts and tables written;", res["checks"])


if __name__ == "__main__":
    main()
