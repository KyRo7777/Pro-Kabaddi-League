"""Builds the two-page report docs/What_wins_Kabaddi_matches.pdf from outputs/results.json and the charts."""
import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
R = json.loads((ROOT / "outputs" / "results.json").read_text())
corr = pd.read_csv(ROOT / "outputs" / "correlations.csv").set_index("metric")
chk = pd.read_csv(ROOT / "outputs" / "guide_checks.csv").status.value_counts().to_dict()
NAVY, SAFFRON, GREY, TEAL = "#1B2A49", "#F28C28", "#6B7690", "#1B998B"
W, H = 8.27, 11.69
r = R["corr"]
w, h = R["welch"], R["home"]


def text(fig, x, y, s, size=9.5, color=NAVY, weight="normal", width=92):
    gap = size * 1.65 / 72 / H
    lines = textwrap.wrap(s, width)
    for i, line in enumerate(lines):
        fig.text(x, y - i * gap, line, fontsize=size, color=color, fontweight=weight, va="top")
    return y - len(lines) * gap


def image(fig, name, x, y, wd):
    img = plt.imread(ROOT / "images" / name)
    ht = wd * img.shape[0] / img.shape[1] * W / H
    ax = fig.add_axes([x, y - ht, wd, ht])
    ax.imshow(img)
    ax.axis("off")
    return y - ht


def bullets(fig, x, y, items, size=9.3, width=88):
    for it in items:
        fig.text(x, y, "-", fontsize=size, color=SAFFRON, fontweight="bold", va="top")
        y = text(fig, x + 0.022, y, it, size=size, width=width) - 0.005
    return y


def heading(fig, x, y, s):
    fig.text(x, y, s, fontsize=12.5, fontweight="bold", color=NAVY, va="top")
    fig.add_artist(Line2D([x, 0.94], [y - 0.022, y - 0.022], color=SAFFRON, lw=1.4))
    return y - 0.04


def page1(pdf):
    fig = plt.figure(figsize=(W, H))
    fig.text(0.06, 0.955, "What wins Kabaddi matches", fontsize=24, fontweight="bold", color=NAVY, va="top")
    fig.text(0.06, 0.918, f"Pro Kabaddi League, seasons 1-10 (2014 - March 2024): {R['matches']:,} matches, {R['player_rows']:,} player-match rows", fontsize=10, color=GREY, va="top")
    y = text(fig, 0.06, 0.885, f"Tackling wins. Over the ten seasons a team's win % follows its tackle success rate (r = {r['tackle success %']:.2f}) and the points it concedes (r = {r['points conceded / match']:.2f}) far more closely than its raid success rate (r = {r['raid success %']:.2f}) or its raid points (r = {r['raid points / match']:.2f}). The game also got higher-scoring, close finishes are common, and playing at home gave no measurable edge.", size=11.2, weight="bold", width=78)
    y = image(fig, "01_dashboard.png", 0.04, y - 0.012, 0.92)
    y = heading(fig, 0.06, y - 0.012, "What the data shows")
    t1 = R["top_players"][0]
    bullets(fig, 0.06, y, [
        f"Scoring rose. Average match totals went from {w['mean_s1_4']:.1f} points (seasons 1-4) to {w['mean_s5_10']:.1f} (seasons 5-10), p = {w['p']:.0e}; seasons 9 and 10 average {R['season_avg_total']['9']:.0f} points.",
        f"Close games are the norm: {R['close_pct']:.0f}% of matches are decided by 3 points or fewer, and there were {R['ties']} ties. The tie rate is stable across seasons (chi-square p = {R['tie_chi2']['p']:.2f}).",
        f"Seven different champions in ten seasons: Patna won three in a row (seasons 3-5) and Jaipur won twice. Puneri Paltan are the most volatile side (win % std {R['season_std']['Puneri Paltan']:.1f} points), Tamil Thalaivas the most consistently weak ({R['win_pct']['Tamil Thalaivas']:.1f}% all-time).",
        f"Teams lean on stars: the top two scorers take {R['top2_share']:.0f}% of a team's player points in a match. {t1['name']} leads all seasons with {t1['points']:,} points and {t1['super10']} Super-10s.",
        f"No home advantage: home sides won {100 * h['rate']:.1f}% of {h['n']} decisive games with a home side (p = {h['p']:.2f}).",
    ])
    fig.text(0.5, 0.025, "Page 1 of 2", ha="center", fontsize=8, color=GREY)
    pdf.savefig(fig)
    plt.close(fig)


def page2(pdf):
    fig = plt.figure(figsize=(W, H))
    y = heading(fig, 0.06, 0.955, "The evidence: seven statistical tests")
    rows = [("1  Match totals, S1-4 vs S5-10 (Welch t)", f"{w['mean_s1_4']:.1f} vs {w['mean_s5_10']:.1f}, p = {w['p']:.0e}", "Scoring rose"),
            ("2  Home advantage (binomial, 50%)", f"{100 * h['rate']:.1f}% of {h['n']}, p = {h['p']:.2f}", "None found"),
            ("3  Normality of totals (Shapiro-Wilk)", f"p = {R['normality']['p']:.0e}, skew {R['normality']['skew']:.2f}", "Mildly skewed"),
            ("4  Win % vs tackle points (Pearson)", f"r = {r['tackle points / match']:.2f} (success % {r['tackle success %']:.2f})", "Related"),
            ("5  Win % vs raid points (Pearson)", f"r = {r['raid points / match']:.2f} (success % {r['raid success %']:.2f})", "Weak"),
            ("6  Win % vs points conceded (Pearson)", f"r = {r['points conceded / match']:.2f}", "Strong, negative"),
            ("7  Tie rate across seasons (chi-square)", f"p = {R['tie_chi2']['p']:.2f}", "Stable")]
    fig.text(0.06, y, "Test", fontsize=8.5, color=GREY, fontweight="bold", va="top")
    fig.text(0.50, y, "Result", fontsize=8.5, color=GREY, fontweight="bold", va="top")
    fig.text(0.80, y, "Verdict", fontsize=8.5, color=GREY, fontweight="bold", va="top")
    y -= 0.022
    for a, b, c in rows:
        fig.text(0.06, y, a, fontsize=9, color=NAVY, va="top")
        fig.text(0.50, y, b, fontsize=9, color=NAVY, va="top")
        fig.text(0.80, y, c, fontsize=9, color=TEAL, fontweight="bold", va="top")
        fig.add_artist(Line2D([0.06, 0.94], [y - 0.0135, y - 0.0135], color="#E6E9EF", lw=0.8))
        y -= 0.026
    y = image(fig, "06_what_wins.png", 0.04, y - 0.01, 0.92)
    y = heading(fig, 0.06, y - 0.012, "Recommendations")
    y = bullets(fig, 0.06, y, [
        "Invest in defenders. Tackle success is the strongest predictor of winning, yet raiders take the headline auction money, so defenders may be under-valued.",
        f"Reduce star dependence. With {R['top2_share']:.0f}% of player points coming from two players, one injury is costly. Develop a third scoring option and squad depth.",
        "Train for close finishes. A third of games are decided by 3 points or fewer: practise do-or-die raids and super tackles.",
        "Do not plan around home games. There is no measurable home edge; prepare every match the same way.",
        "Scout on consistency as well as totals: low season-to-season variation together with a good win % marks reliable players and teams. Patna's seasons 3-5 are the model of roster continuity.",
        "For broadcasters: rising scoring and frequent close games are a strong story to promote.",
    ])
    y = heading(fig, 0.06, y - 0.01, "Data notes")
    text(fig, 0.06, y, f"Data: kabaddiPy, compiled official PKL statistics, seasons 1-10. The suggested Kaggle all-seasons file repeats season 10 ten times, so the match results were rebuilt from the source JSON. All numbers in the project guide were recomputed: {chk.get('match', 0)} match, {chk.get('close', 0)} are close and {chk.get('differ', 0)} differ. Correlations use team-seasons and show association, not cause; the tackle and raid success-rate columns exist for the later seasons only. Home matches are approximated by the host city, and season 8 (one Bengaluru bubble) is excluded.", size=8.4, color=GREY, width=118)
    fig.text(0.5, 0.025, "Page 2 of 2", ha="center", fontsize=8, color=GREY)
    pdf.savefig(fig)
    plt.close(fig)


if __name__ == "__main__":
    out = ROOT / "docs" / "What_wins_Kabaddi_matches.pdf"
    out.parent.mkdir(exist_ok=True)
    meta = {"Title": "What wins Kabaddi matches", "Author": "KyRo7777", "Subject": "Pro Kabaddi League seasons 1-10",
            "Creator": "KyRo7777", "Producer": "KyRo7777"}
    with PdfPages(out, metadata=meta) as pdf:
        page1(pdf)
        page2(pdf)
    print("wrote", out)
