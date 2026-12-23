"""Independent re-computation with the standard library only (csv, math, statistics).

It does not import pandas, numpy or scipy, and it recomputes the headline numbers from the raw CSV files,
including the p-values (incomplete beta and gamma functions, exact binomial). The results are compared with
outputs/guide_checks.csv, which the pandas pipeline wrote.
"""
import csv
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data"
CANON = {"dabangdelhi": "Dabang Delhi K.C.", "dabangdelhikc": "Dabang Delhi K.C.",
         "upyoddha": "U.P. Yoddha", "upyoddhas": "U.P. Yoddha"}
CITY = [("shaheed vijay", "Greater Noida"), ("noida", "Noida"), ("dome", "Mumbai"), ("nsci", "Mumbai"),
        ("kanteerava", "Bengaluru"), ("sheraton", "Bengaluru"), ("netaji", "Kolkata"), ("patliputra", "Patna"),
        ("sawai man", "Jaipur"), ("sms indoor", "Jaipur"), ("thyagaraj", "Delhi"), ("chhatrapati", "Pune"),
        ("shivchhatrapati", "Pune"), ("balewadi", "Pune"), ("gachibowli", "Hyderabad"), ("balayogi", "Hyderabad"),
        ("jawaharlal", "Chennai"), ("sdat", "Chennai"), ("motilal", "Sonepat"), ("babu banarasi", "Lucknow"),
        ("mankapur", "Gonda"), ("transstadia", "Ahmedabad"), ("tau devilal", "Panchkula")]
HOME = {"U Mumba": {"Mumbai"}, "Jaipur Pink Panthers": {"Jaipur"}, "Dabang Delhi K.C.": {"Delhi"},
        "Bengaluru Bulls": {"Bengaluru"}, "Bengal Warriors": {"Kolkata"}, "Patna Pirates": {"Patna"},
        "Puneri Paltan": {"Pune"}, "Telugu Titans": {"Hyderabad"}, "Tamil Thalaivas": {"Chennai"},
        "Gujarat Giants": {"Ahmedabad"}, "Haryana Steelers": {"Sonepat", "Panchkula"},
        "U.P. Yoddha": {"Lucknow", "Gonda", "Greater Noida", "Noida"}}


def rows(name):
    with open(D / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def canon(n):
    return CANON.get("".join(c for c in n.lower() if c.isalpha()), n.strip())


def city(v):
    if not v:
        return "Unknown"
    try:
        v = v.encode("cp1252").decode("utf8")
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    low = v.lower()
    for k, c in CITY:
        if k in low:
            return c
    if "rajiv gandhi" in low:
        return "Kochi" if "kochi" in low else "Hyderabad"
    return low.split(",")[-1].strip().title()


# ---------- special functions (Numerical-Recipes style) ----------
def betacf(a, b, x):
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / d if abs(d) > 1e-300 else 1e300
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / d if abs(d) > 1e-300 else 1e300
            c = 1 + aa / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
        if abs(d * c - 1) < 1e-14:
            break
    return h


def betai(a, b, x):
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return bt * betacf(a, b, x) / a
    return 1 - bt * betacf(b, a, 1 - x) / b


def gammaq(a, x):
    if x < a + 1:
        ap, s, dl = a, 1 / a, 1 / a
        for _ in range(2000):
            ap += 1
            dl *= x / ap
            s += dl
            if abs(dl) < abs(s) * 1e-16:
                break
        return 1 - s * math.exp(-x + a * math.log(x) - math.lgamma(a))
    b = x + 1 - a
    c, d = 1e300, 1 / b
    h = d
    for i in range(1, 2000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / d if abs(d) > 1e-300 else 1e300
        c = b + an / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        if abs(d * c - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def binom_two_sided(k, n):
    pm = [math.comb(n, i) * 0.5 ** n for i in range(n + 1)]
    return sum(v for v in pm if v <= pm[k] * (1 + 1e-7))


def pearson(x, y):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


def compute():
    R = {}
    ms = rows("pkl_matches_s1_s10.csv")
    for r in ms:
        r["season"], r["s1"], r["s2"] = int(r["season"]), int(r["score_1"]), int(r["score_2"])
        r["t1"], r["t2"], r["win"] = canon(r["team_1"]), canon(r["team_2"]), canon(r["winner"])
        r["total"], r["margin"], r["tie"] = r["s1"] + r["s2"], abs(r["s1"] - r["s2"]), r["s1"] == r["s2"]
        r["city"] = city(r["venue"])
    n = len(ms)
    R["D3"] = sum(r["tie"] for r in ms)
    R["O2"] = 100 * sum(r["margin"] <= 3 for r in ms) / n
    a = [r["total"] for r in ms if r["season"] <= 4]
    b = [r["total"] for r in ms if r["season"] >= 5]
    R["B1a"], R["B1b"] = statistics.mean(a), statistics.mean(b)
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    t = (R["B1a"] - R["B1b"]) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    R["welch_p"] = betai(df / 2, 0.5, df / (df + t * t))
    tot = [r["total"] for r in ms]
    mu = sum(tot) / n
    R["B3b"] = (sum((x - mu) ** 3 for x in tot) / n) / (sum((x - mu) ** 2 for x in tot) / n) ** 1.5
    for sn in (1, 2, 3, 4, 9, 10):
        xs = [r["total"] for r in ms if r["season"] == sn]
        R[{1: "O1", 2: "O1s2", 3: "O1s3", 4: "O1s4", 9: "O1b", 10: "O1c"}[sn]] = sum(xs) / len(xs)
    tie_pct = [100 * sum(r["tie"] for r in ms if r["season"] == s) / sum(1 for r in ms if r["season"] == s) for s in range(1, 11)]
    R["O3a"], R["O3b"] = min(tie_pct), max(tie_pct)
    ct = [[sum(1 for r in ms if r["season"] == s and r["tie"] == f) for f in (False, True)] for s in range(1, 11)]
    rt, ctt = [sum(x) for x in ct], [sum(c[j] for c in ct) for j in (0, 1)]
    chi = sum((ct[i][j] - rt[i] * ctt[j] / n) ** 2 / (rt[i] * ctt[j] / n) for i in range(10) for j in range(2))
    R["B7"] = gammaq(9 / 2, chi / 2)
    # home advantage
    dec = n_home = 0
    for r in ms:
        if r["season"] == 8 or r["tie"]:
            continue
        h1, h2 = r["city"] in HOME.get(r["t1"], ()), r["city"] in HOME.get(r["t2"], ())
        if h1 != h2:
            dec += 1
            n_home += r["win"] == (r["t1"] if h1 else r["t2"])
    R["B2a"], R["B2b"], R["B2c"] = dec, 100 * n_home / dec, binom_two_sided(n_home, dec)
    # standings
    st = defaultdict(lambda: [0, 0])
    for r in ms:
        for tm, mine, other in ((r["t1"], r["s1"], r["s2"]), (r["t2"], r["s2"], r["s1"])):
            st[(r["season"], tm)][0] += 1
            st[(r["season"], tm)][1] += mine > other
    at, byteam = defaultdict(lambda: [0, 0]), defaultdict(list)
    for (s, tm), (pl, w) in st.items():
        at[tm][0] += pl
        at[tm][1] += w
        byteam[tm].append(100 * w / pl)
    for tm in ("U Mumba", "Patna Pirates", "Gujarat Giants", "Tamil Thalaivas", "Telugu Titans"):
        R["O4 " + tm] = 100 * at[tm][1] / at[tm][0]
    R["O5a"], R["O5b"] = statistics.stdev(byteam["Tamil Thalaivas"]), statistics.stdev(byteam["Puneri Paltan"])
    finals = {r["season"]: r["win"] for r in ms if r["stage"] == "Final"}
    champs = {1: "Jaipur Pink Panthers", 2: "U Mumba", 3: "Patna Pirates", 4: "Patna Pirates", 5: "Patna Pirates",
              6: "Bengaluru Bulls", 7: "Bengal Warriors", 8: "Dabang Delhi K.C.", 9: "Jaipur Pink Panthers", 10: "Puneri Paltan"}
    R["A2"] = sum(finals.get(s) == tm for s, tm in champs.items())
    R["A5"] = len({r["t1"] for r in ms} | {r["t2"] for r in ms})
    # players
    score = {}
    for r in ms:
        score[(r["game_id"], r["t1"])], score[(r["game_id"], r["t2"])] = r["s1"], r["s2"]
    pts, names, s10, per = defaultdict(int), defaultdict(Counter), defaultdict(int), defaultdict(list)
    for r in rows("pkl_player_match_points.csv"):
        v, pid, tm = int(r["points"]), r["player_id"], canon(r["team"])
        pts[pid] += v
        names[pid][r["player_name"]] += 1
        s10[pid] += v >= 10
        per[(r["game_id"], tm)].append(v)
    R["A4a"] = len(per)
    R["A4b"] = sum(sum(v) <= score[k] for k, v in per.items())
    ranked = sorted(pts, key=lambda k: -pts[k])
    R["O6a"], R["O6b"], R["O6c"], R["O6d"] = pts[ranked[0]], s10[ranked[0]], pts[ranked[1]], pts[ranked[2]]
    R["O6e"] = names[ranked[0]].most_common(1)[0][0]
    R["O7"] = 100 * statistics.mean(sum(sorted(v, reverse=True)[:2]) / sum(v) for v in per.values() if sum(v))
    # correlations with the team aggregate file
    cols = {"B4a": "team-tackle-points_per-match", "B4b": "team-successful-tackle-percent_value",
            "B5a": "team-raid-points_per-match", "B5b": "team-successful-raid-percent_value",
            "B6": "team-total-points-conceded_per-match", "B6b": "team-total-points_per-match"}
    ag = [r for r in rows("PKL_AggregatedTeamStats.csv") if r["season"] != "all"]
    for k, c in cols.items():
        xs, ys = [], []
        for r in ag:
            key = (int(r["season"]), canon(r["team_name"]))
            if r[c] != "" and key in st:
                xs.append(float(r[c]))
                ys.append(100 * st[key][1] / st[key][0])
        R[k] = pearson(xs, ys)
    return R


def main():
    R = compute()
    with open(ROOT / "outputs" / "guide_checks.csv", newline="", encoding="utf-8") as f:
        ref = {r["id"]: r["computed"] for r in csv.DictReader(f)}
    out, ok = [], 0
    for k, v in sorted(R.items()):
        key = "B1c" if k == "welch_p" else k
        if k == "welch_p":
            v = math.log10(v)
            agree = abs(v - float(ref[key])) < 0.01
        elif isinstance(v, str):
            agree = v == ref[key]
        else:
            agree = math.isclose(v, float(ref[key]), rel_tol=2e-3 if k in ("B2c", "B7") else 2e-4, abs_tol=1e-6)
        ok += agree
        out.append((k, v if isinstance(v, str) else round(v, 6), ref[key], "agree" if agree else "DIFFER"))
    with open(ROOT / "outputs" / "independent_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "stdlib_value", "pandas_value", "result"])
        w.writerows(out)
    print(f"independent check (csv + math + statistics only): {ok} of {len(out)} agree")
    for row in out:
        if row[3] != "agree":
            print(row)
    return 0 if ok == len(out) else 1


if __name__ == "__main__":
    sys.exit(main())
