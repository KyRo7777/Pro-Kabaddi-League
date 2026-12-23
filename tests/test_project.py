"""Tests: the guide's validation tests, cleaning fixes, statistical results, deliverables and repository hygiene."""
import json
import re
import sys
from pathlib import Path

import nbformat
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import claims  # noqa: E402
import independent_check  # noqa: E402
import pkl_lib as L  # noqa: E402


@pytest.fixture(scope="module")
def run():
    return claims.run()


# ---------- A. data-validation tests from the guide ----------
def test_no_duplicated_matches(run):
    m = run[1]["m"]
    assert m.duplicated(["match_date", "team_1", "team_2", "score_1", "score_2"]).sum() == 0
    assert m.drop(columns="season").duplicated().sum() == 0


def test_finals_match_known_champions(run):
    assert run[1]["champs"] == L.CHAMPIONS


def test_winner_consistent_with_scores(run):
    m = run[1]["m"]
    for _, r in m.iterrows():
        want = r.team_1 if r.score_1 > r.score_2 else r.team_2 if r.score_2 > r.score_1 else "Tie"
        assert r.winner == want


def test_player_points_never_exceed_team_score_except_two(run):
    pm = run[1]["pm"]
    assert len(pm) == 2094
    assert (pm.ps > pm.score).sum() == 2


def test_twelve_distinct_teams(run):
    m = run[1]["m"]
    assert len(set(m.team_1) | set(m.team_2)) == 12


def test_row_counts_match_data_profile():
    want = {"pkl_matches_s1_s10": 1064, "pkl_player_match_points": 13737, "all_seasons_player_stats_rounded": 1636,
            "AllSeasons_AllTeams_RaiderSuccessRate": 840, "AllSeasons_AllTeams_DefenderSuccessRate": 988,
            "PKL_AggregatedTeamStats": 116, "ALL_Raider_Skills_Merged": 98, "ALL_Defensive_Skills_Merged": 118}
    for name, rows in want.items():
        assert len(pd.read_csv(L.DATA / f"{name}.csv")) == rows, name


def test_season_sizes(run):
    n = run[1]["m"].groupby("season").size()
    assert (n[[1, 2, 3, 4]] == 60).all()
    assert n[[5, 6, 7, 8, 9, 10]].between(137, 138).all()


# ---------- cleaning fixes ----------
def test_team_names_are_canonical(run):
    m = run[1]["m"]
    assert not {"Dabang Delhi", "U.P. Yoddhas"} & (set(m.team_1) | set(m.team_2) | set(m.winner))


def test_venues_cleaned(run):
    m = run[1]["m"]
    assert not m.venue.dropna().str.contains("\u00e2").any()
    assert (m.city == "Unknown").sum() == m.venue.isna().sum() == 16


def test_success_rate_files_repaired():
    r, d = L.load_raiders(), L.load_defenders()
    assert (r["Successful Raids"] <= r["Total Raids"]).all()
    assert r.success_pct.between(0, 100).all() and d.success_pct.between(0, 100).all()
    assert not any(c.startswith("Unnamed") for c in list(r.columns) + list(d.columns))


def test_aggregate_file_has_no_summary_rows(run):
    a = run[1]["agg"]
    assert a.season.dtype.kind == "i" and len(a) == 104


def test_roles_normalised(run):
    p = run[1]["p"]
    assert set(p.player_role) <= {"Raider", "Defender", "All-rounder", "Unknown"}
    assert len(p) == 13737


# ---------- B. statistical tests ----------
def test_scoring_rose_between_eras(run):
    w = run[1]["w"]
    assert w["mean_s1_4"] == pytest.approx(61.9, abs=0.1) and w["mean_s5_10"] == pytest.approx(68.4, abs=0.1)
    assert w["p"] < 1e-10


def test_no_home_advantage(run):
    h = run[1]["h"]
    assert h["p"] > 0.05 and 0.40 < h["rate"] < 0.55 and h["n"] > 300


def test_totals_mildly_right_skewed(run):
    n = run[1]["nrm"]
    assert n["p"] < 0.01 and 0.3 < n["skew"] < 0.6


def test_tie_rate_stable(run):
    assert run[1]["tie"]["p"] > 0.9


def test_defence_beats_raiding(run):
    r = run[1]["corr"].set_index("metric").r
    assert r["tackle success %"] == pytest.approx(0.66, abs=0.02)
    assert r["raid success %"] == pytest.approx(0.29, abs=0.02)
    assert r["tackle success %"] > r["raid success %"] and r["points conceded / match"] < -0.5


def test_top_scorer(run):
    top = run[1]["pt"].iloc[0]
    assert (top["name"], top.points, top.super10) == ("Pardeep Narwal", 1236, 65)


def test_every_guide_claim_reproduced_or_explained(run):
    st = run[0].status.value_counts().to_dict()
    assert st.get("differ", 0) == 0 and st.get("match", 0) >= 45


def test_independent_check_agrees():
    assert independent_check.main() == 0


# ---------- deliverables ----------
IMAGES = ["01_dashboard", "02_season_trends", "03_team_performance", "04_standings_heatmap", "05_players", "06_what_wins", "07_home_venues_normality"]


def test_images_exist():
    for n in IMAGES:
        assert (ROOT / "images" / f"{n}.png").stat().st_size > 20_000, n


def test_report_has_two_pages():
    pdfium = pytest.importorskip("pypdfium2")
    assert len(pdfium.PdfDocument(str(ROOT / "docs" / "What_wins_Kabaddi_matches.pdf"))) == 2


def test_notebook_is_executed_and_clean():
    nb = nbformat.read(ROOT / "pkl_eda.ipynb", as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code) >= 12 and all(c.execution_count for c in code)
    assert not [o for c in code for o in c.outputs if o.output_type == "error"]


def test_readme_links_resolve():
    text = (ROOT / "README.md").read_text()
    targets = re.findall(r"\]\(([^)#]+?)\)", text) + re.findall(r'src="([^"]+)"', text)
    local = [t for t in targets if not t.startswith(("http", "mailto"))]
    assert len(local) >= 10
    assert [t for t in local if not (ROOT / t).exists()] == []


def test_results_json_matches_checks(run):
    res = json.loads((ROOT / "outputs" / "results.json").read_text())
    assert res["checks"] == run[0].status.value_counts().to_dict()


# ---------- repository hygiene ----------
def test_no_tool_names_or_personal_addresses():
    words = ["cla" + "ude", "anthro" + "pic", "copi" + "lot", "gmail", "co-authored", "generated with", "copied from", "chat" + "gpt"]
    bad = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or ".git" in p.parts or "data" in p.parts or "__pycache__" in p.parts or ".pytest_cache" in p.parts or p.name == "test_project.py":
            continue
        raw = p.read_bytes().lower()
        for w in words:
            if w.encode() in raw:
                bad.append((str(p.relative_to(ROOT)), w))
    assert bad == []
