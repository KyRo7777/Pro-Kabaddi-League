<p align="center">
  <img src="images/01_dashboard.png" alt="Pro Kabaddi League dashboard: scoring, win %, what wins, close games, top scorers, champions" width="100%">
</p>

# Pro Kabaddi League: what wins matches?

Statistics and EDA in Python on **ten seasons of the Pro Kabaddi League (2014 - March 2024)**: 1,064 matches, 13,737 player-match rows and four team and player statistic tables. The question a franchise analyst would ask: has the game changed, who is consistently good, is there a home advantage, and is it **raiding or tackling** that wins?

> **Answer: tackling.** A team's season win % follows its tackle success rate (r = 0.66) and the points it concedes (r = -0.57) much more closely than its raid success rate (r = 0.29) or raid points (r = 0.20). Scoring went up from 61.9 to 68.4 points per match, 34% of matches are decided by 3 points or fewer, and home sides won only 46.8% of decisive games (p = 0.26).

| | |
|---|---|
| Matches / player-match rows | 1,064 / 13,737 |
| Franchises / champions | 12 / 7 different |
| Ties | 101 (6.7% - 11.7% per season) |
| Guide numbers recomputed | 53: **47 match, 5 close, 0 differ** (1 info) |
| Independent re-computation (no pandas) | **41 of 41** agree |
| Tests | **26 passed** |

## Gallery

| | |
|---|---|
| ![Season trends](images/02_season_trends.png) **Seasons.** Points per match fell after season 1, then rose every season to 72 in seasons 9 and 10. | ![Team performance](images/03_team_performance.png) **Teams.** U Mumba, Gujarat and Patna lead all-time; Puneri Paltan are the most volatile. |
| ![Standings heat map](images/04_standings_heatmap.png) **Standings.** Win % by team and season, champions marked. | ![Players](images/05_players.png) **Players.** Pardeep Narwal: 1,236 points and 65 Super-10s; two scorers take 68% of a team's player points. |
| ![What wins](images/06_what_wins.png) **What wins.** Tackle success beats raid success as a predictor of win %. | ![Home advantage, venues, normality](images/07_home_venues_normality.png) **Home, venues, normality.** No home edge; totals are mildly right-skewed. |

## Findings

1. **Scoring rose.** 61.9 points per match in seasons 1-4 against 68.4 in seasons 5-10 (Welch t-test, p = 2e-16). Seasons 9 and 10 average 72 points.
2. **Close games are the norm.** 34% of matches end within 3 points and ties are 6.7% - 11.7% of matches in every season; the tie rate does not change across seasons (chi-square p = 0.96).
3. **Defence wins.** Win % correlates 0.66 with tackle success % and 0.50 with tackle points per match, but only 0.29 with raid success % and 0.20 with raid points. Conceding fewer points (r = -0.57) matters slightly more than scoring more (0.48).
4. **Champions.** Jaipur (S1, S9), U Mumba (S2), Patna (S3-S5), Bengaluru (S6), Bengal (S7), Dabang Delhi (S8), Puneri Paltan (S10). Best all-time win %: U Mumba 53.8%, Patna 52.5%, Gujarat 52.5%. Weakest: Tamil Thalaivas 29.1%, Telugu Titans 29.2%.
5. **Consistency.** Tamil Thalaivas are steadily weak (season-to-season std 10.0 points); Puneri Paltan are the most volatile (21.5), going from the bottom of the table to champions.
6. **Stars matter.** The top two scorers make 68% of a team's player points in a match. Pardeep Narwal leads with 1,236 points and 65 Super-10s, then Maninder Singh (1,021) and Rahul Chaudhari (953).
7. **No home advantage.** Home sides won 46.8% of 344 decisive games with a home side, p = 0.26.

Recommendations (invest in defenders, reduce star dependence, train for close finishes, scout on consistency) are in the [two-page report](docs/What_wins_Kabaddi_matches.pdf).

## Deliverables

| Deliverable | What it is | Link |
|---|---|---|
| Notebook | cleaning log, EDA, tests table, "what wins", all guide claims | [pkl_eda.ipynb](pkl_eda.ipynb) |
| Report | two-page "What wins Kabaddi matches" | [docs/What_wins_Kabaddi_matches.pdf](docs/What_wins_Kabaddi_matches.pdf) |
| Dashboard picture | one-page summary of the findings | [images/01_dashboard.png](images/01_dashboard.png) |
| Guide checks | every number of the guide against this run | [outputs/guide_checks.csv](outputs/guide_checks.csv) |
| Independent check | standard-library re-computation and its result | [src/independent_check.py](src/independent_check.py), [outputs/independent_check.csv](outputs/independent_check.csv) |
| Result tables | seasons, teams, standings, players, correlations | [outputs/](outputs/) |
| Kaggle notebook | the same notebook with the data embedded, run on Kaggle | [kaggle/pkl_eda_kaggle.ipynb](kaggle/pkl_eda_kaggle.ipynb) |\n| Kaggle notebook | the same notebook with the data embedded, run on Kaggle | [kaggle/pkl_eda_kaggle.ipynb](kaggle/pkl_eda_kaggle.ipynb) |
| Code | cleaning and tests, claims, charts, notebook and report builders | [src/](src/) |
| Tests | 26 pytest tests | [tests/test_project.py](tests/test_project.py) |
| Data | the eight CSV files and their column profile | [data/](data/), [DATA_PROFILE.md](DATA_PROFILE.md) |
| Project guide | the brief this project follows | [PROJECT_GUIDE.md](PROJECT_GUIDE.md) |

## Run on Kaggle

The notebook also runs unchanged on Kaggle. [kaggle/pkl_eda_kaggle.ipynb](kaggle/pkl_eda_kaggle.ipynb) is `pkl_eda.ipynb` with one extra first cell that restores the eight data files from an archive of this repository's `data/` folder embedded in the notebook, so it needs no dataset and no internet. Import it with *File > Import Notebook* on kaggle.com and choose *Save & Run All*.

| Kaggle run (private notebook) | Result |
|---|---|
| Run | 29.6 seconds, successful, no errors |
| Guide checks | 53: 47 match, 5 close, 1 info (the same as the run here) |
| Notebook | `kyro77/notebookd6bbd82297`, version 1 (private) |

## Pipeline

```mermaid
flowchart LR
    A["kabaddiPy match JSON, seasons 1-10"] -->|scripts/build_matches.py| B["pkl_matches + pkl_player_match_points"]
    C["Six compiled statistics tables"] --> D
    B --> D["src/pkl_lib.py<br/>clean, join, test"]
    D --> E["src/claims.py<br/>53 guide checks"]
    D --> F["src/eda.py<br/>7 charts + tables"]
    D --> G["pkl_eda.ipynb"]
    E --> H["outputs/guide_checks.csv"]
    H --> I["src/independent_check.py<br/>csv + math only"]
    F --> J["docs/ two-page PDF"]
    E --> K["tests/ pytest"]
    I --> K
    G --> K
    J --> K
```

## Checks

**Every number of the guide was recomputed** ([outputs/guide_checks.csv](outputs/guide_checks.csv)): 53 checks, **47 match, 5 close, 0 differ**, 1 info. The five close ones:

| Check | Guide | This run | Why |
|---|---|---|---|
| Decisive home games | 335 | 344 | The guide does not define "home". Here: the team whose home city is the host city; the season 8 bubble is excluded |
| Home win rate | 46.3% | 46.8% | same definition |
| Binomial p | 0.19 | 0.26 | same definition; both leave 50% unrejected |
| Shapiro-Wilk p | 0.002 | 1e-7 | both reject normality; the skew (0.44) matches |
| Venue spellings in the source | 42 | 43 | `DATA_PROFILE.md` also lists 43 unique values |

Two guide figures need a note: the "68%" for the top two scorers is their share of the *summed player points* in a match (it is 44% of the team score), and the 410 player rows without a role in any file stay `Unknown`, as the guide's "else Unknown" says.

**Independent check.** [src/independent_check.py](src/independent_check.py) recomputes 41 headline values from the raw CSV files with the standard library only (no pandas, numpy or scipy), including the p-values (incomplete beta and gamma functions, exact binomial test). All 41 agree with the pandas results.

**Tests.** `26 passed`: the guide's five validation tests, the cleaning fixes, the statistical results, the independent check, the images, report page count, executed notebook, README links, and a scan that no file carries a tool name or a personal address.

## How to open it

```bash
git clone https://github.com/KyRo7777/Pro-Kabaddi-League.git
cd Pro-Kabaddi-League
pip install -r requirements.txt
bash run_all.sh          # about two minutes: checks, charts, notebook, report, tests
```

Or just read it: open [pkl_eda.ipynb](pkl_eda.ipynb) (all outputs are saved) and the [report](docs/What_wins_Kabaddi_matches.pdf) on GitHub.

## Data

| File | Rows | What it is |
|---|---|---|
| `pkl_matches_s1_s10.csv` | 1,064 | one row per match |
| `pkl_player_match_points.csv` | 13,737 | points per player per match |
| `all_seasons_player_stats_rounded.csv` | 1,636 | player x season totals and ranks |
| `AllSeasons_AllTeams_RaiderSuccessRate.csv` | 840 | raider x season raids (S5+) |
| `AllSeasons_AllTeams_DefenderSuccessRate.csv` | 988 | defender x season tackles (S5+) |
| `PKL_AggregatedTeamStats.csv` | 116 | team x season, about 50 statistics |
| `ALL_Raider_Skills_Merged.csv`, `ALL_Defensive_Skills_Merged.csv` | 98, 118 | skill counts per team |

Source: kabaddiPy, compiled official PKL statistics, seasons 1-10. The Kaggle "all seasons" match file suggested for this topic repeats season 10 in all ten seasons (1,233 of 1,370 rows are duplicates), so the match results come from `scripts/build_matches.py` run on kabaddiPy's match JSON. The files are used unchanged; all cleaning happens in code ([src/pkl_lib.py](src/pkl_lib.py)), so `data/` stays the raw input.

## Method notes and limits

- Win % counts ties as not won (U Mumba 53.8% is wins over all matches played).
- "Home" is inferred from the host city: the team whose home city equals the venue's city. Early seasons were played at shared venues, season 8 was one Bengaluru bubble (excluded) and season 9 was a four-city caravan, so the home flag is an approximation.
- The tackle and raid success-rate columns of the aggregate file exist for seasons 7-10 only, so those correlations rest on 48 team-seasons; the points-based ones use 104.
- Correlations across team-seasons show association, not cause.
- Venue names were mapped to cities by keyword; 16 matches (seasons 3 and 5) have no venue and stay `Unknown`.

## License

MIT, see [LICENSE](LICENSE).
