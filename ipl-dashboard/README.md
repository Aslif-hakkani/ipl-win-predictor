# IPL Cricket Analytics Dashboard

Streamlit + Plotly IPL analytics dashboard built from the project's raw IPL
match and ball-by-ball data (2008–2024). All calculations live in
`src/data_prep.py` and `src/metrics.py`.

## Run

From the project root (`ipl-win-predictor/`):

```powershell
.\.venv\Scripts\python.exe -m streamlit run ipl-dashboard\app.py
```

Then open the local URL Streamlit prints (default `http://localhost:8501`).
Use the browser in a 1920×1080 window for the intended layout; the pages
are also verified at 1366×768 and 1900×915.

## Tests

```powershell
cd ipl-dashboard
..\.venv\Scripts\python.exe -m pytest -q
```

## Structure

```text
ipl-dashboard/
├── app.py                  # Streamlit entry, custom sidebar and routing
├── views/
│   ├── overview.py         # Overview page
│   ├── team.py             # Team Analysis page
│   ├── players.py          # Player Analysis page
│   ├── venues.py           # Venue Insights & Records page
│   └── win_predictor.py    # Win Predictor page (live chase model only)
├── src/
│   ├── data_prep.py        # Cleaning, venue/team/season mapping, cached loaders
│   ├── metrics.py          # Overview, team, player and venue calculations
│   ├── win_models.py       # Leak-free pre-match and live-chase model pipeline
│   ├── win_predictor.py    # Chase input validation, derived stats, finished states
│   ├── charts.py           # Plotly figures (season, phase, player trend, donut)
│   ├── assets.py           # Logo/player-card lookup with initials-badge fallbacks
│   ├── icons.py            # Inline SVG icons
│   └── style.css           # Layout and visual styling
├── assets/
│   ├── teams/              # 10 current-team logos (copied from "IPL image")
│   └── players/            # 322 player cards by team folder (copied from "IPL image")
├── data/processed/         # Generated cleaned CSV tables
├── models/                 # Trained leak-free pre-match and live-chase joblib models
├── reports/                # Model metrics JSON and 2024 calibration chart
├── tools/
│   ├── build_portraits.py  # One-off player-card crop helper
│   └── train_win_models.py # Reproducible model training and evaluation CLI
├── tests/                  # Metrics, chart and win-model leakage tests
├── requirements.txt
└── .streamlit/config.toml
```

## Win-probability models (training only)

The leak-free rebuild lives entirely inside `ipl-dashboard/`; the original
`app/`, `notebooks/` and `models/` are untouched. No-result matches are dropped
and the time split is train 2008–2022, validation 2023, test 2024 (2024 is
scored once in the final run). The pre-match model uses only strictly earlier
dates for rolling win rate, recent form, head-to-head, venue record and toss
state, with swap-augmented training and a complementary-probability prediction
wrapper. The live-chase model uses only the pre-delivery second-innings state,
excludes DLS and super-over matches, and keeps all balls of a match in one
season split.

```powershell
cd ipl-dashboard
..\.venv\Scripts\python.exe tools\train_win_models.py
```

`--validation-only` runs model selection on 2023 without touching 2024. Final
models are written to `models/`, and metrics plus the calibration chart to
`reports/`.

## Pages

- **Overview** — headline KPIs, season trend, leaders, venue and match summary.
- **Team Analysis** — team hero, filters, KPIs, batting/bowling sheets, season
  and phase charts, opponent/venue splits, compare two teams.
- **Player Analysis** — searchable player selector with season and opponent
  filters; player hero with portrait or initials fallback; KPI row (matches,
  runs, strike rate, batting average, wickets, economy, catches, POTM awards);
  batting and bowling stat sheets; season trend (runs bars + wickets line);
  by-opponent and by-venue splits; phase performance (powerplay overs 1–6,
  middle 7–15, death 16–20); dismissal types; batter vs bowler matchups;
  fielding/awards (catches = caught as fielder plus caught-and-bowled credited
  to the bowler) with recent Player of the Match list; compare two players.
  Empty states are shown for no-data combinations. Every card is scoped by the
  active season and opponent filters, and super overs are excluded. Metric
  definitions are listed in the page footnote.
- **Venue Insights & Records** — venue selector (most-used first, full names)
  and season filter; venue hero (city, season span, match count) that wraps
  long names instead of truncating; KPI row (matches, average 1st/2nd innings,
  chasing win %, highest and lowest totals); toss impact, team win/loss records,
  top batters and bowlers, highest and lowest totals at the venue/season; and
  an all-time Records section (highest individual scores, best
  bowling, biggest wins by runs and by wickets, Orange & Purple Cap by season,
  newest first) that ignores the venue/season filters. Empty states are shown
  for venue–season gaps (e.g. Wankhede 2009/2010/2020), with super overs
  excluded and metric definitions in the page footnote.
- **Win Predictor** — live second-innings chase predictor. Inputs: chasing and
  defending team, venue, target, current score, `overs.balls` and wickets lost.
  Shows both teams' win probability, runs needed, balls left and required run
  rate; impossible inputs (same team twice, `.6`+ balls, beyond 20 overs, etc.)
  are rejected, and finished states (target reached, all out, no balls left)
  resolve without calling the model. Displays the 2024 test accuracy (79.5%,
  averaged over all balls of the chase), accuracy by overs (1–6, 7–15, 16–20)
  and an About box noting the pre-match model (50.7%, no better than a coin
  flip) is not used.

## Processing rules applied

- Team renames: Delhi Daredevils → Delhi Capitals, Kings XI Punjab → Punjab
  Kings, Rising Pune Supergiants → Rising Pune Supergiant, Royal Challengers
  Bangalore → Royal Challengers Bengaluru. Deccan Chargers stays separate
  from Sunrisers Hyderabad.
- Seasons: 2007/08 → 2008, 2009/10 → 2010, 2020/21 → 2020.
- All 15 venue groups are merged, including the five historical ground names.
- Total runs include extras; super overs (`inning > 2`, 161 balls / 286 runs)
  are excluded from every batting/bowling total.
- Fours and sixes count batter runs only; `"non boundary"` extras are ignored
  if present.
- Total wickets exclude retired hurt / retired not out. Bowler wickets also
  exclude run out, retired out and obstructing the field.
- Matches won include super-over winners. Chasing vs batting-first win % and
  the donut exclude the 5 no-result matches and the 14 tied super-over matches.
- Team filter: runs/fours/sixes and top run scorers use only that team's
  batting; wickets and top wicket takers use only that team's bowling; match
  counts, season chart, venue card and donut use matches involving the team.
- Champions table applies only Season and Team filters, never Venue.
- Missing logos/photos render as coloured initials badges (no external images).
