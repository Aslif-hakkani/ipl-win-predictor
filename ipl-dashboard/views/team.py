"""Team Analysis page for the IPL Cricket Analytics dashboard."""

from __future__ import annotations

import html
import math
import re
from typing import Any

import pandas as pd
import streamlit as st

from src import charts, metrics
from src.assets import (
    display_player_name,
    team_badge_html,
    team_banner_data_uri,
    team_short_name,
)
from src.data_prep import load_dashboard_data
from src.icons import svg_icon
from views.overview import (
    DISPLAY_TEAM_ORDER,
    _card_head,
    _empty_html,
    _esc,
    _kpi_card,
    _player_leaderboard_html,
)

DEFAULT_TEAM = "Mumbai Indians"

# Anchor of the removed printed stats line in each team banner, as percentages
# of the banner width/height (left edge, vertical centre of the old line).
TEAM_BANNER_STATS_ANCHORS: dict[str, tuple[float, float]] = {
    "Chennai Super Kings": (15.06, 53.11),
    "Delhi Capitals": (14.87, 53.11),
    "Gujarat Titans": (14.96, 53.31),
    "Kolkata Knight Riders": (14.92, 52.49),
    "Lucknow Super Giants": (14.92, 52.97),
    "Mumbai Indians": (15.06, 53.31),
    "Punjab Kings": (14.92, 52.76),
    "Rajasthan Royals": (14.73, 52.76),
    "Royal Challengers Bengaluru": (14.88, 52.21),
    "Sunrisers Hyderabad": (14.96, 52.28),
}


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------
def _fmt_pct(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.1f}%"


def _fmt_int(value: int | float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{int(value):,}"


def _fmt_avg(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.2f}"


def _fmt_date(value: Any) -> str:
    stamp = pd.Timestamp(value)
    return f"{stamp.day} {stamp.strftime('%b %Y')}"


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _qual(season: int | None) -> str | None:
    return str(season) if season is not None else None


def _season_span_label(seasons: list[int]) -> str:
    if not seasons:
        return "No seasons"
    return f"{seasons[0]} – {seasons[-1]}"


def _singular_phrase(prefix: str, amount: int, unit: str) -> str:
    suffix = unit if amount == 1 else f"{unit}s"
    return f"{prefix} by {amount} {suffix}"


def _pct_width(value: float | None) -> float:
    if value is None or pd.isna(value):
        return 0.0
    return max(0.0, min(100.0, float(value)))


def _pct_attr(value: float | None) -> str:
    return f"{_pct_width(value):.1f}"


# ---------------------------------------------------------------------------
# Team hero
# ---------------------------------------------------------------------------
def _team_hero_html(
    team: str,
    season: int | None,
    overview: dict[str, Any],
    season_span: str,
) -> str:
    logo = team_badge_html(team, "lg")
    short = team_short_name(team)
    if season is None:
        season_text = f"All Seasons · {season_span}"
    else:
        season_text = f"Season {season}"

    matches = int(overview["matches"])
    wins = int(overview["wins"])
    win_pct = overview["win_pct"]
    if matches:
        stats_text = f"{matches:,} matches · {wins:,} wins · {_fmt_pct(win_pct)} win rate"
    else:
        stats_text = "No matches under these filters"

    banner_uri = team_banner_data_uri(team)
    if banner_uri:
        stats_x, stats_y = TEAM_BANNER_STATS_ANCHORS.get(team, (15.0, 53.0))
        return (
            '<div class="team-hero team-hero-banner" data-testid="team-hero" '
            f'data-team="{_esc(team)}" data-banner="true" '
            f'style="--stats-x: {stats_x:.2f}%; --stats-y: {stats_y:.2f}%;">'
            f'<img class="team-hero-banner-img" src="{banner_uri}" '
            f'alt="{_esc(team)} banner">'
            '<p class="team-hero-banner-stats">'
            f'<strong>{_esc(season_text)}</strong>'
            f'<span class="th-dot">·</span><span>{_esc(stats_text)}</span></p>'
            "</div>"
        )

    return (
        '<div class="team-hero" data-testid="team-hero" '
        f'data-team="{_esc(team)}">'
        '<div class="team-hero-glow" aria-hidden="true"></div>'
        f'<div class="team-hero-badge">{logo}</div>'
        '<div class="team-hero-copy">'
        '<span class="team-hero-eyebrow">Team Analysis</span>'
        f"<h1>{_esc(team)}</h1>"
        f'<p><strong>{_esc(season_text)}</strong>'
        f'<span class="th-dot">·</span><span>{_esc(stats_text)}</span></p>'
        "</div>"
        f'<div class="team-hero-mark" aria-hidden="true">{_esc(short)}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
def _team_kpis_html(overview: dict[str, Any]) -> str:
    cards = [
        _kpi_card(
            "team_matches",
            "Matches",
            _fmt_int(overview["matches"]),
            svg_icon("calendar"),
        ),
        _kpi_card(
            "team_wins",
            "Wins",
            _fmt_int(overview["wins"]),
            svg_icon("trophy"),
        ),
        _kpi_card(
            "team_losses",
            "Losses",
            _fmt_int(overview["losses"]),
            svg_icon("ball"),
        ),
        _kpi_card(
            "team_win_pct",
            "Win %",
            _fmt_pct(overview["win_pct"]),
            svg_icon("arrow_right"),
        ),
        _kpi_card(
            "team_titles",
            "Titles",
            _fmt_int(overview["titles"]),
            svg_icon("trophy"),
            icon_class="kpi-icon-gold",
        ),
        _kpi_card(
            "team_finals",
            "Finals",
            _fmt_int(overview["finals"]),
            svg_icon("team"),
        ),
        _kpi_card(
            "team_highest",
            "Highest Total",
            _fmt_int(overview["highest_total"]),
            svg_icon("bat"),
        ),
        _kpi_card(
            "team_lowest",
            "Lowest Total",
            _fmt_int(overview["lowest_total"]),
            svg_icon("stumps"),
        ),
    ]
    return (
        '<div class="team-kpis" data-testid="team-kpis">'
        f'{"".join(cards)}</div>'
    )


# ---------------------------------------------------------------------------
# Team Snapshot (shown under the filters beside the banner)
# ---------------------------------------------------------------------------
def _team_snapshot_html(
    team: str,
    season: int | None,
    snapshot: dict[str, Any],
) -> str:
    qualifier = "All Seasons" if season is None else str(season)

    recent = snapshot["recent"]
    chips: list[str] = []
    if not recent.empty:
        for _, row in recent.iterrows():
            outcome = str(row["outcome"])
            css = {"W": "w", "L": "l", "NR": "nr"}.get(outcome, "nr")
            tip = (
                f"{outcome} vs {row['opponent']} · {row['summary']} · "
                f"{_fmt_date(row['date'])}"
            )
            chips.append(
                f'<span class="team-snap-result snap-{css}" '
                f'data-outcome="{_esc(outcome)}" title="{_esc(tip)}" '
                f'aria-label="{_esc(tip)}">{_esc(outcome)}</span>'
            )
    if chips:
        recent_html = (
            '<span class="team-snap-results" data-testid="snapshot-results">'
            f'{"".join(chips)}</span>'
        )
    else:
        recent_html = (
            '<span class="team-snap-results team-snap-empty" '
            'data-testid="snapshot-results">No matches</span>'
        )

    best = snapshot["best_season"]
    if best:
        best_text = f"{best['season']} · {best['win_pct']:.1f}%"
        best_title = (
            f"{best['wins']} wins in {best['played']} matches "
            f"({best['win_pct']:.1f}%)"
        )
    else:
        best_text = "—"
        best_title = "No completed season under these filters"

    titles = snapshot["titles"]
    titles_text = (
        ", ".join(str(year) for year in titles)
        if titles
        else "No titles yet"
    )

    scorer = snapshot["top_run_scorer"]
    if scorer:
        scorer_name = display_player_name(scorer["player"])
        scorer_text = f"{scorer_name} · {_fmt_int(scorer['runs'])}"
        scorer_title = f"{scorer_name} — {_fmt_int(scorer['runs'])} runs"
    else:
        scorer_text = "—"
        scorer_title = "No batting data under these filters"

    bowler = snapshot["top_wicket_taker"]
    if bowler:
        bowler_name = display_player_name(bowler["player"])
        bowler_text = f"{bowler_name} · {_fmt_int(bowler['wickets'])}"
        bowler_title = f"{bowler_name} — {_fmt_int(bowler['wickets'])} wickets"
    else:
        bowler_text = "—"
        bowler_title = "No bowling data under these filters"

    return (
        f'<div class="team-snapshot" data-testid="team-snapshot" '
        f'data-team="{_esc(team)}">'
        '<div class="team-snapshot-head">'
        '<span class="team-snapshot-title">Team Snapshot</span>'
        f'<span class="team-snapshot-qual" data-testid="snapshot-qual">'
        f"{_esc(qualifier)}</span></div>"
        '<div class="team-snapshot-body">'
        '<div class="team-snap-row" data-testid="snapshot-row-last5">'
        '<span class="team-snap-label">Last 5</span>'
        f'{recent_html}</div>'
        '<div class="team-snap-row snap-row-optional" '
        'data-testid="snapshot-row-best">'
        '<span class="team-snap-label">Best season</span>'
        f'<span class="team-snap-value" data-testid="snapshot-best-season" '
        f'title="{_esc(best_title)}">{_esc(best_text)}</span></div>'
        '<div class="team-snap-row snap-row-optional" '
        'data-testid="snapshot-row-titles">'
        '<span class="team-snap-label">Titles</span>'
        f'<span class="team-snap-value" data-testid="snapshot-titles" '
        f'title="{_esc(titles_text)}">{_esc(titles_text)}</span></div>'
        '<div class="team-snap-row" data-testid="snapshot-row-scorer">'
        '<span class="team-snap-label">Top run scorer</span>'
        f'<span class="team-snap-value" data-testid="snapshot-top-scorer" '
        f'title="{_esc(scorer_title)}">{_esc(scorer_text)}</span></div>'
        '<div class="team-snap-row" data-testid="snapshot-row-bowler">'
        '<span class="team-snap-label">Top wicket taker</span>'
        f'<span class="team-snap-value" data-testid="snapshot-top-bowler" '
        f'title="{_esc(bowler_title)}">{_esc(bowler_text)}</span></div>'
        "</div></div>"
    )


# ---------------------------------------------------------------------------
# Cards (HTML)
# ---------------------------------------------------------------------------
def _roles_html(record: dict[str, Any]) -> str:
    first = record["batting_first"]
    chasing = record["chasing"]
    if first["matches"] == 0 and chasing["matches"] == 0:
        return (
            '<div class="card-body">'
            + _empty_html(
                "team",
                "No decided matches",
                "No batting-first or chasing records match the selected filters.",
            )
            + "</div>"
        )

    def _box(key: str, label: str, data: dict[str, Any]) -> str:
        pct = data["win_pct"]
        return (
            f'<div class="role-box role-{key}" data-testid="role-{key}" '
            f'data-wins="{int(data["wins"])}" '
            f'data-matches="{int(data["matches"])}">'
            '<div class="role-top">'
            f'<span class="role-label">{_esc(label)}</span>'
            f'<span class="role-matches">{int(data["matches"])} decisive matches</span>'
            "</div>"
            '<div class="role-mid">'
            f'<span class="role-pct">{_fmt_pct(pct)}</span>'
            f'<span class="role-record"><b>{int(data["wins"])}</b> W'
            f' <i>·</i> <b>{int(data["losses"])}</b> L</span>'
            "</div>"
            f'<div class="role-bar"><span style="width:{_pct_width(pct):.1f}%">'
            "</span></div>"
            "</div>"
        )

    excluded = int(record["excluded"])
    if excluded:
        noun = "match" if excluded == 1 else "matches"
        note = (
            "Win % = wins / decisive matches · "
            f"{excluded} tied / no-result {noun} excluded"
        )
    else:
        note = "Win % = wins / decisive matches"
    return (
        '<div class="card-body">'
        '<div class="roles-wrap">'
        '<div class="role-grid">'
        f'{_box("batting-first", "Batting First", first)}'
        f'{_box("chasing", "Chasing", chasing)}'
        "</div>"
        f'<div class="card-note">{_esc(note)}</div>'
        "</div></div>"
    )


def _toss_html(toss: dict[str, Any]) -> str:
    if int(toss["decided_matches"]) == 0:
        return (
            '<div class="card-body">'
            + _empty_html(
                "ball",
                "No decided matches",
                "No completed matches are available for a toss breakdown.",
            )
            + "</div>"
        )

    decisions = {item["toss_decision"]: item for item in toss["team_decisions"]}
    bat = decisions.get("bat", {})
    field = decisions.get("field", {})
    won_toss_decided = int(toss["team_decided_won_toss"])
    lost_toss_decided = int(toss["team_decided_lost_toss"])
    conversion = toss["team_toss_conversion_pct"]
    after_loss = toss["team_win_pct_after_losing_toss"]

    return (
        '<div class="card-body">'
        '<div class="toss-wrap">'
        '<div class="toss-grid">'
        '<div class="toss-box" data-testid="toss-won" '
        f'data-pct="{_pct_attr(conversion)}">'
        '<span class="toss-label">Won toss → won match</span>'
        f'<span class="toss-pct">{_fmt_pct(conversion)}</span>'
        f'<span class="toss-bar"><span style="width:{_pct_width(conversion):.1f}%">'
        "</span></span>"
        f'<span class="toss-detail">{int(toss["team_won_toss_and_match"])} of '
        f"{won_toss_decided} decided</span>"
        "</div>"
        '<div class="toss-box" data-testid="toss-lost" '
        f'data-pct="{_pct_attr(after_loss)}">'
        '<span class="toss-label">Lost toss → won match</span>'
        f'<span class="toss-pct">{_fmt_pct(after_loss)}</span>'
        f'<span class="toss-bar"><span style="width:{_pct_width(after_loss):.1f}%">'
        "</span></span>"
        f'<span class="toss-detail">{int(toss["team_won_after_losing_toss"])} of '
        f"{lost_toss_decided} decided</span>"
        "</div>"
        "</div>"
        '<div class="toss-decide">'
        '<div class="toss-decide-title">After winning the toss, chose</div>'
        '<div class="toss-chips">'
        '<div class="toss-chip" data-testid="toss-bat">'
        f'<strong>Bat</strong><span>{int(bat.get("times", 0))}× · '
        f'{_fmt_pct(bat.get("win_pct"))}</span></div>'
        '<div class="toss-chip" data-testid="toss-field">'
        f'<strong>Field</strong><span>{int(field.get("times", 0))}× · '
        f'{_fmt_pct(field.get("win_pct"))}</span></div>'
        "</div>"
        "</div>"
        '<div class="card-note">'
        f'Toss winner won {_fmt_pct(toss["toss_winner_win_pct"])} of '
        f'{int(toss["decided_matches"]):,} decided matches'
        "</div>"
        "</div></div>"
    )


def _h2h_row_html(row: pd.Series) -> str:
    opponent = str(row["opponent"])
    played = int(row["played"])
    wins = int(row["wins"])
    losses = int(row["losses"])
    pct = row["win_pct"]
    title = (
        f"{opponent} · {played} played · {wins} W, {losses} L, "
        f"{int(row['no_result'])} NR · {_fmt_pct(pct)}"
    )
    return (
        '<div class="h2h-row" data-testid="h2h-row" '
        f'data-opponent="{_esc(opponent)}" data-played="{played}" '
        f'data-wins="{wins}" title="{_esc(title)}">'
        '<span class="h2h-team">'
        f'{team_badge_html(opponent, "xs")}'
        f'<span class="h2h-code">{_esc(team_short_name(opponent))}</span>'
        "</span>"
        f'<span class="h2h-num">{played}</span>'
        f'<span class="h2h-num">{wins}</span>'
        f'<span class="h2h-num">{losses}</span>'
        f'<span class="h2h-pct">{_fmt_pct(pct)}</span>'
        "</div>"
    )


def _h2h_col_html(subset: pd.DataFrame) -> str:
    head = (
        '<div class="h2h-row head">'
        '<span class="h2h-team">Team</span>'
        '<span class="h2h-num">P</span>'
        '<span class="h2h-num">W</span>'
        '<span class="h2h-num">L</span>'
        '<span class="h2h-pct">Win %</span>'
        "</div>"
    )
    body = "".join(_h2h_row_html(row) for _, row in subset.iterrows())
    return f'<div class="h2h-col">{head}{body}</div>'


def _h2h_html(table: pd.DataFrame) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "team",
                "No head-to-head data",
                "No opponents match the selected team and season.",
            )
            + "</div>"
        )
    mid = int(math.ceil(len(table) / 2))
    left = _h2h_col_html(table.iloc[:mid])
    right = _h2h_col_html(table.iloc[mid:]) if mid < len(table) else ""
    return (
        '<div class="card-body">'
        '<div class="h2h-wrap">'
        f'<div class="h2h-grid">{left}{right}</div>'
        '<div class="card-note">Win % = wins / meetings · hover a row for full record</div>'
        "</div></div>"
    )


def _compare_html(team: str, opponent: str, h2h: dict[str, Any]) -> str:
    total = int(h2h["total_matches"])
    a_wins = int(h2h["team_a_wins"])
    b_wins = int(h2h["team_b_wins"])
    no_result = int(h2h["no_result"])
    a_pct = h2h["team_a_win_pct"]
    b_pct = h2h["team_b_win_pct"]
    decided_wins = a_wins + b_wins
    if decided_wins:
        a_share = a_wins / decided_wins * 100.0
    else:
        a_share = 50.0
    b_share = 100.0 - a_share

    def side(name: str, wins: int, pct: float | None) -> str:
        return (
            '<div class="cmp-side">'
            f'<div class="cmp-logo">{team_badge_html(name, "md")}</div>'
            f'<div class="cmp-code">{_esc(team_short_name(name))}</div>'
            f'<div class="cmp-wins">{wins}<small>wins</small></div>'
            f'<div class="cmp-pct">{_fmt_pct(pct)} win %</div>'
            "</div>"
        )

    return (
        '<div class="cmp-wrap" data-testid="team-compare" '
        f'data-team-a="{_esc(team)}" data-team-b="{_esc(opponent)}" '
        f'data-a-wins="{a_wins}" data-b-wins="{b_wins}" data-total="{total}">'
        '<div class="cmp-score">'
        f'{side(team, a_wins, a_pct)}'
        '<div class="cmp-mid">'
        "<span>vs</span>"
        f"<small>{total} matches</small>"
        f"<small>{no_result} no result</small>"
        "</div>"
        f'{side(opponent, b_wins, b_pct)}'
        "</div>"
        '<div class="cmp-bar" aria-hidden="true">'
        f'<span style="width:{a_share:.1f}%"></span>'
        f'<span class="right" style="width:{b_share:.1f}%"></span>'
        "</div>"
        '<div class="cmp-note">'
        "Win % = wins / meetings · super-over wins counted"
        "</div>"
        "</div>"
    )


def _venue_html(table: pd.DataFrame, limit: int = 7) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "venue",
                "No venue data",
                "No venues match the selected team and season.",
            )
            + "</div>"
        )
    shown = table.head(limit)
    rows = [
        '<div class="mini-row head">'
        '<span class="mini-name">Venue</span>'
        '<span class="mini-num">M</span>'
        '<span class="mini-wide">W–L</span>'
        '<span class="mini-pct">Win %</span>'
        "</div>"
    ]
    for _, row in shown.iterrows():
        venue = str(row["venue"])
        played = int(row["played"])
        wins = int(row["wins"])
        losses = int(row["losses"])
        pct = row["win_pct"]
        title = (
            f"{venue} · {played} matches · {wins} W, {losses} L, "
            f"{int(row['no_result'])} NR · {_fmt_pct(pct)}"
        )
        rows.append(
            '<div class="mini-row" data-testid="venue-row" '
            f'data-venue="{_esc(venue)}" data-played="{played}" '
            f'data-wins="{wins}" title="{_esc(title)}">'
            f'<span class="mini-name">{_esc(venue)}</span>'
            f'<span class="mini-num">{played}</span>'
            f'<span class="mini-wide">{wins}–{losses}</span>'
            f'<span class="mini-pct">{_fmt_pct(pct)}</span>'
            "</div>"
        )
    note = (
        f"Top {len(shown)} of {len(table)} venues by matches · "
        "W–L excludes no results"
    )
    return (
        '<div class="card-body">'
        '<div class="venue-list-wrap">'
        f'<div class="mini-table">{"".join(rows)}</div>'
        f'<div class="card-note">{_esc(note)}</div>'
        "</div></div>"
    )


def _phase_table_html(phase: pd.DataFrame) -> str:
    rows = [
        '<div class="phase-row head groups">'
        '<span class="ph-name"></span>'
        '<span class="ph-span">Batting</span>'
        '<span class="ph-span">Bowling</span>'
        "</div>",
        '<div class="phase-row head cols">'
        '<span class="ph-name">Overs</span>'
        "<span>Runs</span><span>RR</span><span>Wkts</span>"
        "<span>Runs</span><span>Econ</span><span>Wkts</span>"
        "</div>",
    ]
    for _, row in phase.iterrows():
        key = str(row["phase_key"])
        rows.append(
            f'<div class="phase-row" data-testid="phase-row" data-phase="{key}" '
            f'data-runs-for="{int(row["runs_for"])}" '
            f'data-runs-against="{int(row["runs_against"])}">'
            f'<span class="ph-name"><strong>{_esc(row["phase"])}</strong>'
            f'<small>{_esc(row["overs_label"])}</small></span>'
            f'<span>{int(row["runs_for"]):,}</span>'
            f'<span>{_fmt_avg(row["run_rate"])}</span>'
            f'<span>{int(row["wickets_lost"])}</span>'
            f'<span>{int(row["runs_against"]):,}</span>'
            f'<span>{_fmt_avg(row["economy"])}</span>'
            f'<span>{int(row["wickets_taken"])}</span>'
            "</div>"
        )
    return (
        '<div class="phase-table" data-testid="phase-table">'
        f'{"".join(rows)}</div>'
    )


def _big_wins_html(
    table: pd.DataFrame,
    kind: str,
) -> str:
    """Card body for biggest wins by runs (``kind='runs'``) or wickets."""
    caption = (
        "Top 5 full-innings margins batting first"
        if kind == "runs"
        else "Top 5 chases by wickets in hand"
    )
    note = (
        "Rain-shortened chases and no-results excluded"
        if kind == "runs"
        else "Ranked by wickets in hand, then balls to spare"
    )
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "bat" if kind == "runs" else "ball",
                "No wins found",
                "No qualifying wins match the selected team and season.",
            )
            + "</div>"
        )

    rows: list[str] = []
    for position, (_, row) in enumerate(table.iterrows(), start=1):
        opponent = str(row["opponent"])
        amount = int(row["margin_runs"]) if kind == "runs" else int(row["wickets_left"])
        unit = "run" if kind == "runs" else "wicket"
        phrase = _singular_phrase("by", amount, unit)
        title = (
            f"{opponent} · {phrase} · {row['venue']} · {_fmt_date(row['date'])}"
        )
        rows.append(
            f'<div class="bw-row" data-testid="big-{kind}-row" '
            f'data-match-id="{int(row["match_id"])}" data-margin="{amount}" '
            f'data-opponent="{_esc(opponent)}" title="{_esc(title)}">'
            f'<span class="bw-rank">{position}</span>'
            f'<span class="bw-logo">{team_badge_html(opponent, "xs")}</span>'
            f'<span class="bw-code">{_esc(team_short_name(opponent))}</span>'
            f'<span class="bw-margin">{_esc(phrase)}</span>'
            f'<span class="bw-season">{int(row["season"])}</span>'
            "</div>"
        )
    return (
        '<div class="card-body">'
        '<div class="bw-wrap">'
        f'<div class="bw-caption">{_esc(caption)}</div>'
        f'{"".join(rows)}'
        f'<div class="card-note">{_esc(note)}</div>'
        "</div></div>"
    )


def _recent_html(recent: pd.DataFrame) -> str:
    if recent.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "calendar",
                "No recent results",
                "No matches match the selected team and season.",
            )
            + "</div>"
        )
    rows: list[str] = []
    for _, row in recent.iterrows():
        opponent = str(row["opponent"])
        outcome = str(row["outcome"])
        cls = {"W": "w", "L": "l", "NR": "nr"}.get(outcome, "nr")
        venue = str(row["venue"])
        title = (
            f"{_fmt_date(row['date'])} · vs {opponent} · {row['summary']} · {venue}"
        )
        rows.append(
            f'<div class="res-row" data-testid="recent-row" '
            f'data-outcome="{outcome}" data-opponent="{_esc(opponent)}" '
            f'data-match-id="{int(row["match_id"])}" title="{_esc(title)}">'
            f'<span class="res-date">{_esc(_fmt_date(row["date"]))}</span>'
            '<span class="res-opp">'
            f'{team_badge_html(opponent, "xs")}'
            f'<span>{_esc(team_short_name(opponent))}</span></span>'
            f'<span class="res-badge {cls}">{outcome}</span>'
            f'<span class="res-summary">{_esc(row["summary"])}</span>'
            f'<span class="res-venue">{_esc(venue)}</span>'
            "</div>"
        )
    return (
        '<div class="card-body">'
        f'<div class="res-list" data-testid="recent-list">{"".join(rows)}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Page entry point
# ---------------------------------------------------------------------------
def team_options(matches: pd.DataFrame) -> list[str]:
    """Current teams in display order, followed by any historical teams."""
    available = metrics.filter_options(matches)["teams"]
    ordered = [team for team in DISPLAY_TEAM_ORDER if team in available]
    ordered += [team for team in available if team not in ordered]
    return ordered


@st.cache_data(show_spinner=False)
def _team_bundle(team: str, season: int | None) -> dict[str, Any]:
    matches, deliveries = load_dashboard_data()
    season_fig, _season_data = charts.team_season_chart(
        matches, team, season=season, height=262
    )
    phase = metrics.team_phase_performance(
        deliveries, matches, team, season=season
    )
    return {
        "snapshot": metrics.team_snapshot(
            matches, deliveries, team, season=season
        ),
        "team_seasons": metrics.team_seasons(matches, team),
        "overview": metrics.team_overview(
            matches, deliveries, team, season=season
        ),
        "season_fig": season_fig,
        "roles": metrics.team_batting_order_record(
            matches, team, season=season
        ),
        "toss": metrics.team_toss_profile(
            matches, team, season=season
        ),
        "h2h_table": metrics.team_head_to_head(
            matches, team, season=season
        ),
        "venues": metrics.team_venue_record(
            matches, team, season=season
        ),
        "phase": phase,
        "phase_fig": charts.team_phase_chart(phase, height=146),
        "scorers": metrics.top_run_scorers(
            deliveries, matches, n=5, season=season, team=team
        ),
        "bowlers": metrics.top_wicket_takers(
            deliveries, matches, n=5, season=season, team=team
        ),
        "big_runs": metrics.team_biggest_run_wins(
            matches, deliveries, team, n=5, season=season
        ),
        "big_wkts": metrics.team_biggest_wicket_wins(
            matches, deliveries, team, n=5, season=season
        ),
        "recent": metrics.team_recent_results(
            matches, deliveries, team, n=10, season=season
        ),
    }


@st.cache_data(show_spinner=False)
def _team_comparison(
    team: str, season: int | None, opponent: str
) -> dict[str, Any]:
    matches, _deliveries = load_dashboard_data()
    return metrics.head_to_head(
        matches, team, opponent, season=season
    )


def render_team(matches: pd.DataFrame, deliveries: pd.DataFrame) -> None:
    del deliveries
    options = metrics.filter_options(matches)
    teams = team_options(matches)
    default_index = teams.index(DEFAULT_TEAM) if DEFAULT_TEAM in teams else 0
    season_options = ["All"] + [
        str(s) for s in sorted(options["seasons"], reverse=True)
    ]

    with st.container(key="team_root"):
        left_col, filter_col = st.columns([7.3, 1.0], gap="small")

        # Widgets are rendered first (in the right column) so the page body can
        # use their values; Streamlit keeps the columns visually side by side.
        with filter_col:
            with st.container(key="filter_panel"):
                team_choice = st.selectbox(
                    "Team",
                    teams,
                    index=default_index,
                    key="team_filter_team",
                )
                season_choice = st.selectbox(
                    "Season",
                    season_options,
                    key="team_filter_season",
                )
            team = str(team_choice)
            season = None if season_choice == "All" else int(season_choice)
            bundle = _team_bundle(team, season)
            with st.container(key="team_snapshot"):
                st.markdown(
                    _team_snapshot_html(team, season, bundle["snapshot"]),
                    unsafe_allow_html=True,
                )

        qualifier = _qual(season)
        team_seasons = bundle["team_seasons"]
        overview = bundle["overview"]

        with left_col:
            with st.container(key="team_hero"):
                st.markdown(
                    _team_hero_html(
                        team,
                        season,
                        overview,
                        _season_span_label(team_seasons),
                    ),
                    unsafe_allow_html=True,
                )

        st.markdown(_team_kpis_html(overview), unsafe_allow_html=True)

        # ------------------------------------------------------------- Row 2
        season_col, roles_col, toss_col = st.columns(
            [1.55, 1.0, 1.0], gap="small"
        )

        with season_col:
            with st.container(key="card_team_season"):
                fig = bundle["season_fig"]
                st.markdown(
                    _card_head("Season Performance", None, meta="Wins & Win %"),
                    unsafe_allow_html=True,
                )
                if fig is None:
                    st.markdown(
                        '<div class="card-body">'
                        + _empty_html(
                            "calendar",
                            "No season data",
                            "This team did not play in the selected season.",
                        )
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.plotly_chart(
                        fig,
                        width="stretch",
                        theme=None,
                        config=charts.PLOTLY_CONFIG,
                        key="team_season_chart",
                    )

        with roles_col:
            with st.container(key="card_team_roles"):
                roles = bundle["roles"]
                st.markdown(
                    _card_head("Batting First vs Chasing", qualifier)
                    + _roles_html(roles),
                    unsafe_allow_html=True,
                )

        with toss_col:
            with st.container(key="card_team_toss"):
                toss = bundle["toss"]
                st.markdown(
                    _card_head(
                        "Toss Impact", qualifier, meta="Decided matches"
                    )
                    + _toss_html(toss),
                    unsafe_allow_html=True,
                )

        # ------------------------------------------------------------- Row 3
        h2h_col, compare_col, venue_col = st.columns(
            [1.42, 1.0, 1.0], gap="small"
        )

        h2h_table = bundle["h2h_table"]
        h2h_meta = (
            f"{len(h2h_table)} opponents" if not h2h_table.empty else None
        )

        with h2h_col:
            with st.container(key="card_team_h2h"):
                st.markdown(
                    _card_head(
                        "Head-to-Head vs Opponents", qualifier, meta=h2h_meta
                    )
                    + _h2h_html(h2h_table),
                    unsafe_allow_html=True,
                )

        with compare_col:
            with st.container(key="card_team_compare"):
                st.markdown(
                    _card_head("Two-Team Comparison", qualifier),
                    unsafe_allow_html=True,
                )
                if h2h_table.empty:
                    st.markdown(
                        '<div class="card-body">'
                        + _empty_html(
                            "team",
                            "No opponents to compare",
                            "No opponents match the selected team and season.",
                        )
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    opponent_options = h2h_table["opponent"].tolist()
                    widget_key = (
                        f"team_compare_opp_{_slug(team)}_"
                        f"{season if season is not None else 'all'}"
                    )
                    opponent = st.selectbox(
                        "Compare with",
                        opponent_options,
                        key=widget_key,
                    )
                    comparison = _team_comparison(
                        team, season, str(opponent)
                    )
                    st.markdown(
                        _compare_html(team, str(opponent), comparison),
                        unsafe_allow_html=True,
                    )

        with venue_col:
            with st.container(key="card_team_venue"):
                venues = bundle["venues"]
                st.markdown(
                    _card_head(
                        "Venue Record", qualifier, meta="Top 7 by matches"
                    )
                    + _venue_html(venues),
                    unsafe_allow_html=True,
                )

        # ------------------------------------------------------------- Row 4
        phase_col, bat_col, bowl_col = st.columns(
            [1.42, 1.0, 1.0], gap="small"
        )

        with phase_col:
            with st.container(key="card_team_phase"):
                phase = bundle["phase"]
                st.markdown(
                    _card_head(
                        "Phase Performance", qualifier, meta="Batting & Bowling"
                    ),
                    unsafe_allow_html=True,
                )
                phase_fig = bundle["phase_fig"]
                if phase_fig is None:
                    st.markdown(
                        '<div class="card-body">'
                        + _empty_html(
                            "stumps",
                            "No phase data",
                            "No deliveries match the selected team and season.",
                        )
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.plotly_chart(
                        phase_fig,
                        width="stretch",
                        theme=None,
                        config=charts.PLOTLY_CONFIG,
                        key="team_phase_chart",
                    )
                    st.markdown(
                        _phase_table_html(phase), unsafe_allow_html=True
                    )

        with bat_col:
            with st.container(key="card_team_bat"):
                scorers = bundle["scorers"]
                st.markdown(
                    _card_head("Top Batters", qualifier)
                    + _player_leaderboard_html(
                        scorers,
                        name_column="batter",
                        value_column="runs",
                        value_label="Runs",
                        empty_icon="bat",
                        empty_title="No batting data",
                        empty_text="No batter totals for this team in the selected filters.",
                    ),
                    unsafe_allow_html=True,
                )

        with bowl_col:
            with st.container(key="card_team_bowl"):
                bowlers = bundle["bowlers"]
                st.markdown(
                    _card_head("Top Bowlers", qualifier)
                    + _player_leaderboard_html(
                        bowlers,
                        name_column="bowler",
                        value_column="wickets",
                        value_label="Wickets",
                        empty_icon="ball",
                        empty_title="No bowling data",
                        empty_text="No bowler wickets for this team in the selected filters.",
                    ),
                    unsafe_allow_html=True,
                )

        # ------------------------------------------------------------- Row 5
        big_runs_col, big_wkts_col, recent_col = st.columns(
            [1.0, 1.0, 1.45], gap="small"
        )

        with big_runs_col:
            with st.container(key="card_team_bigruns"):
                big_runs = bundle["big_runs"]
                st.markdown(
                    _card_head("Biggest Wins by Runs", qualifier)
                    + _big_wins_html(big_runs, "runs"),
                    unsafe_allow_html=True,
                )

        with big_wkts_col:
            with st.container(key="card_team_bigwkts"):
                big_wkts = bundle["big_wkts"]
                st.markdown(
                    _card_head("Biggest Wins by Wickets", qualifier)
                    + _big_wins_html(big_wkts, "wickets"),
                    unsafe_allow_html=True,
                )

        with recent_col:
            with st.container(key="card_team_recent"):
                recent = bundle["recent"]
                st.markdown(
                    _card_head(
                        "Last 10 Results", qualifier, meta="Newest first"
                    )
                    + _recent_html(recent),
                    unsafe_allow_html=True,
                )

        st.markdown(
            '<div class="team-footnote" data-testid="team-footnote">'
            "Win % = wins / matches played; no-results count as matches, not "
            "wins or losses. Super-over winners count as wins. Phase split "
            "follows the 0-based over data: overs 1–6, 7–15 and 16–20; super "
            "overs are excluded from all phase and player totals. Highest "
            "totals use regulation innings from decided matches; lowest totals "
            "only count completed innings (all out or full 20 overs) from "
            "full-length non-DLS matches."
            "</div>",
            unsafe_allow_html=True,
        )
