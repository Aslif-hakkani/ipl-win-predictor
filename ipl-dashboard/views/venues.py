"""Venue Insights & Records page for the IPL Cricket Analytics dashboard."""

from __future__ import annotations

import html
import math
import re
from typing import Any

import pandas as pd
import streamlit as st

from src import metrics
from src.assets import (
    display_player_name,
    team_badge_html,
    team_short_name,
)
from src.data_prep import load_dashboard_data
from src.icons import svg_icon
from views.overview import (
    _card_head,
    _empty_html,
    _esc,
    _kpi_card,
    _player_leaderboard_html,
)

DEFAULT_VENUE = "Wankhede Stadium"
VENTUE_RECORD_LIMIT = 5


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------
def _fmt_int(value: int | float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{int(value):,}"


def _fmt_pct(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.1f}%"


def _fmt_rate(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.2f}"


def _fmt_date(value: Any) -> str:
    stamp = pd.Timestamp(value)
    return f"{stamp.day} {stamp.strftime('%b %Y')}"


def _pct_width(value: float | None) -> float:
    if value is None or pd.isna(value):
        return 0.0
    return max(0.0, min(100.0, float(value)))


def _pct_attr(value: float | None) -> str:
    return f"{_pct_width(value):.1f}"


def _qual(season: int | None) -> str | None:
    return str(season) if season is not None else None


def _venue_initials(venue: str) -> str:
    words = re.findall(r"[A-Za-z]+", venue)
    if not words:
        return "VS"
    if len(words) == 1:
        return words[0][:2].upper()
    return (words[0][0] + words[1][0]).upper()


def _hero_size_class(venue: str) -> str:
    if len(venue) > 52:
        return " venue-hero--xlong"
    if len(venue) > 32:
        return " venue-hero--long"
    return ""


def _wkts_label(wickets: int) -> str:
    return f"{wickets} wkt" if wickets == 1 else f"{wickets} wkts"


def _span_text(first: int, last: int) -> str:
    if int(first) == int(last):
        return str(int(first))
    return f"{int(first)} – {int(last)}"


# ---------------------------------------------------------------------------
# Venue hero
# ---------------------------------------------------------------------------
def _venue_hero_html(
    venue: str,
    city: str,
    season: int | None,
    card: dict[str, Any] | None,
    venue_span: str,
    season_span: str,
) -> str:
    if season is None:
        season_text = (
            f"All Seasons · {venue_span}" if venue_span else "All Seasons"
        )
    else:
        season_text = f"Season {season}"

    if card is not None:
        matches = int(card["matches"])
        avg_first = card.get("avg_first_innings")
        stats_text = f"{matches:,} matches"
        if avg_first is not None and not pd.isna(avg_first):
            stats_text += f" · avg 1st innings {_fmt_avg(avg_first)}"
        has_data = "true"
    else:
        stats_text = "No matches at this venue under these filters"
        has_data = "false"

    city_html = (
        f'<span class="th-dot">·</span><span>{_esc(city)}</span>'
        if city
        else ""
    )

    return (
        f'<div class="venue-hero{_hero_size_class(venue)}" '
        f'data-testid="venue-hero" data-venue="{_esc(venue)}" '
        f'data-city="{_esc(city)}" data-season="{season if season is not None else "all"}" '
        f'data-has-data="{has_data}">'
        '<div class="venue-hero-glow" aria-hidden="true"></div>'
        '<div class="venue-hero-badge" aria-hidden="true">'
        f'{svg_icon("location")}</div>'
        '<div class="venue-hero-copy">'
        '<span class="team-hero-eyebrow">Venue Insights</span>'
        f'<h1 title="{_esc(venue)}">{_esc(venue)}</h1>'
        f'<p><strong>{_esc(season_text)}</strong>{city_html}'
        f'<span class="th-dot">·</span><span>{_esc(stats_text)}</span></p>'
        "</div>"
        f'<div class="venue-hero-mark" aria-hidden="true">'
        f"{_esc(_venue_initials(venue))}</div>"
        "</div>"
    )


def _fmt_avg(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "—"
    return f"{float(value):.2f}"


# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
def _venue_kpis_html(
    card: dict[str, Any] | None,
    highest: pd.DataFrame,
    lowest: pd.DataFrame,
) -> str:
    if card is not None:
        matches = _fmt_int(card["matches"])
        avg_first = _fmt_avg(card.get("avg_first_innings"))
        avg_second = _fmt_avg(card.get("avg_second_innings"))
        chase_pct = _fmt_pct(card.get("chasing_win_pct"))
    else:
        matches = avg_first = avg_second = chase_pct = "—"

    highest_text = (
        _fmt_int(int(highest.iloc[0]["runs"])) if not highest.empty else "—"
    )
    lowest_text = (
        _fmt_int(int(lowest.iloc[0]["runs"])) if not lowest.empty else "—"
    )

    cards = [
        _kpi_card(
            "venue_matches",
            "Matches",
            matches,
            svg_icon("calendar"),
        ),
        _kpi_card(
            "venue_avg_first",
            "Avg 1st Innings",
            avg_first,
            svg_icon("bat"),
        ),
        _kpi_card(
            "venue_avg_second",
            "Avg 2nd Innings",
            avg_second,
            svg_icon("ball"),
        ),
        _kpi_card(
            "venue_chase_pct",
            "Chasing Win %",
            chase_pct,
            svg_icon("arrow_right"),
        ),
        _kpi_card(
            "venue_highest",
            "Highest Total",
            highest_text,
            svg_icon("trophy"),
            icon_class="kpi-icon-gold",
        ),
        _kpi_card(
            "venue_lowest",
            "Lowest Total",
            lowest_text,
            svg_icon("stumps"),
        ),
    ]
    return (
        '<div class="venue-kpis" data-testid="venue-kpis">'
        f'{"".join(cards)}</div>'
    )


# ---------------------------------------------------------------------------
# Venue-scoped cards
# ---------------------------------------------------------------------------
def _toss_html(toss: dict[str, Any], venue: str) -> str:
    if int(toss["decided_matches"]) == 0:
        return (
            '<div class="card-body">'
            + _empty_html(
                "ball",
                "No toss data",
                "No decided matches at this venue for the selected season.",
            )
            + "</div>"
        )

    decisions = {item["toss_decision"]: item for item in toss["by_decision"].to_dict("records")}
    bat = decisions.get("bat", {})
    field = decisions.get("field", {})
    decided = int(toss["decided_matches"])
    toss_won_pct = toss["toss_winner_win_pct"]
    toss_lost_pct = toss["toss_loser_win_pct"]

    return (
        '<div class="card-body">'
        '<div class="toss-wrap">'
        '<div class="toss-grid">'
        '<div class="toss-box" data-testid="toss-won" '
        f'data-pct="{_pct_attr(toss_won_pct)}">'
        '<span class="toss-label">Won toss → won match</span>'
        f'<span class="toss-pct">{_fmt_pct(toss_won_pct)}</span>'
        f'<span class="toss-bar"><span style="width:{_pct_width(toss_won_pct):.1f}%">'
        "</span></span>"
        f'<span class="toss-detail">{int(toss["toss_winner_won"])} of '
        f"{decided} decided</span>"
        "</div>"
        '<div class="toss-box" data-testid="toss-lost" '
        f'data-pct="{_pct_attr(toss_lost_pct)}">'
        '<span class="toss-label">Lost toss → won match</span>'
        f'<span class="toss-pct">{_fmt_pct(toss_lost_pct)}</span>'
        f'<span class="toss-bar"><span style="width:{_pct_width(toss_lost_pct):.1f}%">'
        "</span></span>"
        f'<span class="toss-detail">{int(toss["toss_loser_won"])} of '
        f"{decided} decided</span>"
        "</div>"
        "</div>"
        '<div class="toss-decide">'
        '<div class="toss-decide-title">After winning the toss, chose</div>'
        '<div class="toss-chips">'
        '<div class="toss-chip" data-testid="toss-bat">'
        f'<strong>Chose Bat</strong><span>{int(bat.get("decided_matches", 0))}× · '
        f'{_fmt_pct(bat.get("toss_winner_win_pct"))}</span></div>'
        '<div class="toss-chip" data-testid="toss-field">'
        f'<strong>Chose Field</strong><span>{int(field.get("decided_matches", 0))}× · '
        f'{_fmt_pct(field.get("toss_winner_win_pct"))}</span></div>'
        "</div>"
        "</div>"
        f'<div class="card-note">Based on {decided} decided matches at '
        f"{_esc(venue)} · no-results excluded · chip win % = toss winner "
        "went on to win</div>"
        "</div></div>"
    )


def _vteam_row_html(row: pd.Series) -> str:
    team = str(row["team"])
    played = int(row["played"])
    wins = int(row["wins"])
    losses = int(row["losses"])
    no_result = int(row["no_result"])
    pct = row["win_pct"]
    title = (
        f"{team} · {played} played · {wins} W, {losses} L, "
        f"{no_result} NR · {_fmt_pct(pct)}"
    )
    return (
        '<div class="vteam-row" data-testid="vteam-row" '
        f'data-team="{_esc(team)}" data-played="{played}" '
        f'data-wins="{wins}" data-losses="{losses}" '
        f'data-no-result="{no_result}" title="{_esc(title)}">'
        '<span class="vteam-team">'
        f'{team_badge_html(team, "xs")}'
        f'<span class="vteam-code">{_esc(team_short_name(team))}</span>'
        "</span>"
        f'<span class="vteam-num">{played}</span>'
        f'<span class="vteam-num">{wins}</span>'
        f'<span class="vteam-num">{losses}</span>'
        f'<span class="vteam-num">{no_result}</span>'
        f'<span class="vteam-pct">{_fmt_pct(pct)}</span>'
        "</div>"
    )


def _vteam_col_html(subset: pd.DataFrame) -> str:
    head = (
        '<div class="vteam-row head">'
        '<span class="vteam-team">Team</span>'
        '<span class="vteam-num">P</span>'
        '<span class="vteam-num">W</span>'
        '<span class="vteam-num">L</span>'
        '<span class="vteam-num">NR</span>'
        '<span class="vteam-pct">Win %</span>'
        "</div>"
    )
    body = "".join(_vteam_row_html(row) for _, row in subset.iterrows())
    return f'<div class="vteam-col">{head}{body}</div>'


def _team_records_html(table: pd.DataFrame) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "team",
                "No team records",
                "No team has played at this venue under the selected filters.",
            )
            + "</div>"
        )
    mid = int(math.ceil(len(table) / 2))
    left = _vteam_col_html(table.iloc[:mid])
    right = _vteam_col_html(table.iloc[mid:]) if mid < len(table) else ""
    return (
        '<div class="card-body">'
        '<div class="vteam-wrap">'
        f'<div class="vteam-grid">{left}{right}</div>'
        '<div class="card-note">Win % = wins / matches played · '
        "no-results count as played, not wins or losses</div>"
        "</div></div>"
    )


def _totals_html(table: pd.DataFrame, kind: str) -> str:
    if table.empty:
        if kind == "highest":
            title = "No totals found"
            text = "No regulation innings at this venue for the selected season."
            icon = "bat"
        else:
            title = "No completed innings"
            text = "No full-length completed innings at this venue for the selected season."
            icon = "stumps"
        return (
            '<div class="card-body">' + _empty_html(icon, title, text) + "</div>"
        )

    rows = [
        '<div class="vlist-row head">'
        '<span class="vlist-rank">#</span>'
        '<span class="vlist-main">Team</span>'
        '<span class="vlist-value">Score</span>'
        '<span class="vlist-season">Year</span>'
        "</div>"
    ]
    for position, (_, row) in enumerate(table.iterrows(), start=1):
        team = str(row["batting_team"])
        opponent = str(row["opponent"])
        season = int(row["season"])
        runs = int(row["runs"])
        balls = int(row["balls"])
        wickets = int(row["wickets"])
        all_out = bool(row["all_out"])
        detail = f"{balls} balls · {_wkts_label(wickets)}"
        if all_out:
            detail += " · all out"
        title = (
            f"{team} vs {opponent} · {runs} all out? {'yes' if all_out else 'no'} · "
            f"{balls} balls, {wickets} wickets · {row['venue']} · "
            f"{_fmt_date(row['date'])} · {season}"
        )
        active = " active" if position == 1 else ""
        rows.append(
            f'<div class="vlist-row{active}" data-testid="venue-total-row" '
            f'data-kind="{kind}" data-match-id="{int(row["match_id"])}" '
            f'data-runs="{runs}" data-team="{_esc(team)}" '
            f'data-season="{season}" title="{_esc(title)}">'
            f'<span class="vlist-rank">{position}</span>'
            '<span class="vlist-main">'
            '<span class="vlist-top">'
            f'{team_badge_html(team, "xs")}'
            f'<strong class="vlist-name">{_esc(team_short_name(team))} vs '
            f'{_esc(team_short_name(opponent))}</strong>'
            "</span>"
            f'<small class="vlist-sub">{_esc(detail)}</small>'
            "</span>"
            f'<span class="vlist-value">{runs:,}</span>'
            f'<span class="vlist-season">{season}</span>'
            "</div>"
        )
    note = (
        "Highest regulation innings totals · super overs excluded"
        if kind == "highest"
        else "Lowest completed full-length non-DLS innings · all out or 20 overs"
    )
    return (
        '<div class="card-body">'
        '<div class="vlist-wrap">'
        f'<div class="vlist vlist-totals" data-testid="venue-{kind}-list">'
        f'{"".join(rows)}</div>'
        f'<div class="card-note">{_esc(note)}</div>'
        "</div></div>"
    )


# ---------------------------------------------------------------------------
# All-time record cards
# ---------------------------------------------------------------------------
def _record_score_row_html(position: int, row: pd.Series) -> str:
    batter = str(row["batter"])
    name = display_player_name(batter)
    team = str(row["batting_team"])
    opponent = str(row["opponent"])
    season = int(row["season"])
    runs = int(row["runs"])
    balls = int(row["balls"])
    strike_rate = row["strike_rate"]
    not_out = bool(row["not_out"])
    score_text = f"{runs}{'*' if not_out else ''}"
    detail = (
        f"{team_short_name(team)} vs {team_short_name(opponent)} · "
        f"{balls} balls · SR {_fmt_rate(strike_rate)}"
    )
    title = (
        f"{name} ({team}) vs {opponent} · {score_text} off {balls} balls "
        f"(SR {_fmt_rate(strike_rate)}) · {row['venue']} · "
        f"{_fmt_date(row['date'])} · {season}"
    )
    active = " active" if position == 1 else ""
    return (
        f'<div class="vlist-row{active}" data-testid="record-score-row" '
        f'data-match-id="{int(row["match_id"])}" data-player="{_esc(batter)}" '
        f'data-runs="{runs}" data-balls="{balls}" '
        f'data-not-out="{str(not_out).lower()}" data-season="{season}" '
        f'title="{_esc(title)}">'
        f'<span class="vlist-rank">{position}</span>'
        '<span class="vlist-main">'
        '<span class="vlist-top">'
        f'{team_badge_html(team, "xs")}'
        f'<strong class="vlist-name">{_esc(name)}</strong>'
        "</span>"
        f'<small class="vlist-sub">{_esc(detail)}</small>'
        "</span>"
        f'<span class="vlist-value">{_esc(score_text)}</span>'
        f'<span class="vlist-season">{season}</span>'
        "</div>"
    )


def _record_bowl_row_html(position: int, row: pd.Series) -> str:
    bowler = str(row["bowler"])
    name = display_player_name(bowler)
    team = str(row["bowling_team"])
    opponent = str(row["opponent"])
    season = int(row["season"])
    wickets = int(row["wickets"])
    runs_conceded = int(row["runs_conceded"])
    balls = int(row["balls"])
    economy = row["economy"]
    figures = f"{wickets}/{runs_conceded}"
    detail = (
        f"{team_short_name(team)} vs {team_short_name(opponent)} · "
        f"{balls} balls · Econ {_fmt_rate(economy)}"
    )
    title = (
        f"{name} ({team}) vs {opponent} · {figures} · {balls} balls "
        f"(Econ {_fmt_rate(economy)}) · {row['venue']} · "
        f"{_fmt_date(row['date'])} · {season}"
    )
    active = " active" if position == 1 else ""
    return (
        f'<div class="vlist-row{active}" data-testid="record-bowl-row" '
        f'data-match-id="{int(row["match_id"])}" data-player="{_esc(bowler)}" '
        f'data-wickets="{wickets}" data-runs-conceded="{runs_conceded}" '
        f'data-balls="{balls}" data-season="{season}" title="{_esc(title)}">'
        f'<span class="vlist-rank">{position}</span>'
        '<span class="vlist-main">'
        '<span class="vlist-top">'
        f'{team_badge_html(team, "xs")}'
        f'<strong class="vlist-name">{_esc(name)}</strong>'
        "</span>"
        f'<small class="vlist-sub">{_esc(detail)}</small>'
        "</span>"
        f'<span class="vlist-value">{_esc(figures)}</span>'
        f'<span class="vlist-season">{season}</span>'
        "</div>"
    )


def _highest_scores_html(table: pd.DataFrame) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "bat",
                "No batting records",
                "No regulation batting innings are available.",
            )
            + "</div>"
        )
    head = (
        '<div class="vlist-row head">'
        '<span class="vlist-rank">#</span>'
        '<span class="vlist-main">Batter</span>'
        '<span class="vlist-value">Runs</span>'
        '<span class="vlist-season">Year</span>'
        "</div>"
    )
    rows = "".join(
        _record_score_row_html(position, row)
        for position, (_, row) in enumerate(table.iterrows(), start=1)
    )
    return (
        '<div class="card-body">'
        '<div class="vlist-wrap">'
        f'<div class="vlist vlist-records" data-testid="record-score-list">'
        f'{head}{rows}</div>'
        '<div class="card-note">Top 5 individual innings · super overs excluded '
        "· * = not out</div>"
        "</div></div>"
    )


def _best_bowling_html(table: pd.DataFrame) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "ball",
                "No bowling records",
                "No regulation bowling spells are available.",
            )
            + "</div>"
        )
    head = (
        '<div class="vlist-row head">'
        '<span class="vlist-rank">#</span>'
        '<span class="vlist-main">Bowler</span>'
        '<span class="vlist-value">Figures</span>'
        '<span class="vlist-season">Year</span>'
        "</div>"
    )
    rows = "".join(
        _record_bowl_row_html(position, row)
        for position, (_, row) in enumerate(table.iterrows(), start=1)
    )
    return (
        '<div class="card-body">'
        '<div class="vlist-wrap">'
        f'<div class="vlist vlist-records" data-testid="record-bowl-list">'
        f'{head}{rows}</div>'
        '<div class="card-note">Top 5 innings figures · wickets exclude run outs, '
        "retired out and obstructing the field</div>"
        "</div></div>"
    )


def _big_win_record_row_html(position: int, row: pd.Series, kind: str) -> str:
    winner = str(row["winner"])
    opponent = str(row["opponent"])
    season = int(row["season"])
    if kind == "runs":
        margin = int(row["margin_runs"])
        value_text = f"{margin:,} runs"
        detail = (
            f"beat {opponent} · {int(row['first_innings_runs'])} vs "
            f"{int(row['second_innings_runs'])}"
        )
        title = (
            f"{winner} beat {opponent} by {margin} runs · "
            f"{int(row['first_innings_runs'])} vs "
            f"{int(row['second_innings_runs'])} · {row['venue']} · "
            f"{_fmt_date(row['date'])} · {season}"
        )
    else:
        wickets_left = int(row["wickets_left"])
        balls_left = int(row["balls_left"])
        value_text = f"{_wkts_label(wickets_left)}"
        detail = f"beat {opponent} · {balls_left} balls left"
        title = (
            f"{winner} beat {opponent} by {wickets_left} wickets · "
            f"{balls_left} balls left · {int(row['balls_faced'])} balls faced, "
            f"{int(row['wickets_lost'])} wickets lost · {row['venue']} · "
            f"{_fmt_date(row['date'])} · {season}"
        )
    active = " active" if position == 1 else ""
    return (
        f'<div class="vlist-row{active}" data-testid="record-win-row" '
        f'data-kind="{kind}" data-match-id="{int(row["match_id"])}" '
        f'data-winner="{_esc(winner)}" data-opponent="{_esc(opponent)}" '
        f'data-season="{season}" title="{_esc(title)}">'
        f'<span class="vlist-rank">{position}</span>'
        '<span class="vlist-main">'
        '<span class="vlist-top">'
        f'{team_badge_html(winner, "xs")}'
        f'<strong class="vlist-name">{_esc(winner)}</strong>'
        "</span>"
        f'<small class="vlist-sub">{_esc(detail)}</small>'
        "</span>"
        f'<span class="vlist-value">{_esc(value_text)}</span>'
        f'<span class="vlist-season">{season}</span>'
        "</div>"
    )


def _big_wins_html(table: pd.DataFrame, kind: str) -> str:
    if table.empty:
        if kind == "runs":
            return (
                '<div class="card-body">'
                + _empty_html(
                    "bat",
                    "No run-margin wins",
                    "No qualifying full-length wins by runs are available.",
                )
                + "</div>"
            )
        return (
            '<div class="card-body">'
            + _empty_html(
                "ball",
                "No wicket-margin wins",
                "No qualifying full-length chases are available.",
            )
            + "</div>"
        )
    head = (
        '<div class="vlist-row head">'
        '<span class="vlist-rank">#</span>'
        '<span class="vlist-main">Winner</span>'
        '<span class="vlist-value">Margin</span>'
        '<span class="vlist-season">Year</span>'
        "</div>"
    )
    rows = "".join(
        _big_win_record_row_html(position, row, kind)
        for position, (_, row) in enumerate(table.iterrows(), start=1)
    )
    note = (
        "Full-length non-DLS wins batting first · margin = 1st minus 2nd "
        "innings runs"
        if kind == "runs"
        else "Full-length non-DLS chases · ranked by wickets in hand, then balls left"
    )
    return (
        '<div class="card-body">'
        '<div class="vlist-wrap">'
        f'<div class="vlist vlist-wins" data-testid="record-win-{kind}-list">'
        f'{head}{rows}</div>'
        f'<div class="card-note">{_esc(note)}</div>'
        "</div></div>"
    )


def _cap_who_html(player: str, team: str) -> str:
    name = display_player_name(player)
    return (
        '<span class="cap-who">'
        f'{team_badge_html(team, "xs")}'
        f'<strong class="cap-name" title="{_esc(name)}">{_esc(name)}</strong>'
        f'<span class="cap-team">{_esc(team_short_name(team))}</span>'
        "</span>"
    )


def _caps_html(table: pd.DataFrame) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "trophy",
                "No cap winners",
                "No Orange Cap or Purple Cap data is available.",
            )
            + "</div>"
        )
    newest_first = table.sort_values("season", ascending=False).reset_index(drop=True)
    rows = [
        '<div class="cap-row head">'
        '<span class="cap-season">Season</span>'
        '<span class="cap-player cap-head-orange">Orange Cap</span>'
        '<span class="cap-num">Runs</span>'
        '<span class="cap-num">SR</span>'
        '<span class="cap-player cap-head-purple">Purple Cap</span>'
        '<span class="cap-num">Wkts</span>'
        '<span class="cap-num">Econ</span>'
        "</div>"
    ]
    for _, row in newest_first.iterrows():
        season = int(row["season"])
        orange_player = str(row["orange_player"])
        orange_team = str(row["orange_team"])
        purple_player = str(row["purple_player"])
        purple_team = str(row["purple_team"])
        orange_name = display_player_name(orange_player)
        purple_name = display_player_name(purple_player)
        orange_runs = int(row["orange_runs"])
        orange_sr = row["orange_strike_rate"]
        purple_wickets = int(row["purple_wickets"])
        purple_econ = row["purple_economy"]
        title = (
            f"{season} · Orange Cap: {orange_name} ({orange_team}) "
            f"{orange_runs} runs, SR {_fmt_rate(orange_sr)} · Purple Cap: "
            f"{purple_name} ({purple_team}) {purple_wickets} wickets, "
            f"Econ {_fmt_rate(purple_econ)}"
        )
        rows.append(
            '<div class="cap-row" data-testid="cap-row" '
            f'data-season="{season}" data-orange-player="{_esc(orange_player)}" '
            f'data-orange-runs="{orange_runs}" '
            f'data-purple-player="{_esc(purple_player)}" '
            f'data-purple-wickets="{purple_wickets}" title="{_esc(title)}">'
            f'<span class="cap-season">{season}</span>'
            f"{_cap_who_html(orange_player, orange_team)}"
            f'<span class="cap-num cap-strong">{orange_runs:,}</span>'
            f'<span class="cap-num">{_fmt_rate(orange_sr)}</span>'
            f"{_cap_who_html(purple_player, purple_team)}"
            f'<span class="cap-num cap-strong">{purple_wickets}</span>'
            f'<span class="cap-num">{_fmt_rate(purple_econ)}</span>'
            "</div>"
        )
    return (
        '<div class="card-body">'
        '<div class="caps-wrap">'
        f'<div class="caps-table" data-testid="caps-table">{"".join(rows)}</div>'
        '<div class="card-note">Team = side the player represented most that '
        "season · ties: Orange Cap fewer innings, Purple Cap lower economy · "
        "super overs excluded · newest first</div>"
        "</div></div>"
    )


def _records_head_html(seasons: list[int]) -> str:
    span = f"{seasons[0]} – {seasons[-1]}" if seasons else ""
    note = (
        f"All seasons ({span}) · independent of venue and season filters"
        if span
        else "All seasons · independent of venue and season filters"
    )
    return (
        '<div class="venue-records-head" data-testid="venue-records-head">'
        '<div class="venue-records-title">'
        '<span class="venue-records-kicker">All-Time Records</span>'
        "<h2>IPL Record Book</h2>"
        "</div>"
        f'<span class="venue-records-note">{_esc(note)}</span>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Cached page data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _venue_directory_cached() -> pd.DataFrame:
    matches, _deliveries = load_dashboard_data()
    return metrics.venue_directory(matches)


@st.cache_data(show_spinner=False)
def _venue_bundle(
    venue: str, season: int | None
) -> dict[str, Any]:
    matches, deliveries = load_dashboard_data()
    return {
        "card": metrics.venue_card(matches, season=season, venue=venue),
        "totals": metrics.venue_scoring_totals(
            deliveries,
            matches,
            n=VENTUE_RECORD_LIMIT,
            season=season,
            venue=venue,
        ),
        "toss": metrics.toss_impact(matches, season=season, venue=venue),
        "team_records": metrics.venue_team_records(
            matches, season=season, venue=venue
        ),
        "batters": metrics.top_run_scorers(
            deliveries,
            matches,
            n=VENTUE_RECORD_LIMIT,
            season=season,
            venue=venue,
        ),
        "bowlers": metrics.top_wicket_takers(
            deliveries,
            matches,
            n=VENTUE_RECORD_LIMIT,
            season=season,
            venue=venue,
        ),
    }


@st.cache_data(show_spinner=False)
def _venue_records_cached() -> dict[str, Any]:
    matches, deliveries = load_dashboard_data()
    return {
        "highest_scores": metrics.record_highest_scores(
            deliveries, matches, n=VENTUE_RECORD_LIMIT
        ),
        "best_bowling": metrics.record_best_bowling(
            deliveries, matches, n=VENTUE_RECORD_LIMIT
        ),
        "big_runs": metrics.record_biggest_run_wins(
            matches, deliveries, n=VENTUE_RECORD_LIMIT
        ),
        "big_wkts": metrics.record_biggest_wicket_wins(
            matches, deliveries, n=VENTUE_RECORD_LIMIT
        ),
        "caps": metrics.cap_winners_by_season(deliveries, matches),
    }


# ---------------------------------------------------------------------------
# Page entry point
# ---------------------------------------------------------------------------
def render_venues(matches: pd.DataFrame, deliveries: pd.DataFrame) -> None:
    del deliveries
    options = metrics.filter_options(matches)
    season_options = ["All"] + [
        str(s) for s in sorted(options["seasons"], reverse=True)
    ]
    seasons = sorted(int(s) for s in options["seasons"])
    season_span = (
        f"{seasons[0]} – {seasons[-1]}" if seasons else ""
    )

    directory = _venue_directory_cached()
    venues = directory["venue"].tolist()
    if not venues:
        st.markdown(
            '<div class="placeholder-page"><div class="placeholder-card">'
            '<div class="empty-icon" style="margin:0 auto 14px auto">'
            f'{svg_icon("venue")}</div>'
            "<h1>Venue Insights</h1>"
            "<p>No venue data is available.</p>"
            "</div></div>",
            unsafe_allow_html=True,
        )
        return

    city_by_venue = dict(zip(directory["venue"], directory["city"]))
    span_by_venue = {
        str(row["venue"]): _span_text(row["first_season"], row["last_season"])
        for _, row in directory.iterrows()
    }
    default_index = (
        venues.index(DEFAULT_VENUE) if DEFAULT_VENUE in venues else 0
    )
    qualifier = None

    with st.container(key="venue_root"):
        left_col, filter_col = st.columns([7.3, 1.0], gap="small")

        # Widgets are rendered first (in the right column) so the page body can
        # use their values; Streamlit keeps the columns visually side by side.
        with filter_col:
            with st.container(key="filter_panel"):
                venue_choice = st.selectbox(
                    "Venue",
                    venues,
                    index=default_index,
                    key="venue_filter_venue",
                )
                season_choice = st.selectbox(
                    "Season",
                    season_options,
                    key="venue_filter_season",
                )

        venue = str(venue_choice)
        season = None if season_choice == "All" else int(season_choice)
        qualifier = _qual(season)
        city = str(city_by_venue.get(venue, "") or "")

        bundle = _venue_bundle(venue, season)
        card = bundle["card"]
        totals = bundle["totals"]
        toss = bundle["toss"]
        team_records = bundle["team_records"]
        batters = bundle["batters"]
        bowlers = bundle["bowlers"]

        with left_col:
            with st.container(key="venue_hero"):
                st.markdown(
                    _venue_hero_html(
                        venue,
                        city,
                        season,
                        card,
                        span_by_venue.get(venue, season_span),
                        season_span,
                    ),
                    unsafe_allow_html=True,
                )

        st.markdown(
            _venue_kpis_html(card, totals["highest"], totals["lowest"]),
            unsafe_allow_html=True,
        )

        # ------------------------------------------------------- Row 2
        toss_col, teams_col, bat_col = st.columns(
            [1.0, 1.42, 1.0], gap="small"
        )

        with toss_col:
            with st.container(key="card_venue_toss"):
                st.markdown(
                    _card_head(
                        "Toss Impact", qualifier, meta="Decided matches"
                    )
                    + _toss_html(toss, venue),
                    unsafe_allow_html=True,
                )

        with teams_col:
            with st.container(key="card_venue_teams"):
                teams_meta = (
                    f"{len(team_records)} "
                    f"{'team' if len(team_records) == 1 else 'teams'}"
                    if not team_records.empty
                    else None
                )
                st.markdown(
                    _card_head("Team Records", qualifier, meta=teams_meta)
                    + _team_records_html(team_records),
                    unsafe_allow_html=True,
                )

        with bat_col:
            with st.container(key="card_venue_bat"):
                st.markdown(
                    _card_head(
                        "Top Batters",
                        qualifier,
                        meta=f"Top {VENTUE_RECORD_LIMIT}" if not batters.empty else None,
                    )
                    + _player_leaderboard_html(
                        batters,
                        name_column="batter",
                        value_column="runs",
                        value_label="Runs",
                        empty_icon="bat",
                        empty_title="No batting data",
                        empty_text="No batting innings at this venue for the selected season.",
                    ),
                    unsafe_allow_html=True,
                )

        # ------------------------------------------------------- Row 3
        bowl_col, high_col, low_col = st.columns(
            [1.0, 1.0, 1.0], gap="small"
        )

        with bowl_col:
            with st.container(key="card_venue_bowl"):
                st.markdown(
                    _card_head(
                        "Top Bowlers",
                        qualifier,
                        meta=f"Top {VENTUE_RECORD_LIMIT}" if not bowlers.empty else None,
                    )
                    + _player_leaderboard_html(
                        bowlers,
                        name_column="bowler",
                        value_column="wickets",
                        value_label="Wickets",
                        empty_icon="ball",
                        empty_title="No bowling data",
                        empty_text="No bowling spells at this venue for the selected season.",
                    ),
                    unsafe_allow_html=True,
                )

        with high_col:
            with st.container(key="card_venue_highest"):
                st.markdown(
                    _card_head(
                        "Highest Totals",
                        qualifier,
                        meta=f"Top {VENTUE_RECORD_LIMIT}"
                        if not totals["highest"].empty
                        else None,
                    )
                    + _totals_html(totals["highest"], "highest"),
                    unsafe_allow_html=True,
                )

        with low_col:
            with st.container(key="card_venue_lowest"):
                st.markdown(
                    _card_head(
                        "Lowest Totals",
                        qualifier,
                        meta=f"Top {VENTUE_RECORD_LIMIT}"
                        if not totals["lowest"].empty
                        else None,
                    )
                    + _totals_html(totals["lowest"], "lowest"),
                    unsafe_allow_html=True,
                )

        # ------------------------------------------- All-time Records
        st.markdown(_records_head_html(seasons), unsafe_allow_html=True)

        records = _venue_records_cached()
        highest_scores = records["highest_scores"]
        best_bowling = records["best_bowling"]
        big_runs = records["big_runs"]
        big_wkts = records["big_wkts"]
        caps = records["caps"]

        scores_col, bowling_col = st.columns([1.0, 1.0], gap="small")

        with scores_col:
            with st.container(key="card_venue_rec_scores"):
                st.markdown(
                    _card_head(
                        "Highest Individual Scores",
                        None,
                        meta="All-time · Top 5",
                    )
                    + _highest_scores_html(highest_scores),
                    unsafe_allow_html=True,
                )

        with bowling_col:
            with st.container(key="card_venue_rec_bowling"):
                st.markdown(
                    _card_head(
                        "Best Bowling Figures",
                        None,
                        meta="All-time · Top 5",
                    )
                    + _best_bowling_html(best_bowling),
                    unsafe_allow_html=True,
                )

        big_runs_col, big_wkts_col = st.columns([1.0, 1.0], gap="small")

        with big_runs_col:
            with st.container(key="card_venue_rec_bigruns"):
                st.markdown(
                    _card_head(
                        "Biggest Wins by Runs",
                        None,
                        meta="All-time · Top 5",
                    )
                    + _big_wins_html(big_runs, "runs"),
                    unsafe_allow_html=True,
                )

        with big_wkts_col:
            with st.container(key="card_venue_rec_bigwkts"):
                st.markdown(
                    _card_head(
                        "Biggest Wins by Wickets",
                        None,
                        meta="All-time · Top 5",
                    )
                    + _big_wins_html(big_wkts, "wickets"),
                    unsafe_allow_html=True,
                )

        with st.container(key="card_venue_caps"):
            caps_meta = (
                f"{len(caps)} seasons · newest first" if not caps.empty else None
            )
            st.markdown(
                _card_head(
                    "Orange & Purple Cap by Season",
                    None,
                    meta=caps_meta,
                )
                + _caps_html(caps),
                unsafe_allow_html=True,
            )

        st.markdown(
            '<div class="team-footnote" data-testid="venue-footnote">'
            "<strong>Definitions:</strong> Venue and season filters scope the "
            "venue hero, KPI cards and venue cards; the All-Time Records below "
            "use every season (2008 – 2024) regardless of those filters, and "
            "super overs are excluded from all totals. Matches = matches "
            "played at the venue in scope. Avg 1st / 2nd Innings = mean innings "
            "runs from the match summary. Chasing Win % = chasing wins / "
            "decisive matches (ties and no-results excluded). Highest Total = "
            "highest regulation innings total in decided matches. Lowest Total "
            "= lowest completed full-length, non-DLS innings (all out, or full "
            "20 overs with a 20-over target and no D/L method). Toss Impact: "
            "percentages use decided matches with a winner in scope (no-results "
            "excluded); Won / Lost toss → won match = toss winner / toss loser "
            "went on to win; Bat / Field chips show how often the toss winner "
            "chose that option and how often they then won. Team Records: "
            "played includes no-results; wins and losses exclude them; Win % = "
            "wins / matches played. Top Batters = regulation runs (strike rate "
            "uses balls faced, wides excluded); Top Bowlers = bowler wickets "
            "(run outs, retired out and obstructing the field excluded); both "
            "rank by runs / wickets, then fewer innings, then economy for "
            "bowlers. Highest Individual Scores: one regulation innings per "
            "batter, ranked by runs then fewer balls faced; * = not out; SR = "
            "runs / balls faced × 100. Best Bowling Figures: ranked by wickets, "
            "then fewest runs conceded, then fewest balls bowled; Econ = runs "
            "conceded / overs bowled (byes and leg-byes not charged). Biggest "
            "Wins by Runs = full-length, non-DLS matches with the winner batting "
            "first and the second innings completed; margin = first-innings "
            "runs minus second-innings runs (shown as 1st vs 2nd innings). "
            "Biggest Wins by Wickets = full-length, non-DLS chases, ranked by "
            "wickets in hand then balls left. Orange Cap = season leading run "
            "scorer (ties: fewer innings); Purple Cap = season leading wicket "
            "taker (ties: lower economy); team = side the player represented "
            "most that season."
            "</div>",
            unsafe_allow_html=True,
        )
