"""Player Analysis page for the IPL Cricket Analytics dashboard."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd
import streamlit as st

from src import charts, metrics
from src.assets import (
    display_player_name,
    player_badge_html,
    player_initials,
    team_badge_html,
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
)

DEFAULT_PLAYER = "V Kohli"
DEFAULT_COMPARE = "RG Sharma"
OPPONENT_LIMIT = 7
VENUE_LIMIT = 7
MATCHUP_LIMIT = 6
AWARD_LIMIT = 10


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


def _fmt_overs(balls: int) -> str:
    """Cricket overs notation from legal balls (e.g. 3521 -> 586.5)."""
    return f"{int(balls) // 6}.{int(balls) % 6}"


def _fmt_highest(batting: dict[str, Any]) -> str:
    score = batting["highest_score"]
    if score is None:
        return "—"
    return f"{int(score)}{'*' if batting['highest_not_out'] else ''}"


def _fmt_date(value: Any) -> str:
    stamp = pd.Timestamp(value)
    return f"{stamp.day} {stamp.strftime('%b %Y')}"


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def _scope_qualifier(season: int | None, opponent: str | None) -> str | None:
    parts: list[str] = []
    if season is not None:
        parts.append(str(season))
    if opponent is not None:
        parts.append(f"vs {team_short_name(opponent)}")
    return " · ".join(parts) if parts else None


def _team_options(matches: pd.DataFrame) -> list[str]:
    """Current teams in display order, followed by historical teams."""
    available = metrics.filter_options(matches)["teams"]
    ordered = [team for team in DISPLAY_TEAM_ORDER if team in available]
    ordered += [team for team in available if team not in ordered]
    return ordered


# ---------------------------------------------------------------------------
# Player hero
# ---------------------------------------------------------------------------
def _player_hero_html(
    player: str,
    profile: dict[str, Any],
    batting: dict[str, Any],
    bowling: dict[str, Any],
    teams: list[str],
    season: int | None,
    opponent: str | None,
    season_span: str,
) -> str:
    display = display_player_name(player)
    initials = player_initials(player)
    badge = player_badge_html(player, "lg")

    if season is None:
        season_text = f"All Seasons · {season_span}"
    else:
        season_text = f"Season {season}"

    if profile["has_data"]:
        bits = [f"{int(profile['matches']):,} matches"]
        if batting["has_data"]:
            bits.append(f"{int(batting['runs']):,} runs")
        if bowling["has_data"]:
            wickets = int(bowling["wickets"])
            bits.append(f"{wickets:,} {'wkt' if wickets == 1 else 'wkts'}")
        stats_text = " · ".join(bits)
    else:
        stats_text = "No batting or bowling data under these filters"

    opponent_html = ""
    if opponent is not None:
        opponent_html = (
            '<span class="th-dot">·</span>'
            f"<span>vs {_esc(opponent)}</span>"
        )

    teams_html = ""
    if teams:
        chips = "".join(
            '<span class="player-hero-team">'
            f"{team_badge_html(team, 'xs')}"
            f"<span>{_esc(team_short_name(team))}</span></span>"
            for team in teams
        )
        teams_html = f'<div class="player-hero-teams">{chips}</div>'

    return (
        '<div class="player-hero" data-testid="player-hero" '
        f'data-player="{_esc(player)}" data-has-data="{str(bool(profile["has_data"])).lower()}">'
        '<div class="player-hero-glow" aria-hidden="true"></div>'
        f'<div class="player-hero-badge">{badge}</div>'
        '<div class="player-hero-copy">'
        '<span class="team-hero-eyebrow">Player Analysis</span>'
        f"<h1>{_esc(display)}</h1>"
        f"{teams_html}"
        f'<p><strong>{_esc(season_text)}</strong>'
        f'<span class="th-dot">·</span><span>{_esc(stats_text)}</span>'
        f"{opponent_html}</p>"
        "</div>"
        f'<div class="player-hero-mark" aria-hidden="true">{_esc(initials)}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------
def _player_kpis_html(
    matches_played: int,
    batting: dict[str, Any],
    bowling: dict[str, Any],
    catches: int,
    awards: int,
) -> str:
    bat_has = bool(batting["has_data"])
    bowl_has = bool(bowling["has_data"])
    cards = [
        _kpi_card(
            "player_matches",
            "Matches",
            _fmt_int(matches_played),
            svg_icon("calendar"),
        ),
        _kpi_card(
            "player_runs",
            "Runs",
            _fmt_int(batting["runs"]) if bat_has else "—",
            svg_icon("bat"),
        ),
        _kpi_card(
            "player_sr",
            "Strike Rate",
            _fmt_rate(batting["strike_rate"]) if bat_has else "—",
            svg_icon("arrow_right"),
        ),
        _kpi_card(
            "player_avg",
            "Batting Avg",
            _fmt_rate(batting["average"]) if bat_has else "—",
            svg_icon("player"),
        ),
        _kpi_card(
            "player_wickets",
            "Wickets",
            _fmt_int(bowling["wickets"]) if bowl_has else "—",
            svg_icon("stumps"),
        ),
        _kpi_card(
            "player_econ",
            "Economy",
            _fmt_rate(bowling["economy"]) if bowl_has else "—",
            svg_icon("ball"),
        ),
        _kpi_card(
            "player_catches",
            "Catches",
            _fmt_int(catches),
            svg_icon("catch"),
        ),
        _kpi_card(
            "player_potm",
            "POTM Awards",
            _fmt_int(awards),
            svg_icon("trophy"),
            icon_class="kpi-icon-gold",
        ),
    ]
    return (
        '<div class="player-kpis" data-testid="player-kpis">'
        f'{"".join(cards)}</div>'
    )


# ---------------------------------------------------------------------------
# Batting / bowling stat sheets
# ---------------------------------------------------------------------------
def _stat_tile_html(key: str, label: str, value: str) -> str:
    return (
        f'<div class="stat-tile" data-testid="stat-{_esc(key)}">'
        f'<span class="stat-label">{_esc(label)}</span>'
        f'<span class="stat-value">{_esc(value)}</span>'
        "</div>"
    )


def _stat_grid_html(tiles: list[tuple[str, str, str]], variant: str) -> str:
    body = "".join(_stat_tile_html(*tile) for tile in tiles)
    return (
        f'<div class="stat-grid stat-grid-{variant}" '
        f'data-testid="stat-grid-{variant}">{body}</div>'
    )


def _batting_card_html(batting: dict[str, Any]) -> str:
    if not batting["has_data"]:
        return (
            '<div class="card-body">'
            + _empty_html(
                "bat",
                "No batting data",
                "No batting innings under the selected filters.",
            )
            + "</div>"
        )
    tiles = [
        ("bat_matches", "Matches", _fmt_int(batting["matches"])),
        ("bat_innings", "Innings", _fmt_int(batting["innings"])),
        ("bat_runs", "Runs", _fmt_int(batting["runs"])),
        ("bat_balls", "Balls", _fmt_int(batting["balls_faced"])),
        ("bat_avg", "Average", _fmt_rate(batting["average"])),
        ("bat_sr", "Strike Rate", _fmt_rate(batting["strike_rate"])),
        ("bat_hs", "Highest Score", _fmt_highest(batting)),
        ("bat_50s", "50s", _fmt_int(batting["fifties"])),
        ("bat_100s", "100s", _fmt_int(batting["hundreds"])),
        ("bat_4s", "4s", _fmt_int(batting["fours"])),
        ("bat_6s", "6s", _fmt_int(batting["sixes"])),
        ("bat_ducks", "Ducks", _fmt_int(batting["ducks"])),
        ("bat_dot", "Dot %", _fmt_pct(batting["dot_pct"])),
        ("bat_boundary", "Boundary %", _fmt_pct(batting["boundary_pct"])),
    ]
    return '<div class="card-body">' + _stat_grid_html(tiles, "batting") + "</div>"


def _bowling_card_html(bowling: dict[str, Any]) -> str:
    if not bowling["has_data"]:
        return (
            '<div class="card-body">'
            + _empty_html(
                "ball",
                "No bowling data",
                "No bowling spells under the selected filters.",
            )
            + "</div>"
        )
    tiles = [
        ("bowl_innings", "Innings", _fmt_int(bowling["innings"])),
        ("bowl_overs", "Overs", _fmt_overs(bowling["balls_bowled"])),
        ("bowl_wickets", "Wickets", _fmt_int(bowling["wickets"])),
        ("bowl_econ", "Economy", _fmt_rate(bowling["economy"])),
        ("bowl_avg", "Average", _fmt_rate(bowling["average"])),
        ("bowl_sr", "Strike Rate", _fmt_rate(bowling["strike_rate"])),
        (
            "bowl_best",
            "Best Figures",
            str(bowling["best_figures"]) if bowling["best_figures"] else "—",
        ),
        (
            "bowl_4w",
            "4W Hauls",
            _fmt_int(bowling["four_wicket_hauls"]),
        ),
        (
            "bowl_5w",
            "5W Hauls",
            _fmt_int(bowling["five_wicket_hauls"]),
        ),
        ("bowl_dot", "Dot %", _fmt_pct(bowling["dot_pct"])),
    ]
    return '<div class="card-body">' + _stat_grid_html(tiles, "bowling") + "</div>"


# ---------------------------------------------------------------------------
# By opponent / by venue tables
# ---------------------------------------------------------------------------
def _opponent_table_html(table: pd.DataFrame, limit: int = OPPONENT_LIMIT) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "team",
                "No opponent data",
                "No matches against opponents under the selected filters.",
            )
            + "</div>"
        )
    shown = table.head(limit)
    rows = [
        '<div class="split-row head">'
        '<span class="split-name">Opp</span>'
        '<span class="split-num">M</span>'
        '<span class="split-num">Runs</span>'
        '<span class="split-num">SR</span>'
        '<span class="split-num">Wkts</span>'
        '<span class="split-num">Econ</span>'
        "</div>"
    ]
    for _, row in shown.iterrows():
        opponent = str(row["opponent"])
        played = int(row["matches"])
        runs = int(row["runs"])
        wickets = int(row["wickets"])
        title = (
            f"{opponent} · {played} matches · {runs:,} runs "
            f"(SR {_fmt_rate(row['strike_rate'])}) · {wickets} "
            f"{'wicket' if wickets == 1 else 'wickets'} "
            f"(Econ {_fmt_rate(row['economy'])})"
        )
        rows.append(
            '<div class="split-row" data-testid="opponent-row" '
            f'data-opponent="{_esc(opponent)}" data-matches="{played}" '
            f'data-runs="{runs}" data-wickets="{wickets}" '
            f'title="{_esc(title)}">'
            '<span class="split-name">'
            f'{team_badge_html(opponent, "xs")}'
            f'<span class="split-code">{_esc(team_short_name(opponent))}</span>'
            "</span>"
            f'<span class="split-num">{played}</span>'
            f'<span class="split-num">{runs:,}</span>'
            f'<span class="split-num">{_fmt_rate(row["strike_rate"])}</span>'
            f'<span class="split-num">{wickets}</span>'
            f'<span class="split-num">{_fmt_rate(row["economy"])}</span>'
            "</div>"
        )
    noun = "opponent" if len(table) == 1 else "opponents"
    note = f"Top {len(shown)} of {len(table)} {noun} by matches · hover for detail"
    return (
        '<div class="card-body">'
        '<div class="split-wrap">'
        f'<div class="split-table split-opponents">{"".join(rows)}</div>'
        f'<div class="card-note">{_esc(note)}</div>'
        "</div></div>"
    )


def _venue_table_html(table: pd.DataFrame, limit: int = VENUE_LIMIT) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "venue",
                "No venue data",
                "No venues under the selected filters.",
            )
            + "</div>"
        )
    shown = table.head(limit)
    rows = [
        '<div class="split-row head">'
        '<span class="split-name">Venue</span>'
        '<span class="split-num">M</span>'
        '<span class="split-num">Runs</span>'
        '<span class="split-num">SR</span>'
        '<span class="split-num">Wkts</span>'
        '<span class="split-num">Econ</span>'
        "</div>"
    ]
    for _, row in shown.iterrows():
        venue = str(row["venue"])
        played = int(row["matches"])
        runs = int(row["runs"])
        wickets = int(row["wickets"])
        title = (
            f"{venue} · {played} matches · {runs:,} runs "
            f"(SR {_fmt_rate(row['strike_rate'])}) · {wickets} "
            f"{'wicket' if wickets == 1 else 'wickets'} "
            f"(Econ {_fmt_rate(row['economy'])})"
        )
        rows.append(
            '<div class="split-row" data-testid="venue-row" '
            f'data-venue="{_esc(venue)}" data-matches="{played}" '
            f'data-runs="{runs}" data-wickets="{wickets}" '
            f'title="{_esc(title)}">'
            f'<span class="split-name venue">{_esc(venue)}</span>'
            f'<span class="split-num">{played}</span>'
            f'<span class="split-num">{runs:,}</span>'
            f'<span class="split-num">{_fmt_rate(row["strike_rate"])}</span>'
            f'<span class="split-num">{wickets}</span>'
            f'<span class="split-num">{_fmt_rate(row["economy"])}</span>'
            "</div>"
        )
    noun = "venue" if len(table) == 1 else "venues"
    note = f"Top {len(shown)} of {len(table)} {noun} by matches · hover for detail"
    return (
        '<div class="card-body">'
        '<div class="split-wrap">'
        f'<div class="split-table split-venues">{"".join(rows)}</div>'
        f'<div class="card-note">{_esc(note)}</div>'
        "</div></div>"
    )


# ---------------------------------------------------------------------------
# Phase / dismissals / matchups
# ---------------------------------------------------------------------------
def _phase_table_html(phase: pd.DataFrame) -> str:
    if phase.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "stumps",
                "No phase data",
                "No deliveries under the selected filters.",
            )
            + "</div>"
        )
    rows = [
        '<div class="pphase-row head groups">'
        '<span class="pphase-name"></span>'
        '<span class="pphase-span">Batting</span>'
        '<span class="pphase-span">Bowling</span>'
        "</div>",
        '<div class="pphase-row head cols">'
        '<span class="pphase-name">Overs</span>'
        "<span>Runs</span><span>SR</span>"
        "<span>Wkts</span><span>Econ</span>"
        "</div>",
    ]
    for _, row in phase.iterrows():
        key = str(row["phase_key"])
        rows.append(
            '<div class="pphase-row" data-testid="player-phase-row" '
            f'data-phase="{_esc(key)}" data-runs="{int(row["runs"])}" '
            f'data-wickets="{int(row["wickets"])}">'
            f'<span class="pphase-name"><strong>{_esc(row["phase"])}</strong>'
            f'<small>{_esc(row["overs_label"])}</small></span>'
            f'<span>{_fmt_int(row["runs"])}</span>'
            f'<span>{_fmt_rate(row["strike_rate"])}</span>'
            f'<span>{_fmt_int(row["wickets"])}</span>'
            f'<span>{_fmt_rate(row["economy"])}</span>'
            "</div>"
        )
    return (
        '<div class="card-body">'
        '<div class="pphase-wrap">'
        f'<div class="pphase-table" data-testid="player-phase-table">'
        f'{"".join(rows)}</div>'
        '<div class="card-note">Phase split: overs 1–6, 7–15, 16–20 · '
        "SR = runs / balls faced × 100 · Econ = runs conceded per over</div>"
        "</div></div>"
    )


def _dismissal_html(table: pd.DataFrame) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "stumps",
                "No dismissals",
                "No batting dismissals under the selected filters.",
            )
            + "</div>"
        )
    rows: list[str] = []
    for _, row in table.iterrows():
        kind = str(row["dismissal"])
        pct = float(row["pct"])
        width = max(0.0, min(100.0, pct))
        rows.append(
            '<div class="dismissal-row" data-testid="dismissal-row" '
            f'data-dismissal="{_esc(kind)}" data-count="{int(row["count"])}" '
            f'title="{_esc(row["label"])} · {int(row["count"])} dismissals '
            f'· {pct:.1f}%">'
            f'<span class="dismissal-label">{_esc(row["label"])}</span>'
            '<span class="dismissal-bar">'
            f'<span style="width:{width:.1f}%"></span></span>'
            f'<span class="dismissal-count">{int(row["count"])}</span>'
            f'<span class="dismissal-pct">{_fmt_pct(pct)}</span>'
            "</div>"
        )
    return (
        '<div class="card-body">'
        '<div class="dismissal-wrap">'
        f'<div class="dismissal-table" data-testid="dismissal-table">'
        f'{"".join(rows)}</div>'
        '<div class="card-note">Share of dismissals as batter · '
        "percentages of total dismissals</div>"
        "</div></div>"
    )


def _matchup_section_html(
    table: pd.DataFrame,
    *,
    key: str,
    caption: str,
    empty_text: str,
    name_column: str,
    value_column: str,
) -> str:
    header = (
        '<div class="matchup-row head">'
        f'<span class="matchup-name">{_esc("Bowler" if key == "as_batter" else "Batter")}</span>'
        '<span class="matchup-num">B</span>'
        '<span class="matchup-num">R</span>'
        '<span class="matchup-num">'
        f'{_esc("Outs" if key == "as_batter" else "Wkts")}</span>'
        "</div>"
    )
    if table.empty:
        body = f'<div class="matchup-empty">{_esc(empty_text)}</div>'
    else:
        rows: list[str] = [header]
        for _, row in table.iterrows():
            name = str(row[name_column])
            display = display_player_name(name)
            balls = int(row["balls"])
            runs = int(row["runs"] if key == "as_batter" else row["runs_conceded"])
            value = int(row[value_column])
            if key == "as_batter":
                detail = (
                    f"{display} · {balls} balls · {runs} runs · "
                    f"{value} {'dismissal' if value == 1 else 'dismissals'} · "
                    f"SR {_fmt_rate(row['strike_rate'])}"
                )
            else:
                detail = (
                    f"{display} · {balls} balls · {runs} runs conceded · "
                    f"{value} {'wicket' if value == 1 else 'wickets'} · "
                    f"Econ {_fmt_rate(row['economy'])}"
                )
            rows.append(
                '<div class="matchup-row" data-testid="matchup-row" '
                f'data-side="{_esc(key)}" data-player="{_esc(name)}" '
                f'data-value="{value}" title="{_esc(detail)}">'
                f'<span class="matchup-name">{_esc(display)}</span>'
                f'<span class="matchup-num">{balls}</span>'
                f'<span class="matchup-num">{runs}</span>'
                f'<span class="matchup-num">{value}</span>'
                "</div>"
            )
        body = "".join(rows)
    return (
        f'<div class="matchup-col matchup-{key}">'
        f'<div class="matchup-caption">{_esc(caption)}</div>'
        f'<div class="matchup-table">{body}</div>'
        "</div>"
    )


def _matchups_html(matchups: dict[str, pd.DataFrame]) -> str:
    as_batter = matchups["as_batter"]
    as_bowler = matchups["as_bowler"]
    if as_batter.empty and as_bowler.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "ball",
                "No matchups",
                "No batter vs bowler deliveries under the selected filters.",
            )
            + "</div>"
        )
    left = _matchup_section_html(
        as_batter,
        key="as_batter",
        caption="As Batter vs Bowlers",
        empty_text="No batting matchups under these filters.",
        name_column="bowler",
        value_column="dismissals",
    )
    right = _matchup_section_html(
        as_bowler,
        key="as_bowler",
        caption="As Bowler vs Batters",
        empty_text="No bowling matchups under these filters.",
        name_column="batter",
        value_column="wickets",
    )
    return (
        '<div class="card-body">'
        '<div class="matchup-wrap">'
        f'<div class="matchup-grid">{left}{right}</div>'
        f'<div class="card-note">Top {MATCHUP_LIMIT} each way · '
        "Outs / Wkts = dismissals credited to the bowler · hover for detail</div>"
        "</div></div>"
    )


# ---------------------------------------------------------------------------
# Fielding & awards
# ---------------------------------------------------------------------------
def _awards_html(
    catches: int,
    awards: pd.DataFrame,
    limit: int = AWARD_LIMIT,
) -> str:
    boxes = (
        '<div class="award-boxes">'
        '<div class="award-box" data-testid="award-catches">'
        '<span class="award-box-label">Catches</span>'
        f'<span class="award-box-value">{catches:,}</span>'
        "<span class=\"award-box-sub\">fielder + C&amp;B</span>"
        "</div>"
        '<div class="award-box gold" data-testid="award-potm">'
        '<span class="award-box-label">Player of the Match</span>'
        f'<span class="award-box-value">{len(awards):,}</span>'
        "<span class=\"award-box-sub\">awards</span>"
        "</div>"
        "</div>"
    )
    if awards.empty:
        listing = (
            '<div class="award-empty">No Player of the Match awards under '
            "the selected filters.</div>"
        )
    else:
        shown = awards.head(limit)
        rows: list[str] = []
        for _, row in shown.iterrows():
            opponent = str(row["opponent"])
            venue = str(row["venue"])
            season = int(row["season"])
            date = row["date"]
            title = f"{_fmt_date(date)} · vs {opponent} · {venue}"
            rows.append(
                '<div class="award-row" data-testid="award-row" '
                f'data-season="{season}" data-opponent="{_esc(opponent)}" '
                f'title="{_esc(title)}">'
                f'<span class="award-season">{season}</span>'
                '<span class="award-opp">'
                f'{team_badge_html(opponent, "xs")}'
                f'<span>{_esc(team_short_name(opponent))}</span></span>'
                f'<span class="award-venue">{_esc(venue)}</span>'
                f'<span class="award-date">{_esc(_fmt_date(date))}</span>'
                "</div>"
            )
        noun = "award" if len(awards) == 1 else "awards"
        if len(awards) > len(shown):
            note = f"Latest {len(shown)} of {len(awards)} {noun} · newest first"
        else:
            note = f"{len(awards)} {noun} · newest first"
        listing = (
            f'<div class="award-list" data-testid="award-list">'
            f'{"".join(rows)}'
            f'<div class="card-note">{_esc(note)}</div>'
            "</div>"
        )
    return (
        '<div class="card-body">'
        '<div class="awards-wrap">'
        f"{boxes}{listing}"
        "</div></div>"
    )


# ---------------------------------------------------------------------------
# Compare two players
# ---------------------------------------------------------------------------
def _compare_teams_line(teams: list[str]) -> str:
    if not teams:
        return "—"
    return " · ".join(team_short_name(team) for team in teams)


def _compare_value(
    stats: dict[str, Any],
    side: str,
    formatter,
) -> str:
    """Format one comparison value, showing a dash when that side is absent."""
    if side == "matches":
        has = stats["batting"]["has_data"] or stats["bowling"]["has_data"]
        if not has:
            return "—"
        return _fmt_int(stats["batting"]["matches"])
    if side == "batting":
        return formatter(stats["batting"]) if stats["batting"]["has_data"] else "—"
    if side == "bowling":
        return formatter(stats["bowling"]) if stats["bowling"]["has_data"] else "—"
    return formatter(stats[side])


def _compare_players_html(
    player_a: str,
    player_b: str,
    stats_a: dict[str, Any],
    stats_b: dict[str, Any],
) -> str:
    specs: list[tuple[str, str, str, Any]] = [
        ("matches", "Matches", "matches", None),
        ("runs", "Runs", "batting", lambda s: _fmt_int(s["runs"])),
        (
            "strike_rate",
            "Strike Rate",
            "batting",
            lambda s: _fmt_rate(s["strike_rate"]),
        ),
        ("average", "Average", "batting", lambda s: _fmt_rate(s["average"])),
        ("highest_score", "Highest Score", "batting", _fmt_highest),
        ("fifties", "50s", "batting", lambda s: _fmt_int(s["fifties"])),
        ("hundreds", "100s", "batting", lambda s: _fmt_int(s["hundreds"])),
        ("wickets", "Wickets", "bowling", lambda s: _fmt_int(s["wickets"])),
        ("economy", "Economy", "bowling", lambda s: _fmt_rate(s["economy"])),
        (
            "best_figures",
            "Best Figures",
            "bowling",
            lambda s: str(s["best_figures"]) if s["best_figures"] else "—",
        ),
        ("catches", "Catches", "catches", lambda s: _fmt_int(s)),
        ("potm", "POTM", "awards", lambda s: _fmt_int(s)),
    ]
    rows: list[str] = []
    for key, label, side, formatter in specs:
        if formatter is None:
            val_a = _compare_value(stats_a, side, lambda s: "")
            val_b = _compare_value(stats_b, side, lambda s: "")
        else:
            val_a = _compare_value(stats_a, side, formatter)
            val_b = _compare_value(stats_b, side, formatter)
        rows.append(
            '<div class="pcompare-row" data-testid="compare-row" '
            f'data-metric="{_esc(key)}">'
            f'<span class="pc-val left">{_esc(val_a)}</span>'
            f'<span class="pc-label">{_esc(label)}</span>'
            f'<span class="pc-val right">{_esc(val_b)}</span>'
            "</div>"
        )
    row_html = "".join(rows)
    name_a = display_player_name(player_a)
    name_b = display_player_name(player_b)
    teams_a = _compare_teams_line(stats_a["teams"])
    teams_b = _compare_teams_line(stats_b["teams"])

    notes: list[str] = ["Compared under the current season & opponent filters"]
    for name, stats in ((name_a, stats_a), (name_b, stats_b)):
        if not (stats["batting"]["has_data"] or stats["bowling"]["has_data"]):
            notes.append(f"no data for {name} in this scope")
    note = " · ".join(notes)

    return (
        '<div class="pcompare-wrap" data-testid="player-compare" '
        f'data-player-a="{_esc(player_a)}" data-player-b="{_esc(player_b)}">'
        '<div class="pcompare-head">'
        '<div class="pcompare-side">'
        f'<span class="pcompare-avatar">{player_badge_html(player_a, "md")}</span>'
        '<div class="pcompare-who">'
        f'<strong title="{_esc(name_a)}">{_esc(name_a)}</strong>'
        f"<span>{_esc(teams_a)}</span>"
        "</div></div>"
        '<span class="pcompare-vs">VS</span>'
        '<div class="pcompare-side right">'
        '<div class="pcompare-who">'
        f'<strong title="{_esc(name_b)}">{_esc(name_b)}</strong>'
        f"<span>{_esc(teams_b)}</span>"
        "</div>"
        f'<span class="pcompare-avatar">{player_badge_html(player_b, "md")}</span>'
        "</div></div>"
        f'<div class="pcompare-rows">{row_html}</div>'
        f'<div class="card-note">{_esc(note)}</div>'
        "</div>"
    )


def _player_stats(
    deliveries: pd.DataFrame,
    matches: pd.DataFrame,
    player: str,
    season: int | None,
    opponent: str | None,
) -> dict[str, Any]:
    batting = metrics.player_batting_stats(
        deliveries, matches, player, season=season, opponent=opponent
    )
    bowling = metrics.player_bowling_stats(
        deliveries, matches, player, season=season, opponent=opponent
    )
    awards = metrics.player_potm_awards(
        deliveries, matches, player, season=season, opponent=opponent
    )
    profile = metrics.player_profile(
        deliveries, matches, player, season=season, opponent=opponent
    )
    # Career teams keep the hero/compare informative when the filters return
    # no rows for the selected player.
    teams = profile["teams"]
    if not teams:
        teams = metrics.player_profile(deliveries, matches, player)["teams"]
    return {
        "batting": batting,
        "bowling": bowling,
        "catches": metrics.player_catches(
            deliveries, matches, player, season=season, opponent=opponent
        ),
        "awards": len(awards),
        "award_table": awards,
        "profile": profile,
        "teams": teams,
    }


# ---------------------------------------------------------------------------
# Cached page data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _player_list() -> list[str]:
    _matches, deliveries = load_dashboard_data()
    return metrics.available_players(deliveries)


@st.cache_data(show_spinner=False)
def _player_stats_cached(
    player: str,
    season: int | None,
    opponent: str | None,
) -> dict[str, Any]:
    matches, deliveries = load_dashboard_data()
    return _player_stats(deliveries, matches, player, season, opponent)


@st.cache_data(show_spinner=False)
def _player_page_bundle(
    player: str,
    season: int | None,
    opponent: str | None,
) -> dict[str, Any]:
    matches, deliveries = load_dashboard_data()
    stats = _player_stats(deliveries, matches, player, season, opponent)
    trend = metrics.player_season_trend(
        deliveries, matches, player, season=season, opponent=opponent
    )
    opponents = metrics.player_by_opponent(
        deliveries, matches, player, season=season, opponent=opponent
    )
    venues = metrics.player_by_venue(
        deliveries, matches, player, season=season, opponent=opponent
    )
    phase = metrics.player_phase_performance(
        deliveries, matches, player, season=season, opponent=opponent
    )
    dismissals = metrics.player_dismissal_types(
        deliveries, matches, player, season=season, opponent=opponent
    )
    matchups = metrics.player_matchups(
        deliveries,
        matches,
        player,
        season=season,
        opponent=opponent,
        limit=MATCHUP_LIMIT,
    )
    return {
        "stats": stats,
        "trend": trend,
        "opponents": opponents,
        "venues": venues,
        "phase": phase,
        "dismissals": dismissals,
        "matchups": matchups,
        "trend_fig": charts.player_season_chart(trend, height=262),
    }


# ---------------------------------------------------------------------------
# Page entry point
# ---------------------------------------------------------------------------
def render_players(matches: pd.DataFrame, deliveries: pd.DataFrame) -> None:
    del deliveries
    options = metrics.filter_options(matches)
    player_options = _player_list()
    if not player_options:
        st.markdown(
            '<div class="placeholder-page"><div class="placeholder-card">'
            '<div class="empty-icon" style="margin:0 auto 14px auto">'
            f'{svg_icon("player")}</div>'
            "<h1>Player Analysis</h1>"
            "<p>No player data is available.</p>"
            "</div></div>",
            unsafe_allow_html=True,
        )
        return

    default_index = (
        player_options.index(DEFAULT_PLAYER)
        if DEFAULT_PLAYER in player_options
        else 0
    )
    season_options = ["All"] + [
        str(s) for s in sorted(options["seasons"], reverse=True)
    ]
    teams = _team_options(matches)
    opponent_options = ["All"] + teams

    with st.container(key="player_root"):
        left_col, filter_col = st.columns([7.3, 1.0], gap="small")

        # Widgets are rendered first (in the right column) so the page body can
        # use their values; Streamlit keeps the columns visually side by side.
        with filter_col:
            with st.container(key="filter_panel"):
                player_choice = st.selectbox(
                    "Player",
                    player_options,
                    index=default_index,
                    format_func=display_player_name,
                    key="player_filter_player",
                )
                season_choice = st.selectbox(
                    "Season",
                    season_options,
                    key="player_filter_season",
                )
                opponent_choice = st.selectbox(
                    "Opponent",
                    opponent_options,
                    key="player_filter_opponent",
                )

        player = str(player_choice)
        season = None if season_choice == "All" else int(season_choice)
        opponent = None if opponent_choice == "All" else str(opponent_choice)
        qualifier = _scope_qualifier(season, opponent)

        bundle = _player_page_bundle(player, season, opponent)
        stats = bundle["stats"]
        batting = stats["batting"]
        bowling = stats["bowling"]
        profile = stats["profile"]
        awards = stats["award_table"]
        hero_teams = stats["teams"]

        season_span = f"{options['seasons'][0]} – {options['seasons'][-1]}"
        if not options["seasons"]:
            season_span = ""

        with left_col:
            with st.container(key="player_hero"):
                st.markdown(
                    _player_hero_html(
                        player,
                        profile,
                        batting,
                        bowling,
                        hero_teams,
                        season,
                        opponent,
                        season_span,
                    ),
                    unsafe_allow_html=True,
                )

        st.markdown(
            _player_kpis_html(
                int(profile["matches"]),
                batting,
                bowling,
                stats["catches"],
                stats["awards"],
            ),
            unsafe_allow_html=True,
        )

        # ------------------------------------------------------------- Row 2
        bat_col, bowl_col = st.columns([1.42, 1.0], gap="small")

        with bat_col:
            with st.container(key="card_player_bat"):
                bat_meta = (
                    f"{batting['innings']} innings" if batting["has_data"] else None
                )
                st.markdown(
                    _card_head("Batting", qualifier, meta=bat_meta)
                    + _batting_card_html(batting),
                    unsafe_allow_html=True,
                )

        with bowl_col:
            with st.container(key="card_player_bowl"):
                bowl_meta = (
                    f"{bowling['innings']} innings" if bowling["has_data"] else None
                )
                st.markdown(
                    _card_head("Bowling", qualifier, meta=bowl_meta)
                    + _bowling_card_html(bowling),
                    unsafe_allow_html=True,
                )

        # ------------------------------------------------------------- Row 3
        trend = bundle["trend"]
        opponents = bundle["opponents"]
        venues = bundle["venues"]

        trend_col, opp_col, venue_col = st.columns(
            [1.45, 0.95, 1.08], gap="small"
        )

        with trend_col:
            with st.container(key="card_player_trend"):
                fig = bundle["trend_fig"]
                st.markdown(
                    _card_head("Season Trend", qualifier, meta="Runs & Wickets"),
                    unsafe_allow_html=True,
                )
                if fig is None:
                    st.markdown(
                        '<div class="card-body">'
                        + _empty_html(
                            "calendar",
                            "No season trend",
                            "No batting or bowling seasons under the selected filters.",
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
                        key="player_season_chart",
                    )

        with opp_col:
            with st.container(key="card_player_opp"):
                opp_meta = (
                    f"{len(opponents)} "
                    f"{'opponent' if len(opponents) == 1 else 'opponents'}"
                    if not opponents.empty
                    else None
                )
                st.markdown(
                    _card_head("By Opponent", qualifier, meta=opp_meta)
                    + _opponent_table_html(opponents),
                    unsafe_allow_html=True,
                )

        with venue_col:
            with st.container(key="card_player_venue"):
                venue_meta = (
                    f"{len(venues)} {'venue' if len(venues) == 1 else 'venues'}"
                    if not venues.empty
                    else None
                )
                st.markdown(
                    _card_head("By Venue", qualifier, meta=venue_meta)
                    + _venue_table_html(venues),
                    unsafe_allow_html=True,
                )

        # ------------------------------------------------------------- Row 4
        phase = bundle["phase"]
        dismissals = bundle["dismissals"]
        matchups = bundle["matchups"]

        phase_col, dismiss_col, matchups_col = st.columns(
            [1.0, 0.98, 1.42], gap="small"
        )

        with phase_col:
            with st.container(key="card_player_phase"):
                st.markdown(
                    _card_head(
                        "Phase Performance", qualifier, meta="Batting & Bowling"
                    )
                    + _phase_table_html(phase),
                    unsafe_allow_html=True,
                )

        with dismiss_col:
            with st.container(key="card_player_dismiss"):
                total_dismissals = int(dismissals["count"].sum()) if not dismissals.empty else 0
                dismiss_meta = (
                    f"{total_dismissals} "
                    f"{'dismissal' if total_dismissals == 1 else 'dismissals'}"
                    if total_dismissals
                    else None
                )
                st.markdown(
                    _card_head("Dismissal Types", qualifier, meta=dismiss_meta)
                    + _dismissal_html(dismissals),
                    unsafe_allow_html=True,
                )

        with matchups_col:
            with st.container(key="card_player_matchups"):
                st.markdown(
                    _card_head(
                        "Batter vs Bowler", qualifier, meta="Top matchups"
                    )
                    + _matchups_html(matchups),
                    unsafe_allow_html=True,
                )

        # ------------------------------------------------------------- Row 5
        compare_col, awards_col = st.columns([1.78, 1.0], gap="small")

        with compare_col:
            with st.container(key="card_player_compare"):
                st.markdown(
                    _card_head("Compare Two Players", qualifier, meta="Side by side"),
                    unsafe_allow_html=True,
                )
                default_compare = (
                    DEFAULT_COMPARE if player == DEFAULT_PLAYER else DEFAULT_PLAYER
                )
                if default_compare == player:
                    default_compare = next(
                        (name for name in player_options if name != player),
                        player,
                    )
                compare_index = (
                    player_options.index(default_compare)
                    if default_compare in player_options
                    else 0
                )
                compare_player = str(
                    st.selectbox(
                        "Compare with",
                        player_options,
                        index=compare_index,
                        format_func=display_player_name,
                        key=(
                            f"player_compare_player_{_slug(player)}_"
                            f"{season if season is not None else 'all'}_"
                            f"{_slug(opponent) if opponent else 'all'}"
                        ),
                    )
                )
                compare_stats = _player_stats_cached(
                    compare_player, season, opponent
                )
                st.markdown(
                    _compare_players_html(player, compare_player, stats, compare_stats),
                    unsafe_allow_html=True,
                )

        with awards_col:
            with st.container(key="card_player_awards"):
                award_meta = (
                    f"{len(awards)} {'award' if len(awards) == 1 else 'awards'}"
                    if not awards.empty
                    else None
                )
                st.markdown(
                    _card_head(
                        "Fielding & Awards", qualifier, meta=award_meta
                    )
                    + _awards_html(stats["catches"], awards),
                    unsafe_allow_html=True,
                )

        st.markdown(
            '<div class="team-footnote" data-testid="player-footnote">'
            "<strong>Definitions:</strong> Season, opponent (matches against "
            "that team only) and super-over exclusion apply to every section. "
            "Matches = matches with a batting or bowling appearance; Innings = "
            "innings batted / bowled. Batting: Strike Rate = runs / balls faced "
            "× 100 (wides excluded, no-balls count); Average = runs / dismissals "
            "as batter (retired hurt excluded); Highest Score * = not out; "
            "50s = innings of 50–99, 100s = 100+; Ducks = dismissed for 0; "
            "Dot % = 0-run balls faced / balls faced; Boundary % = (4s + 6s) / "
            "balls faced. Bowling: Economy = runs conceded / overs (byes, "
            "leg-byes and penalties not charged to the bowler); Average = runs "
            "conceded / wickets; Strike Rate = balls per wicket; Best Figures = "
            "most wickets, then fewest runs in an innings; 4W = exactly 4 "
            "wickets, 5W = 5+ wickets; Dot % = 0-run legal balls / legal balls. "
            "Phases: powerplay overs 1–6, middle 7–15, death 16–20. "
            "Catches = caught dismissals as fielder plus caught-and-bowled "
            "dismissals credited to the bowler. "
            "Player of the Match = award in a match the player batted or bowled "
            "in (shown by season, opponent, venue and date)."
            "</div>",
            unsafe_allow_html=True,
        )
