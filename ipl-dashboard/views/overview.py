"""Overview page for the IPL Cricket Analytics dashboard."""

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
    overview_hero_data_uri,
    player_badge_html,
    team_badge_html,
    team_short_name,
)
from src.data_prep import load_dashboard_data
from src.icons import svg_icon, trophy_icon

DISPLAY_TEAM_ORDER: tuple[str, ...] = (
    "Mumbai Indians",
    "Chennai Super Kings",
    "Royal Challengers Bengaluru",
    "Kolkata Knight Riders",
    "Sunrisers Hyderabad",
    "Rajasthan Royals",
    "Punjab Kings",
    "Delhi Capitals",
    "Gujarat Titans",
    "Lucknow Super Giants",
)


def _esc(value: object) -> str:
    return html.escape(str(value), quote=True)


def _init_class(seed: str) -> str:
    return f"init-{sum(ord(ch) for ch in seed) % 6}"


def _season_qualifier(season: int | None) -> str:
    return "All Seasons" if season is None else str(season)


def _card_head(
    title: str,
    qualifier: str | None = None,
    meta: str | None = None,
) -> str:
    qual_html = (
        f' <span class="qual">({_esc(qualifier)})</span>' if qualifier else ""
    )
    meta_html = f'<span class="card-meta">{_esc(meta)}</span>' if meta else ""
    return (
        '<div class="card-head">'
        f'<div class="card-title">{_esc(title)}{qual_html}</div>'
        f"{meta_html}</div>"
    )


def _empty_html(icon: str, title: str, text: str) -> str:
    return (
        '<div class="empty-state">'
        f'<div class="empty-icon">{svg_icon(icon)}</div>'
        f'<div class="empty-title">{_esc(title)}</div>'
        f'<div class="empty-text">{_esc(text)}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Header hero + KPI cards
# ---------------------------------------------------------------------------
def _hero_html() -> str:
    return (
        '<div class="hero">'
        '<div class="hero-copy">'
        "<h1>IPL Cricket Analytics</h1>"
        "<p>A Comprehensive Analysis of IPL (2008 – 2024)</p>"
        "</div>"
        '<div class="hero-art">'
        f'<img class="hero-art-img" src="{overview_hero_data_uri()}" '
        'alt="" aria-hidden="true">'
        "</div>"
        "</div>"
    )


def _kpi_card(
    key: str,
    label: str,
    value: str,
    icon_html: str,
    icon_class: str = "",
    note: str | None = None,
) -> str:
    note_html = f'<span class="kpi-note">{_esc(note)}</span>' if note else ""
    icon_cls = f"kpi-icon {icon_class}".strip()
    if note_html:
        value_html = (
            '<div class="kpi-value-row">'
            f'<span class="kpi-value">{_esc(value)}</span>{note_html}</div>'
        )
    else:
        value_html = f'<div class="kpi-value">{_esc(value)}</div>'
    return (
        f'<div class="kpi-card" data-testid="kpi-{key}">'
        f'<div class="{icon_cls}">{icon_html}</div>'
        '<div class="kpi-body">'
        f'<div class="kpi-label">{_esc(label)}</div>{value_html}'
        "</div></div>"
    )


def _kpis_html(
    kpis: dict[str, int],
    seasons_note: str | None,
) -> str:
    cards = [
        _kpi_card(
            "matches",
            "Total Matches",
            f"{kpis['total_matches']:,}",
            svg_icon("calendar"),
        ),
        _kpi_card(
            "runs",
            "Total Runs",
            f"{kpis['total_runs']:,}",
            svg_icon("bat"),
        ),
        _kpi_card(
            "fours",
            "Fours",
            f"{kpis['fours']:,}",
            '<span class="num-badge num-badge-4">4</span>',
        ),
        _kpi_card(
            "sixes",
            "Sixes",
            f"{kpis['sixes']:,}",
            '<span class="num-badge num-badge-6">6</span>',
        ),
        _kpi_card(
            "wickets",
            "Wickets",
            f"{kpis['wickets']:,}",
            svg_icon("stumps"),
        ),
        _kpi_card(
            "seasons",
            "Seasons",
            f"{kpis['seasons']:,}",
            svg_icon("trophy"),
            icon_class="kpi-icon-gold",
            note=seasons_note,
        ),
    ]
    return f'<div class="kpi-row">{"".join(cards)}</div>'


def _seasons_note(filtered_matches: pd.DataFrame) -> str | None:
    if filtered_matches.empty:
        return None
    years = sorted(int(y) for y in filtered_matches["season"].unique())
    if len(years) == 1:
        return f"({years[0]})"
    return f"({years[0]} – {years[-1]})"


# ---------------------------------------------------------------------------
# Team Performance (logo bar chart built with HTML/CSS for crisp logos)
# ---------------------------------------------------------------------------
def _team_bar_axis(max_wins: int) -> tuple[int, int, list[int]]:
    if max_wins <= 20:
        step = 5
    elif max_wins <= 50:
        step = 10
    elif max_wins <= 100:
        step = 20
    else:
        step = 25
    upper = max(step * 2, int(math.ceil(max_wins / step) * step))
    ticks = list(range(0, upper + 1, step))
    return step, upper, ticks


def _team_performance_html(table: pd.DataFrame) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "team",
                "No team data",
                "No team performances match the selected filters.",
            )
            + "</div>"
        )

    _, upper, ticks = _team_bar_axis(int(table["wins"].max()))
    labels: list[str] = []
    bars: list[str] = []
    for position, (_, row) in enumerate(table.iterrows()):
        team = str(row["team"])
        wins = int(row["wins"])
        width = max(0.0, min(100.0, wins / upper * 100.0)) if upper else 0.0
        top_class = " top" if position == 0 else ""
        labels.append(
            f'<div class="tf-row" data-team="{_esc(team)}">'
            f"{team_badge_html(team, 'sm')}"
            f'<span class="tf-code">{_esc(team_short_name(team))}</span></div>'
        )
        bars.append(
            f'<div class="tf-bar-row" data-team="{_esc(team)}" '
            f'data-wins="{wins}">'
            f'<div class="tf-bar{top_class}" style="width:{width:.2f}%">'
            f'<span class="tf-value">{wins:,}</span></div></div>'
        )

    grid = "".join(
        f'<div class="tf-gridline" style="left:{tick / upper * 100:.2f}%">'
        f"<span>{tick}</span></div>"
        for tick in ticks
    )
    return (
        '<div class="card-body">'
        '<div class="tf-wrap" data-testid="team-performance">'
        f'<div class="tf-labels">{"".join(labels)}</div>'
        '<div class="tf-plot">'
        f'<div class="tf-grid">{grid}</div>'
        f'<div class="tf-bars">{"".join(bars)}</div>'
        '<div class="tf-axis-title">Matches Won</div>'
        "</div>"
        "</div>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Champions
# ---------------------------------------------------------------------------
def _champions_html(table: pd.DataFrame) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(
                "trophy",
                "No titles found",
                "No IPL champions match the selected season/team filters.",
            )
            + "</div>"
        )

    rows: list[str] = []
    for _, row in table.iterrows():
        team = str(row["team"])
        titles = int(row["titles"])
        seasons_label = str(row.get("seasons_label", ""))
        trophies = "".join(trophy_icon() for _ in range(min(titles, 5)))
        rows.append(
            f'<div class="champ-row" data-testid="champion-row" '
            f'data-team="{_esc(team)}" data-titles="{titles}" '
            f'title="{_esc(team)} – {titles} title(s): {_esc(seasons_label)}">'
            f'<div class="champ-logo">{team_badge_html(team, "sm")}</div>'
            f'<div class="champ-code">{_esc(team_short_name(team))}</div>'
            f'<div class="champ-titles">{titles}</div>'
            f'<div class="champ-trophies">{trophies}</div>'
            "</div>"
        )
    return (
        '<div class="card-body">'
        f'<div class="champ-list">{"".join(rows)}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Player leaderboards
# ---------------------------------------------------------------------------
def _player_leaderboard_html(
    table: pd.DataFrame,
    name_column: str,
    value_column: str,
    value_label: str,
    empty_icon: str,
    empty_title: str,
    empty_text: str,
) -> str:
    if table.empty:
        return (
            '<div class="card-body">'
            + _empty_html(empty_icon, empty_title, empty_text)
            + "</div>"
        )

    top_player = str(table.iloc[0][name_column])
    rows = [
        '<div class="pt-row head">'
        '<span class="pt-rank">#</span>'
        '<span class="pt-name">Player</span>'
        f'<span class="pt-value">{_esc(value_label)}</span>'
        "</div>"
    ]
    for position, (_, row) in enumerate(table.iterrows()):
        player = str(row[name_column])
        value = int(row[value_column])
        active = " active" if position == 0 else ""
        rows.append(
            f'<div class="pt-row{active}" data-testid="player-row" '
            f'data-player="{_esc(player)}" data-value="{value}">'
            f'<span class="pt-rank">{position + 1}</span>'
            f'<span class="pt-name">{_esc(display_player_name(player))}</span>'
            f'<span class="pt-value">{value:,}</span>'
            "</div>"
        )

    return (
        '<div class="card-body">'
        '<div class="player-layout">'
        f'<div class="player-portrait">{player_badge_html(top_player, "md")}</div>'
        f'<div class="player-table">{"".join(rows)}</div>'
        "</div>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Venue card
# ---------------------------------------------------------------------------
def _venue_initials(venue: str) -> str:
    words = re.findall(r"[A-Za-z]+", venue)
    if not words:
        return "VS"
    if len(words) == 1:
        return words[0][:2].upper()
    return (words[0][0] + words[1][0]).upper()


def _venue_html(card: dict | None) -> str:
    if card is None:
        return (
            '<div class="card-body">'
            + _empty_html(
                "venue",
                "No venue data",
                "No matches were played at a venue matching the selected filters.",
            )
            + "</div>"
        )

    venue = str(card["venue"])
    initials = _venue_initials(venue)
    matches = int(card["matches"])
    avg_first = card.get("avg_first_innings")
    chase_pct = card.get("chasing_win_pct")
    avg_first_text = f"{avg_first:.1f}" if avg_first is not None else "—"
    chase_text = f"{chase_pct:.1f}%" if chase_pct is not None else "—"

    return (
        '<div class="card-body">'
        '<div class="venue-wrap" data-testid="venue-card" '
        f'data-venue="{_esc(venue)}" data-matches="{matches}">'
        '<div class="venue-photo">'
        f'<div class="venue-badge {_init_class(venue)}">{_esc(initials)}</div>'
        '<div class="venue-caption">'
        f'{svg_icon("location")}<span>{_esc(venue)}</span>'
        "</div>"
        "</div>"
        '<div class="venue-stats">'
        '<div class="venue-stat" data-stat="matches">'
        '<span class="vs-label">Matches</span>'
        f'<span class="vs-value">{matches:,}</span>'
        "</div>"
        '<div class="venue-stat" data-stat="avg-first">'
        '<span class="vs-label">Avg. 1st Inns</span>'
        f'<span class="vs-value">{_esc(avg_first_text)}</span>'
        "</div>"
        '<div class="venue-stat" data-stat="chasing-win">'
        '<span class="vs-label">Chasing Win%</span>'
        f'<span class="vs-value">{_esc(chase_text)}</span>'
        "</div>"
        "</div>"
        "</div>"
        "</div>"
    )


# ---------------------------------------------------------------------------
# Donut legend
# ---------------------------------------------------------------------------
def _donut_legend_html(summary: dict, excluded: int) -> str:
    chasing_pct = summary.get("chasing_pct")
    first_pct = summary.get("batting_first_pct")
    chasing_text = f"({chasing_pct:.1f}%)" if chasing_pct is not None else "(—)"
    first_text = f"({first_pct:.1f}%)" if first_pct is not None else "(—)"
    if excluded > 0:
        noun = "match" if excluded == 1 else "matches"
        note = f"Excludes {excluded:,} tied / no-result {noun}"
    else:
        note = "All filtered matches counted"

    return (
        '<div class="donut-legend" data-testid="donut-legend">'
        '<div class="legend-item">'
        f'<span class="legend-swatch" style="background:{charts.DONUT_CHASING}"></span>'
        '<div class="legend-text">'
        f'<strong>Chasing</strong><span data-testid="chasing-pct">{_esc(chasing_text)}</span>'
        "</div></div>"
        '<div class="legend-item">'
        f'<span class="legend-swatch" style="background:{charts.DONUT_BATTING_FIRST}"></span>'
        '<div class="legend-text">'
        f'<strong>Batting First</strong><span data-testid="batting-first-pct">{_esc(first_text)}</span>'
        "</div></div>"
        f'<div class="donut-note">{_esc(note)}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Bottom strip: current IPL teams
# ---------------------------------------------------------------------------
def _teams_strip_html() -> str:
    rows = {row["team"]: row for row in metrics.current_teams_strip()}
    ordered = [team for team in DISPLAY_TEAM_ORDER if team in rows]
    ordered += [team for team in rows if team not in ordered]

    cells: list[str] = []
    for team in ordered:
        cells.append(
            f'<div class="strip-team" data-testid="strip-team" data-team="{_esc(team)}">'
            f'<div class="strip-logo">{team_badge_html(team, "md")}</div>'
            '<div class="strip-text">'
            f'<span class="strip-short">{_esc(team_short_name(team))}</span>'
            f'<span class="strip-full">{_esc(team)}</span>'
            "</div></div>"
        )

    return (
        '<div class="teams-strip" data-testid="teams-strip">'
        '<div class="teams-strip-title">'
        "<strong>IPL Teams</strong><span>(Current)</span>"
        "</div>"
        f'<div class="teams-strip-list">{"".join(cells)}</div>'
        "</div>"
    )


# ---------------------------------------------------------------------------
# Cached page data
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _overview_bundle(
    season: int | None,
    team: str | None,
    venue: str | None,
) -> dict[str, Any]:
    matches, deliveries = load_dashboard_data()
    filtered_matches = metrics.filter_matches(
        matches, season=season, team=team, venue=venue
    )
    season_fig, _season_data = charts.season_trend_chart(
        matches,
        season=season,
        team=team,
        venue=venue,
        height=258,
    )
    donut_fig, donut_summary = charts.batting_order_donut(
        matches,
        season=season,
        team=team,
        venue=venue,
        height=236,
    )
    return {
        "kpis": metrics.compute_kpis(
            matches, deliveries, season=season, team=team, venue=venue
        ),
        "kpis_note": _seasons_note(filtered_matches),
        "filtered_count": len(filtered_matches),
        "top_teams": metrics.top_teams_by_wins(
            matches,
            n=5,
            season=season,
            team=team,
            venue=venue,
        ),
        "season_fig": season_fig,
        "champions": metrics.champions_table(
            matches, season=season, team=team
        ),
        "scorers": metrics.top_run_scorers(
            deliveries,
            matches,
            n=5,
            season=season,
            team=team,
            venue=venue,
        ),
        "bowlers": metrics.top_wicket_takers(
            deliveries,
            matches,
            n=5,
            season=season,
            team=team,
            venue=venue,
        ),
        "venue_info": metrics.venue_card(
            matches, season=season, team=team, venue=venue
        ),
        "donut_fig": donut_fig,
        "donut_summary": donut_summary,
    }


# ---------------------------------------------------------------------------
# Page entry point
# ---------------------------------------------------------------------------
def render_overview(matches: pd.DataFrame, deliveries: pd.DataFrame) -> None:
    options = metrics.filter_options(matches)
    season_options = ["All"] + [str(s) for s in sorted(options["seasons"], reverse=True)]
    team_options = ["All"] + list(options["teams"])
    venue_options = ["All"] + list(options["venues"])

    with st.container(key="overview_root"):
        left_col, filter_col = st.columns([7.3, 1.0], gap="small")

        # Render the filter widgets first so the rest of the page can use their
        # values. Streamlit keeps them in the right-hand column by layout order.
        with filter_col:
            with st.container(key="filter_panel"):
                season_choice = st.selectbox(
                    "Season",
                    season_options,
                    key="filter_season",
                )
                team_choice = st.selectbox(
                    "Team",
                    team_options,
                    key="filter_team",
                )
                venue_choice = st.selectbox(
                    "Venue",
                    venue_options,
                    key="filter_venue",
                )

        season = None if season_choice == "All" else int(season_choice)
        team = None if team_choice == "All" else str(team_choice)
        venue = None if venue_choice == "All" else str(venue_choice)

        bundle = _overview_bundle(season, team, venue)
        kpis = bundle["kpis"]
        qualifier = _season_qualifier(season)

        with left_col:
            with st.container(key="top_left"):
                st.markdown(_hero_html(), unsafe_allow_html=True)
                st.markdown(
                    _kpis_html(kpis, bundle["kpis_note"]),
                    unsafe_allow_html=True,
                )

        # ------------------------------------------------------------- Row 2
        team_col, season_col, champions_col = st.columns(
            [1.29, 1.58, 1.0], gap="small"
        )

        with team_col:
            with st.container(key="card_team"):
                top_teams = bundle["top_teams"]
                st.markdown(
                    _card_head("Team Performance", qualifier, meta=None)
                    + _team_performance_html(top_teams),
                    unsafe_allow_html=True,
                )

        with season_col:
            with st.container(key="card_season"):
                season_fig = bundle["season_fig"]
                st.markdown(
                    _card_head("Matches by Season", None, meta=None),
                    unsafe_allow_html=True,
                )
                if season_fig is None:
                    st.markdown(
                        '<div class="card-body">'
                        + _empty_html(
                            "calendar",
                            "No season data",
                            "No matches match the selected filters.",
                        )
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.plotly_chart(
                        season_fig,
                        width="stretch",
                        theme=None,
                        config=charts.PLOTLY_CONFIG,
                        key="season_chart",
                    )

        with champions_col:
            with st.container(key="card_champions"):
                champions = bundle["champions"]
                st.markdown(
                    _card_head("IPL Champions", None, meta="Titles")
                    + _champions_html(champions),
                    unsafe_allow_html=True,
                )

        # ------------------------------------------------------------- Row 3
        runs_col, wickets_col, venue_col, donut_col = st.columns(
            [1.22, 1.225, 1.06, 1.0], gap="small"
        )

        with runs_col:
            with st.container(key="card_runs"):
                scorers = bundle["scorers"]
                st.markdown(
                    _card_head("Top Run Scorers", qualifier)
                    + _player_leaderboard_html(
                        scorers,
                        name_column="batter",
                        value_column="runs",
                        value_label="Runs",
                        empty_icon="bat",
                        empty_title="No batting data",
                        empty_text="No batter totals match the selected filters.",
                    ),
                    unsafe_allow_html=True,
                )

        with wickets_col:
            with st.container(key="card_wickets"):
                bowlers = bundle["bowlers"]
                st.markdown(
                    _card_head("Top Wicket Takers", qualifier)
                    + _player_leaderboard_html(
                        bowlers,
                        name_column="bowler",
                        value_column="wickets",
                        value_label="Wickets",
                        empty_icon="ball",
                        empty_title="No bowling data",
                        empty_text="No bowler wickets match the selected filters.",
                    ),
                    unsafe_allow_html=True,
                )

        with venue_col:
            with st.container(key="card_venue"):
                venue_info = bundle["venue_info"]
                venue_meta = (
                    "Most used"
                    if venue_info is not None and venue_info.get("is_fallback")
                    else None
                )
                st.markdown(
                    _card_head("Venue Insights", None, meta=venue_meta)
                    + _venue_html(venue_info),
                    unsafe_allow_html=True,
                )

        with donut_col:
            with st.container(key="card_donut"):
                donut_fig = bundle["donut_fig"]
                donut_summary = bundle["donut_summary"]
                st.markdown(
                    _card_head("Match Wins by Batting Order", None),
                    unsafe_allow_html=True,
                )
                if donut_fig is None:
                    st.markdown(
                        '<div class="card-body">'
                        + _empty_html(
                            "stumps",
                            "No decided matches",
                            "No batting-order wins match the selected filters.",
                        )
                        + "</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    donut_left, donut_right = st.columns(
                        [1.42, 1.0], gap="small"
                    )
                    with donut_left:
                        st.plotly_chart(
                            donut_fig,
                            width="stretch",
                            theme=None,
                            config=charts.PLOTLY_CONFIG,
                            key="donut_chart",
                        )
                    with donut_right:
                        excluded = bundle["filtered_count"] - int(
                            donut_summary["total_wins"]
                        )
                        st.markdown(
                            _donut_legend_html(donut_summary, excluded),
                            unsafe_allow_html=True,
                        )

        # ------------------------------------------------------------- Row 4
        st.markdown(_teams_strip_html(), unsafe_allow_html=True)
