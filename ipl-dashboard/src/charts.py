"""Plotly figures for the IPL Cricket Analytics dashboard.

All figures use transparent backgrounds so they sit cleanly inside the white
rounded cards defined in ``src/style.css``. Numbers come exclusively from
``src.metrics`` – nothing is hard-coded.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import metrics

FONT_FAMILY = "Segoe UI, Inter, Arial, sans-serif"
BLUE = "#2F80ED"
NAVY = "#14315F"
TEXT_MUTED = "#586A84"
GRID = "#E6EDF7"
AXIS_LINE = "#D5DFEE"

DONUT_CHASING = "#1C5FC4"
DONUT_BATTING_FIRST = "#56B6F5"
DONUT_DARK = "#173E7C"
DONUT_LIGHT = "#7CC4F8"

PLOTLY_CONFIG: dict[str, Any] = {
    "displayModeBar": False,
    "responsive": True,
    "scrollZoom": False,
}


def _step_for_matches(max_matches: float) -> tuple[int, int, list[int]]:
    if max_matches <= 10:
        step = 2
    elif max_matches <= 25:
        step = 5
    elif max_matches <= 50:
        step = 10
    else:
        step = 20
    upper = max(step * 2, int(math.ceil(max_matches * 1.22 / step) * step))
    ticks = list(range(0, upper + 1, step))
    return step, upper, ticks


def _nice_step(raw: float) -> float:
    if raw <= 0:
        return 10.0
    magnitude = 10 ** math.floor(math.log10(raw))
    for candidate in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw <= candidate * magnitude:
            return candidate * magnitude
    return 10.0 * magnitude


def _runs_axis(values: pd.Series) -> tuple[float, float, list[float]]:
    clean = values.dropna().astype(float)
    if clean.empty:
        return 0.0, 100.0, [0.0, 25.0, 50.0, 75.0, 100.0]
    low_val, high_val = float(clean.min()), float(clean.max())
    span = max(high_val - low_val, 24.0)
    step = _nice_step(span * 1.4 / 4.0)
    low = math.floor((low_val - span * 0.18) / step) * step
    high = math.ceil((high_val + span * 0.18) / step) * step
    if high <= low:
        high = low + step * 4
    ticks: list[float] = []
    value = low
    while value <= high + step / 10:
        ticks.append(round(value, 2))
        value += step
    return float(low), float(high), ticks


def season_trend_chart(
    matches: pd.DataFrame,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
    height: int = 252,
) -> tuple[go.Figure | None, pd.DataFrame]:
    """Grouped bars (matches) + line (average total runs) by season."""
    data = metrics.season_summary(
        matches, season=season, team=team, venue=venue
    )
    if data.empty:
        return None, data

    data = data.sort_values("season").reset_index(drop=True)
    x_values = data["season"].astype(str).tolist()
    matches_values = data["matches"].astype(int).tolist()
    avg_values = data["avg_total_runs"].astype(float)

    _, left_max, left_ticks = _step_for_matches(float(max(matches_values)))
    right_min, right_max, right_ticks = _runs_axis(avg_values)

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=x_values,
            y=matches_values,
            name="Matches",
            marker=dict(color=BLUE, line=dict(width=0)),
            width=0.58,
            hovertemplate="<b>%{x}</b><br>Matches: %{y:,}<extra></extra>",
            cliponaxis=False,
        ),
        secondary_y=False,
    )

    line_values = [None if pd.isna(v) else float(v) for v in avg_values]
    if any(v is not None for v in line_values):
        fig.add_trace(
            go.Scatter(
                x=x_values,
                y=line_values,
                name="Avg. Total Runs",
                mode="lines+markers",
                connectgaps=False,
                line=dict(color=NAVY, width=2.6, shape="linear"),
                marker=dict(
                    size=6.5,
                    color=NAVY,
                    line=dict(color="#FFFFFF", width=1.6),
                ),
                hovertemplate="<b>%{x}</b><br>Avg. Total Runs: %{y:.1f}<extra></extra>",
            ),
            secondary_y=True,
        )

    # Keep a single-season chart nicely centred instead of hugging one edge.
    if len(x_values) == 1:
        fig.update_xaxes(range=[-0.65, 0.65])
    else:
        fig.update_xaxes(range=[-0.55, len(x_values) - 0.45])

    fig.update_layout(
        height=height,
        margin=dict(l=46, r=48, t=30, b=38),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.025,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, size=11, color="#22324C"),
            itemsizing="constant",
            itemwidth=34,
            traceorder="normal",
        ),
        hovermode="x unified",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#D5DFEE",
            font=dict(family=FONT_FAMILY, size=11, color="#12233F"),
        ),
        bargap=0.38,
    )

    axis_common = dict(
        showline=True,
        linecolor=AXIS_LINE,
        linewidth=1,
        zeroline=False,
        showgrid=False,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        title_font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        automargin=False,
    )

    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=x_values,
        tickangle=-42,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        showline=True,
        linecolor=AXIS_LINE,
        linewidth=1,
        showgrid=False,
        zeroline=False,
        ticks="",
        fixedrange=True,
    )

    fig.update_yaxes(
        secondary_y=False,
        range=[0, left_max],
        tickvals=left_ticks,
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        showline=False,
        zeroline=False,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        title_text="Matches",
        title_font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        title_standoff=6,
        fixedrange=True,
        **{k: v for k, v in {}.items()},
    )

    fig.update_yaxes(
        secondary_y=True,
        range=[right_min, right_max],
        tickvals=right_ticks,
        showgrid=False,
        showline=False,
        zeroline=False,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        title_text="Avg. Total Runs",
        title_font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        title_standoff=8,
        fixedrange=True,
    )

    return fig, data


def _wins_axis(max_wins: int) -> tuple[int, list[int]]:
    if max_wins <= 4:
        step = 1
    elif max_wins <= 12:
        step = 2
    elif max_wins <= 25:
        step = 5
    else:
        step = 10
    upper = max(step * 2, int(math.ceil(max_wins * 1.10 / step) * step))
    return upper, list(range(0, upper + 1, step))


def _safe_float(value: Any) -> float:
    if value is None or pd.isna(value):
        return 0.0
    return float(value)


def team_season_chart(
    matches: pd.DataFrame,
    team: str,
    season: int | None = None,
    height: int = 252,
) -> tuple[go.Figure | None, pd.DataFrame]:
    """Wins (bars) and win % (line) by season for one team."""
    data = metrics.team_season_summary(matches, team, season=season)
    if data.empty:
        return None, data

    data = data.sort_values("season").reset_index(drop=True)
    x_values = data["season"].astype(str).tolist()
    wins_values = data["wins"].astype(int).tolist()
    win_pct_values = data["win_pct"].astype(float).round(2).tolist()
    bar_custom = list(
        zip(
            data["played"].astype(int).tolist(),
            data["losses"].astype(int).tolist(),
            data["no_result"].astype(int).tolist(),
            data["win_pct"].astype(float).round(1).tolist(),
        )
    )
    line_custom = list(
        zip(data["wins"].astype(int).tolist(), data["played"].astype(int).tolist())
    )
    upper, wins_ticks = _wins_axis(max(wins_values))
    # A single-season bar should stay slim instead of filling the plot.
    bar_width = 0.22 if len(x_values) == 1 else 0.56

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=x_values,
            y=wins_values,
            name="Wins",
            marker=dict(color=BLUE, line=dict(width=0)),
            width=bar_width,
            customdata=bar_custom,
            hovertemplate=(
                "<b>%{x}</b><br>Wins: %{y} of %{customdata[0]} played"
                "<br>Win %: %{customdata[3]:.1f}%<extra></extra>"
            ),
            cliponaxis=False,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=win_pct_values,
            name="Win %",
            mode="lines+markers",
            line=dict(color=NAVY, width=2.4, shape="linear"),
            marker=dict(
                size=6.0,
                color=NAVY,
                line=dict(color="#FFFFFF", width=1.5),
            ),
            customdata=line_custom,
            hovertemplate=(
                "<b>%{x}</b><br>Win %: %{y:.1f}%"
                "<br>Wins: %{customdata[0]} of %{customdata[1]}<extra></extra>"
            ),
        ),
        secondary_y=True,
    )

    if len(x_values) == 1:
        fig.update_xaxes(range=[-0.65, 0.65])
    else:
        fig.update_xaxes(range=[-0.55, len(x_values) - 0.45])

    fig.update_layout(
        height=height,
        margin=dict(l=42, r=42, t=30, b=36),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, size=10.5, color="#22324C"),
            itemsizing="constant",
            itemwidth=30,
        ),
        hovermode="closest",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#D5DFEE",
            font=dict(family=FONT_FAMILY, size=11, color="#12233F"),
        ),
        bargap=0.36,
    )
    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=x_values,
        tickangle=-42,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        showline=True,
        linecolor=AXIS_LINE,
        linewidth=1,
        showgrid=False,
        zeroline=False,
        ticks="",
        fixedrange=True,
    )
    fig.update_yaxes(
        secondary_y=False,
        range=[0, upper],
        tickvals=wins_ticks,
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        showline=False,
        zeroline=False,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        title_text="Wins",
        title_font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        title_standoff=6,
        fixedrange=True,
    )
    fig.update_yaxes(
        secondary_y=True,
        range=[0, 100],
        tickvals=[0, 25, 50, 75, 100],
        ticksuffix="%",
        showgrid=False,
        showline=False,
        zeroline=False,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        title_text="Win %",
        title_font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        title_standoff=6,
        fixedrange=True,
    )
    return fig, data


def team_phase_chart(
    phase_data: pd.DataFrame,
    height: int = 148,
) -> go.Figure | None:
    """Grouped bars of runs scored vs conceded by phase (powerplay/middle/death)."""
    if phase_data.empty:
        return None

    labels = phase_data["phase"].astype(str).tolist()
    runs_for = phase_data["runs_for"].astype(int).tolist()
    runs_against = phase_data["runs_against"].astype(int).tolist()
    for_custom = [
        [
            _safe_float(run_rate),
            int(wickets_lost),
            f"{phase_label} ({overs_label})",
        ]
        for phase_label, overs_label, run_rate, wickets_lost in zip(
            phase_data["phase"],
            phase_data["overs_label"],
            phase_data["run_rate"],
            phase_data["wickets_lost"],
        )
    ]
    against_custom = [
        [
            _safe_float(economy),
            int(wickets_taken),
            f"{phase_label} ({overs_label})",
        ]
        for phase_label, overs_label, economy, wickets_taken in zip(
            phase_data["phase"],
            phase_data["overs_label"],
            phase_data["economy"],
            phase_data["wickets_taken"],
        )
    ]

    max_runs = max([*runs_for, *runs_against, 1])
    step = _nice_step(max_runs * 1.12 / 4.0)
    upper = math.ceil(max_runs * 1.12 / step) * step
    ticks = [round(step * i, 10) for i in range(int(round(upper / step)) + 1)]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=labels,
            y=runs_for,
            name="Runs Scored",
            marker=dict(color=BLUE, line=dict(width=0)),
            width=0.30,
            customdata=for_custom,
            hovertemplate=(
                "<b>%{customdata[2]}</b><br>Runs scored: %{y:,}"
                "<br>Run rate: %{customdata[0]:.2f}<extra></extra>"
            ),
            cliponaxis=False,
        )
    )
    fig.add_trace(
        go.Bar(
            x=labels,
            y=runs_against,
            name="Runs Conceded",
            marker=dict(color=NAVY, line=dict(width=0)),
            width=0.30,
            customdata=against_custom,
            hovertemplate=(
                "<b>%{customdata[2]}</b><br>Runs conceded: %{y:,}"
                "<br>Economy: %{customdata[0]:.2f}<extra></extra>"
            ),
            cliponaxis=False,
        )
    )

    fig.update_layout(
        height=height,
        margin=dict(l=42, r=8, t=26, b=26),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        barmode="group",
        bargap=0.38,
        bargroupgap=0.12,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, size=10, color="#22324C"),
            itemsizing="constant",
            itemwidth=32,
        ),
        hovermode="closest",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#D5DFEE",
            font=dict(family=FONT_FAMILY, size=11, color="#12233F"),
        ),
    )
    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=labels,
        tickfont=dict(family=FONT_FAMILY, size=10.5, color="#334A6B"),
        showline=True,
        linecolor=AXIS_LINE,
        linewidth=1,
        showgrid=False,
        zeroline=False,
        ticks="",
        fixedrange=True,
    )
    fig.update_yaxes(
        range=[0, upper],
        tickvals=ticks,
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        showline=False,
        zeroline=False,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        title_text="Runs",
        title_font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        title_standoff=5,
        fixedrange=True,
    )
    return fig


def player_season_chart(
    trend: pd.DataFrame,
    height: int = 262,
) -> go.Figure | None:
    """Bars of runs and a line of wickets per season for one player.

    ``trend`` is the frame returned by ``metrics.player_season_trend``.
    Empty inputs return ``None`` so callers can render an empty state.
    """
    if trend.empty:
        return None

    data = trend.sort_values("season").reset_index(drop=True)
    x_values = data["season"].astype(str).tolist()
    runs = data["runs"].astype(int).tolist()
    wickets = data["wickets"].astype(int).tolist()
    matches = data["matches"].astype(int).tolist()
    fours = data["fours"].astype(int).tolist()
    sixes = data["sixes"].astype(int).tolist()

    max_runs = max(runs)
    if max_runs <= 0:
        run_step = 1.0
        run_upper = 4.0
    else:
        run_step = max(1.0, _nice_step(max_runs * 1.10 / 5.0))
        run_upper = float(
            max(
                run_step * 2,
                math.ceil(max_runs * 1.08 / run_step) * run_step,
            )
        )
    run_ticks = [
        round(run_step * index, 10)
        for index in range(int(round(run_upper / run_step)) + 1)
    ]

    max_wickets = max(wickets)
    if max_wickets <= 4:
        wicket_step = 1
    elif max_wickets <= 12:
        wicket_step = 2
    elif max_wickets <= 25:
        wicket_step = 5
    else:
        wicket_step = 10
    wicket_upper = max(
        wicket_step * 2,
        int(math.ceil(max_wickets * 1.12 / wicket_step) * wicket_step),
    )
    wicket_ticks = list(range(0, wicket_upper + 1, wicket_step))

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    fig.add_trace(
        go.Bar(
            x=x_values,
            y=runs,
            name="Runs",
            marker=dict(color=BLUE, line=dict(width=0)),
            width=0.58,
            customdata=list(zip(matches, fours, sixes)),
            hovertemplate=(
                "<b>%{x}</b><br>Runs: %{y:,}"
                "<br>Matches: %{customdata[0]}"
                "<br>4s: %{customdata[1]} · 6s: %{customdata[2]}"
                "<extra></extra>"
            ),
            cliponaxis=False,
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=wickets,
            name="Wickets",
            mode="lines+markers",
            line=dict(color=NAVY, width=2.6, shape="linear"),
            marker=dict(
                size=6.5,
                color=NAVY,
                line=dict(color="#FFFFFF", width=1.6),
            ),
            hovertemplate="<b>%{x}</b><br>Wickets: %{y}<extra></extra>",
        ),
        secondary_y=True,
    )

    if len(x_values) == 1:
        fig.update_xaxes(range=[-0.65, 0.65])
    else:
        fig.update_xaxes(range=[-0.55, len(x_values) - 0.45])

    fig.update_layout(
        height=height,
        margin=dict(l=46, r=44, t=30, b=38),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.025,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(family=FONT_FAMILY, size=11, color="#22324C"),
            itemsizing="constant",
            itemwidth=34,
            traceorder="normal",
        ),
        hovermode="closest",
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#D5DFEE",
            font=dict(family=FONT_FAMILY, size=11, color="#12233F"),
        ),
        bargap=0.38,
    )

    fig.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=x_values,
        tickangle=-42,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        showline=True,
        linecolor=AXIS_LINE,
        linewidth=1,
        showgrid=False,
        zeroline=False,
        ticks="",
        fixedrange=True,
    )
    fig.update_yaxes(
        secondary_y=False,
        range=[0, run_upper],
        tickvals=run_ticks,
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        showline=False,
        zeroline=False,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        title_text="Runs",
        title_font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        title_standoff=6,
        fixedrange=True,
    )
    fig.update_yaxes(
        secondary_y=True,
        range=[0, wicket_upper],
        tickvals=wicket_ticks,
        showgrid=False,
        showline=False,
        zeroline=False,
        tickfont=dict(family=FONT_FAMILY, size=10, color=TEXT_MUTED),
        title_text="Wickets",
        title_font=dict(family=FONT_FAMILY, size=10.5, color=TEXT_MUTED),
        title_standoff=8,
        fixedrange=True,
    )

    return fig


def batting_order_donut(
    matches: pd.DataFrame,
    season: int | None = None,
    team: str | None = None,
    venue: str | None = None,
    height: int = 196,
) -> tuple[go.Figure | None, dict[str, Any]]:
    """Donut of match wins split by chasing vs batting first.

    Uses ``metrics.wins_by_batting_order`` so no-result matches and the 14
    tied super-over matches are excluded from both the slices and centre
    count. The caller renders the legend from the returned dictionary.
    """
    summary = metrics.wins_by_batting_order(
        matches, season=season, team=team, venue=venue
    )
    total = int(summary["total_wins"])
    if total == 0:
        return None, summary

    fig = go.Figure(
        go.Pie(
            labels=["Chasing", "Batting First"],
            values=[int(summary["chasing_wins"]), int(summary["batting_first_wins"])],
            hole=0.63,
            sort=False,
            direction="clockwise",
            rotation=90,
            marker=dict(
                colors=[DONUT_CHASING, DONUT_BATTING_FIRST],
                line=dict(color="#FFFFFF", width=2),
            ),
            textinfo="none",
            hovertemplate=(
                "<b>%{label}</b><br>%{value:,} wins "
                "(%{percent})<extra></extra>"
            ),
            showlegend=False,
            domain=dict(x=[0.04, 0.96], y=[0.03, 0.97]),
        )
    )

    fig.add_annotation(
        text=f"{total:,}",
        x=0.5,
        y=0.545,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(family=FONT_FAMILY, size=23, color="#0B1F3A"),
    )
    fig.add_annotation(
        text="Matches",
        x=0.5,
        y=0.43,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(family=FONT_FAMILY, size=11, color=TEXT_MUTED),
    )

    fig.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=0, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        font=dict(family=FONT_FAMILY),
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            bordercolor="#D5DFEE",
            font=dict(family=FONT_FAMILY, size=11, color="#12233F"),
        ),
        transition=dict(duration=250, easing="cubic-in-out"),
    )
    return fig, summary
