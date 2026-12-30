"""IPL Cricket Analytics dashboard — Streamlit entry point.

Implements the Overview, Team Analysis, Player Analysis, Venue Insights and
Win Predictor pages. A single custom sidebar (rendered outside Streamlit's
collapsible sidebar so it is always visible) handles navigation (``views/`` is
not Streamlit's auto-pages folder).
"""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from src.assets import ipl_logo_data_uri, sidebar_stadium_data_uri
from src.data_prep import load_dashboard_data
from src.icons import svg_icon
from views.overview import render_overview
from views.players import render_players
from views.team import render_team
from views.venues import render_venues
from views.win_predictor import render_win_predictor

DASHBOARD_ROOT = Path(__file__).resolve().parent
STYLE_PATH = DASHBOARD_ROOT / "src" / "style.css"

NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("overview", "Overview", "overview"),
    ("team", "Team Analysis", "team"),
    ("players", "Player Analysis", "player"),
    ("venues", "Venue Insights", "venue"),
    ("win_predictor", "Win Predictor", "predictor"),
)

def _inject_css(extra_html: str = "") -> None:
    css = STYLE_PATH.read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>{extra_html}", unsafe_allow_html=True)


def _active_view() -> str:
    raw = st.query_params.get("view", "overview")
    if isinstance(raw, list):
        raw = raw[0] if raw else "overview"
    value = str(raw or "overview").strip().lower()
    valid = {item[0] for item in NAV_ITEMS}
    return value if value in valid else "overview"


_NAV_SCRIPT = """
<script>
(function () {
  var win = window.parent;
  var doc = win.document;
  function trigger(key) {
    var btn = doc.querySelector('.st-key-nav_switch_' + key + ' button');
    if (btn) { btn.click(); return true; }
    return false;
  }
  function currentLocationView() {
    try {
      var value = new URLSearchParams(win.location.search).get('view') || 'overview';
      value = value.toLowerCase();
      var valid = ['overview', 'team', 'players', 'venues', 'win_predictor'];
      return valid.indexOf(value) >= 0 ? value : 'overview';
    } catch (e) { return 'overview'; }
  }
  function syncFromLocation() {
    var view = currentLocationView();
    var activeEl = doc.querySelector('.nav-item.active');
    var active = activeEl ? activeEl.getAttribute('data-nav') : null;
    if (view !== active) trigger(view);
  }
  if (win.__iplNavCleanup) {
    try { win.__iplNavCleanup(); } catch (e) {}
  }
  var clickHandler = function (ev) {
    var link = ev.target && ev.target.closest ? ev.target.closest('.nav-item') : null;
    if (!link) return;
    if (ev.defaultPrevented || ev.button !== 0 || ev.metaKey || ev.ctrlKey || ev.shiftKey || ev.altKey) return;
    var key = link.getAttribute('data-nav');
    if (!key) return;
    ev.preventDefault();
    if (!trigger(key)) win.location.href = link.href;
  };
  var popHandler = function () {
    win.setTimeout(syncFromLocation, 0);
  };
  doc.addEventListener('click', clickHandler, true);
  win.addEventListener('popstate', popHandler);
  win.__iplNavCleanup = function () {
    doc.removeEventListener('click', clickHandler, true);
    win.removeEventListener('popstate', popHandler);
  };
})();
</script>
"""


_NAV_BRIDGE_HIDE_CSS = (
    "<style>"
    ".st-key-nav_bridge,.st-key-nav_script,"
    "[data-testid='stLayoutWrapper']:has(.st-key-nav_bridge),"
    "[data-testid='stLayoutWrapper']:has(.st-key-nav_script)"
    "{display:none!important;}"
    "</style>"
)


def _render_nav_bridge() -> None:
    """Hidden native buttons that let the custom sidebar rerun in-session."""
    with st.container(key="nav_bridge"):
        # Hide the bridge immediately, before the main stylesheet arrives.
        st.markdown(_NAV_BRIDGE_HIDE_CSS, unsafe_allow_html=True)
        for key, label, _icon_name in NAV_ITEMS:
            if st.button(label, key=f"nav_switch_{key}"):
                st.query_params["view"] = key


def _inject_nav_script() -> None:
    with st.container(key="nav_script"):
        st.iframe(_NAV_SCRIPT, height=1)


def _sidebar_html(active: str) -> str:
    links: list[str] = []
    for key, label, icon_name in NAV_ITEMS:
        active_class = " active" if key == active else ""
        aria = ' aria-current="page"' if key == active else ""
        links.append(
            f'<a class="nav-item{active_class}" href="?view={key}" '
            f'target="_self" data-nav="{key}"{aria}>'
            f"{svg_icon(icon_name)}<span>{html.escape(label)}</span></a>"
        )

    logo_uri = ipl_logo_data_uri()
    stadium_uri = sidebar_stadium_data_uri()
    sidebar_html = (
        f'<div class="sidebar-shell" style="--sidebar-bg: url(\'{stadium_uri}\')">'
        '<div class="sidebar-brand">'
        f'<div class="brand-logo"><img src="{logo_uri}" alt="IPL logo"></div>'
        '<div class="brand-text">'
        '<span class="brand-name">IPL</span>'
        '<span class="brand-sub">Cricket Analytics</span>'
        "</div></div>"
        f'<nav class="sidebar-nav" aria-label="Primary">{"".join(links)}</nav>'
        '<div class="sidebar-bottom">'
        '<div class="sidebar-footer">'
        f'<span class="footer-logo"><img src="{logo_uri}" alt=""></span>'
        '<div class="footer-text">'
        "<strong>Built with Streamlit</strong>"
        "<span>Real IPL data · 2008 – 2024</span>"
        "</div></div></div></div>"
    )
    return sidebar_html


def main() -> None:
    st.set_page_config(
        page_title="IPL Cricket Analytics",
        page_icon="🏏",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _render_nav_bridge()
    _inject_nav_script()
    active = _active_view()
    # The sidebar travels with the CSS injection: a single zero-height markdown
    # host keeps the page grid free of extra gaps, while the fixed panel itself
    # is always visible (never subject to Streamlit sidebar collapse).
    _inject_css(_sidebar_html(active))

    matches, deliveries = load_dashboard_data()
    if active == "overview":
        render_overview(matches, deliveries)
    elif active == "team":
        render_team(matches, deliveries)
    elif active == "players":
        render_players(matches, deliveries)
    elif active == "win_predictor":
        render_win_predictor(matches, deliveries)
    else:
        render_venues(matches, deliveries)


main()
