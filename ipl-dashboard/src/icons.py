"""Inline SVG icons used by the dashboard (no external icon assets)."""

from __future__ import annotations

_ICON_PATHS: dict[str, str] = {
    "overview": (
        '<rect x="3" y="3" width="7.5" height="7.5" rx="1.6"/>'
        '<rect x="13.5" y="3" width="7.5" height="7.5" rx="1.6"/>'
        '<rect x="3" y="13.5" width="7.5" height="7.5" rx="1.6"/>'
        '<rect x="13.5" y="13.5" width="7.5" height="7.5" rx="1.6"/>'
    ),
    "team": (
        '<path d="M7 3.5h10v4.2a5 5 0 0 1-10 0V3.5Z"/>'
        '<path d="M7 5.2H4.2a3 3 0 0 0 3 3.7M17 5.2h2.8a3 3 0 0 1-3 3.7"/>'
        '<path d="M12 12.7v4.1M8.4 20.5h7.2M9.3 16.8h5.4v3.7H9.3z"/>'
    ),
    "player": (
        '<circle cx="12" cy="7.3" r="3.6"/>'
        '<path d="M4.7 20.5c.5-3.7 3.4-6 7.3-6s6.8 2.3 7.3 6"/>'
    ),
    "venue": (
        '<path d="M12 21.2s7-5.8 7-11.4a7 7 0 1 0-14 0c0 5.6 7 11.4 7 11.4Z"/>'
        '<circle cx="12" cy="9.8" r="2.5"/>'
    ),
    "calendar": (
        '<rect x="3" y="4.5" width="18" height="16.5" rx="3"/>'
        '<path d="M8 2.5v4M16 2.5v4M3 9.5h18"/>'
    ),
    "bat": (
        '<g transform="rotate(42 12 12)">'
        '<rect x="10.1" y="8.4" width="3.8" height="11.2" rx="1.5"/>'
        '<path d="M11.3 8.4V3h1.4v5.4"/></g>'
        '<circle cx="18.8" cy="5.4" r="1.9"/>'
    ),
    "stumps": (
        '<path d="M6.5 4.8h11M7.5 8v11.5M12 8v11.5M16.5 8v11.5" '
        'stroke-width="2.1"/>'
    ),
    "trophy": (
        '<path d="M7.5 3.2h9v4.1a4.5 4.5 0 0 1-9 0V3.2Z"/>'
        '<path d="M7.5 4.9H4.9a3.1 3.1 0 0 0 2.9 4M16.5 4.9h2.6a3.1 3.1 0 0 1-2.9 4"/>'
        '<path d="M12 11.8v3.8M8.3 20.6h7.4M9.4 15.6h5.2v5H9.4z"/>'
    ),
    "location": (
        '<path d="M12 21.2s7-5.8 7-11.4a7 7 0 1 0-14 0c0 5.6 7 11.4 7 11.4Z"/>'
        '<circle cx="12" cy="9.8" r="2.5"/>'
    ),
    "chevron_right": '<path d="m9 5 7 7-7 7"/>',
    "arrow_right": '<path d="M4 12h16M14 6l6 6-6 6"/>',
    "ball": (
        '<circle cx="12" cy="12" r="8.5"/>'
        '<path d="M4.3 9.3c4.8 1 10.6 4.6 13.2 9.3M9.2 3.9c1 4.7 4.5 10.1 9 12.9"/>'
    ),
    "catch": (
        '<path d="M6.4 12.9 4.5 11a1.45 1.45 0 0 1 2.1-2l1.6 1.6"/>'
        '<path d="M8.2 10.6V6.1a1.5 1.5 0 0 1 3 0v3.3"/>'
        '<path d="M11.2 9.4V5.3a1.5 1.5 0 0 1 3 0v4.1"/>'
        '<path d="M14.2 9.4V7a1.45 1.45 0 0 1 2.9 0v5.6c0 3.5-2.3 5.9-5.8 5.9'
        '-2.5 0-4-.9-5.5-3.1l-1.9-3a1.4 1.4 0 0 1 2.3-1.6l1.4 1.7"/>'
        '<circle cx="18.8" cy="4.3" r="2.1"/>'
    ),
    "reset": (
        '<path d="M4 4v5h5M4.6 9A8 8 0 1 1 5 15.5"/>'
    ),
    "predictor": (
        '<circle cx="12" cy="12" r="8.4"/>'
        '<circle cx="12" cy="12" r="4.3"/>'
        '<path d="M12 12 18.4 5.6"/>'
        '<circle cx="12" cy="12" r="1.3"/>'
    ),
}


def svg_icon(name: str, css_class: str = "icon", extra_attrs: str = "") -> str:
    """Return an inline SVG icon string."""
    body = _ICON_PATHS.get(name, _ICON_PATHS["ball"])
    attrs = f' {extra_attrs}' if extra_attrs else ""
    return (
        f'<svg class="{css_class}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true"{attrs}>{body}</svg>'
    )


SIDEBAR_STADIUM_SVG = """
<svg class="sidebar-stadium" viewBox="0 0 236 230" preserveAspectRatio="xMidYMax slice" aria-hidden="true">
  <defs>
    <radialGradient id="stadiumGlow" cx="50%" cy="38%" r="65%">
      <stop offset="0%" stop-color="#58a6ff" stop-opacity="0.55"/>
      <stop offset="55%" stop-color="#1f6fe5" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#07162d" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="standGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#12386b"/>
      <stop offset="100%" stop-color="#081a35"/>
    </linearGradient>
    <linearGradient id="pitchGrad" x1="0" y1="0" x2="1" y2="1">
      <stop offset="0%" stop-color="#2a6b58"/>
      <stop offset="100%" stop-color="#143d33"/>
    </linearGradient>
  </defs>
  <rect width="236" height="230" fill="url(#stadiumGlow)"/>
  <g stroke="#9dc6ff" stroke-width="1.4" fill="#d7e9ff">
    <path d="M40 84V46M38 46h4M38 46v-8M42 46v-8" stroke-width="1.1" opacity=".8"/>
    <rect x="29" y="27" width="22" height="11" rx="2" opacity=".9"/>
    <path d="M196 74V40M194 40h4M194 40v-7M198 40v-7" stroke-width="1.1" opacity=".8"/>
    <rect x="185" y="22" width="22" height="10" rx="2" opacity=".9"/>
  </g>
  <g fill="#bfe0ff" opacity=".75">
    <circle cx="31" cy="30" r="1.1"/><circle cx="36" cy="30" r="1.1"/><circle cx="41" cy="30" r="1.1"/><circle cx="46" cy="30" r="1.1"/>
    <circle cx="31" cy="35" r="1.1"/><circle cx="36" cy="35" r="1.1"/><circle cx="41" cy="35" r="1.1"/><circle cx="46" cy="35" r="1.1"/>
    <circle cx="187" cy="25" r="1.1"/><circle cx="192" cy="25" r="1.1"/><circle cx="197" cy="25" r="1.1"/><circle cx="202" cy="25" r="1.1"/>
    <circle cx="187" cy="29" r="1.1"/><circle cx="192" cy="29" r="1.1"/><circle cx="197" cy="29" r="1.1"/><circle cx="202" cy="29" r="1.1"/>
  </g>
  <path d="M-10 136C36 108 92 96 118 96s82 12 128 40v94H-10Z" fill="url(#standGrad)"/>
  <path d="M-10 152C38 127 90 118 118 118s80 9 128 34v78H-10Z" fill="#0a2142"/>
  <g fill="#6fa8ff" opacity=".55">
    <circle cx="20" cy="135" r="1.2"/><circle cx="42" cy="126" r="1.2"/><circle cx="66" cy="120" r="1.2"/>
    <circle cx="92" cy="116" r="1.2"/><circle cx="118" cy="114" r="1.2"/><circle cx="144" cy="116" r="1.2"/>
    <circle cx="170" cy="120" r="1.2"/><circle cx="194" cy="126" r="1.2"/><circle cx="216" cy="135" r="1.2"/>
    <circle cx="30" cy="146" r="1.1"/><circle cx="56" cy="136" r="1.1"/><circle cx="82" cy="130" r="1.1"/>
    <circle cx="108" cy="127" r="1.1"/><circle cx="134" cy="127" r="1.1"/><circle cx="160" cy="130" r="1.1"/><circle cx="186" cy="136" r="1.1"/><circle cx="210" cy="146" r="1.1"/>
  </g>
  <ellipse cx="118" cy="192" rx="94" ry="35" fill="#1d5e4e"/>
  <ellipse cx="118" cy="193" rx="76" ry="26" fill="url(#pitchGrad)"/>
  <path d="M110 172h16l5 38h-26Z" fill="#d5c79a" opacity=".9"/>
  <path d="M118 169v8" stroke="#f4e7ba" stroke-width="2" stroke-linecap="round"/>
  <path d="M-10 207c36-16 78-25 128-25s92 9 128 25v33H-10Z" fill="#06142b"/>
  <g fill="#7fb5ff" opacity=".45">
    <circle cx="44" cy="205" r="1.3"/><circle cx="88" cy="196" r="1.3"/><circle cx="148" cy="196" r="1.3"/>
    <circle cx="194" cy="205" r="1.3"/><circle cx="68" cy="188" r="1"/><circle cx="170" cy="188" r="1"/>
  </g>
</svg>
"""


def trophy_icon(css_class: str = "trophy-icon") -> str:
    """Small filled gold trophy used in champion rows / KPI hints."""
    return (
        f'<svg class="{css_class}" viewBox="0 0 24 24" aria-hidden="true">'
        '<path d="M7 2.6h10v4.7c0 2.7-1.9 4.9-4.3 5.3v1.9h2.5v1.9h-2.5V19h2.8v2.4H8.5V19h2.8v-2.6H8.8v-1.9h2.5v-1.9C8.9 12.2 7 10 7 7.3V2.6Z" '
        'fill="#E9A61A"/>'
        '<path d="M7 4.6H4.3v1.7c0 1.6 1 2.9 2.7 3.2V4.6ZM17 4.6h2.7v1.7c0 1.6-1 2.9-2.7 3.2V4.6Z" fill="#F4BE4B"/>'
        '<path d="M8.2 3.5h7.6v1.2H8.2z" fill="#FFD978"/>'
        '<circle cx="12" cy="8" r="1.15" fill="#FFF0B8"/>'
        "</svg>"
    )


def hero_trophy_svg() -> str:
    """Decorative gold trophy for the hero banner (missing photo fallback)."""
    return (
        '<svg viewBox="0 0 120 150" aria-hidden="true">'
        "<defs>"
        '<linearGradient id="heroGold" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#FFE07A"/>'
        '<stop offset="42%" stop-color="#F6BE36"/>'
        '<stop offset="100%" stop-color="#C9870B"/>'
        "</linearGradient>"
        '<linearGradient id="heroGoldDark" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#E7A51C"/>'
        '<stop offset="100%" stop-color="#9E6406"/>'
        "</linearGradient>"
        '<radialGradient id="heroTrophyGlow" cx="50%" cy="40%" r="60%">'
        '<stop offset="0%" stop-color="#FFF4C2" stop-opacity="0.85"/>'
        '<stop offset="100%" stop-color="#FFE27A" stop-opacity="0"/>'
        "</radialGradient>"
        "</defs>"
        '<ellipse cx="60" cy="66" rx="58" ry="58" fill="url(#heroTrophyGlow)"/>'
        # handles
        '<path d="M34 31H17c0 19 8 31 22 36l2-11c-8-3-12-11-12-21h5V31Z" fill="url(#heroGoldDark)"/>'
        '<path d="M86 31h17c0 19-8 31-22 36l-2-11c8-3 12-11 12-21h-5V31Z" fill="url(#heroGoldDark)"/>'
        # cup body
        '<path d="M32 20h56v19c0 20-11 34-28 39-17-5-28-19-28-39V20Z" fill="url(#heroGold)"/>'
        '<path d="M42 20h10v33c0 10 3 17 8 22-14-4-18-18-18-35V20Z" fill="#FFF0B0" opacity=".55"/>'
        '<ellipse cx="60" cy="20" rx="28" ry="7" fill="#FFE58E"/>'
        # star
        '<path d="m60 35 4.3 8.7 9.6 1.4-7 6.8 1.7 9.6L60 57.1l-8.6 4.4 1.7-9.6-7-6.8 9.6-1.4L60 35Z" fill="#FFF6D0" opacity=".9"/>'
        # stem + base
        '<path d="M53 78h14v9H53z" fill="url(#heroGoldDark)"/>'
        '<path d="M43 87c0-4 5-7 17-7s17 3 17 7l-4 11H47l-4-11Z" fill="url(#heroGold)"/>'
        '<rect x="36" y="105" width="48" height="12" rx="3" fill="url(#heroGoldDark)"/>'
        '<rect x="41" y="99" width="38" height="9" rx="3" fill="url(#heroGold)"/>'
        '<rect x="39" y="117" width="42" height="8" rx="2" fill="#8E5905"/>'
        "</svg>"
    )


def hero_swoosh_svg() -> str:
    """Blue brush/stadium-light swooshes behind the hero player cards."""
    return (
        '<svg class="hero-swoosh" viewBox="0 0 820 184" preserveAspectRatio="xMidYMid slice" aria-hidden="true">'
        "<defs>"
        '<linearGradient id="heroBrushBlue" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#2F80ED" stop-opacity="0.0"/>'
        '<stop offset="45%" stop-color="#2F80ED" stop-opacity="0.28"/>'
        '<stop offset="100%" stop-color="#1B63D6" stop-opacity="0.5"/>'
        "</linearGradient>"
        '<linearGradient id="heroBrushDeep" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#0B3B8C" stop-opacity="0.0"/>'
        '<stop offset="100%" stop-color="#0B3B8C" stop-opacity="0.42"/>'
        "</linearGradient>"
        "</defs>"
        '<path d="M120 0c110 54 250 78 520 88v96H0V112C70 98 120 52 120 0Z" fill="url(#heroBrushBlue)"/>'
        '<path d="M300 0c80 50 180 82 360 96v88H180c-30-44 10-108 120-184Z" fill="url(#heroBrushDeep)"/>'
        '<path d="M460 84c104 12 220 4 360-22v122H360c22-42 52-86 100-100Z" fill="#FFFFFF" opacity=".34"/>'
        '<g stroke="#FFFFFF" stroke-linecap="round" opacity=".5">'
        '<path d="M610 34 760 4" stroke-width="7"/>'
        '<path d="M650 54 786 30" stroke-width="3.2"/>'
        '<path d="M690 70 804 56" stroke-width="2"/>'
        "</g>"
        '<g fill="#FFFFFF" opacity=".65">'
        '<circle cx="640" cy="112" r="2"/><circle cx="678" cy="124" r="1.6"/>'
        '<circle cx="720" cy="102" r="2.2"/><circle cx="760" cy="132" r="1.4"/>'
        '<circle cx="706" cy="148" r="1.8"/><circle cx="772" cy="94" r="1.6"/>'
        "</g>"
        "</svg>"
    )
