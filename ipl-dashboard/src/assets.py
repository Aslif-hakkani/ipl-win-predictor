"""Asset lookup helpers (team logos, player cards, initials fallbacks).

Only images already copied into ``ipl-dashboard/assets`` are ever referenced.
When a logo/photo is unavailable the caller gets a coloured initials badge.
"""

from __future__ import annotations

import base64
import re
from functools import lru_cache
from pathlib import Path

from .data_prep import DASHBOARD_ROOT, TEAM_SHORT_NAMES

ASSETS_DIR = DASHBOARD_ROOT / "assets"
PORTRAITS_DIR = ASSETS_DIR / "portraits"
TEAM_LOGOS_DIR = ASSETS_DIR / "teams"
TEAM_BANNERS_DIR = ASSETS_DIR / "team_banners"
PLAYER_CARDS_DIR = ASSETS_DIR / "players"
IPL_LOGO_PATH = ASSETS_DIR / "ipl_logo.png"
SIDEBAR_STADIUM_PATH = ASSETS_DIR / "sidebar_stadium.png"
OVERVIEW_HERO_PATH = ASSETS_DIR / "overview_hero.png"

# Resized/compressed WebP copies built by ``tools/build_web_assets.py``.
# The original PNGs stay untouched and are used as a fallback if a copy is
# missing.
WEB_ASSETS_DIR = ASSETS_DIR / "web"
IPL_LOGO_WEB_PATH = WEB_ASSETS_DIR / "ipl_logo.webp"
SIDEBAR_STADIUM_WEB_PATH = WEB_ASSETS_DIR / "sidebar_stadium.webp"
OVERVIEW_HERO_WEB_PATH = WEB_ASSETS_DIR / "overview_hero.webp"
TEAM_LOGOS_WEB_DIR = WEB_ASSETS_DIR / "teams"
TEAM_BANNERS_WEB_DIR = WEB_ASSETS_DIR / "team_banners"

TEAM_LOGO_FILES: dict[str, str] = {
    "Chennai Super Kings": "chennai_super_kings.png",
    "Delhi Capitals": "delhi_capitals.png",
    "Gujarat Titans": "gujarat_titans.png",
    "Kolkata Knight Riders": "kolkata_knight_riders.png",
    "Lucknow Super Giants": "lucknow_super_giants.png",
    "Mumbai Indians": "mumbai_indians.png",
    "Punjab Kings": "punjab_kings.png",
    "Rajasthan Royals": "rajasthan_royals.png",
    "Royal Challengers Bengaluru": "royal_challengers_bengaluru.png",
    "Sunrisers Hyderabad": "sunrisers_hyderabad.png",
}

TEAM_BANNER_FILES: dict[str, str] = {
    "Chennai Super Kings": "chennai_super_kings.png",
    "Delhi Capitals": "delhi_capitals.png",
    "Gujarat Titans": "gujarat_titans.png",
    "Kolkata Knight Riders": "kolkata_knight_riders.png",
    "Lucknow Super Giants": "lucknow_super_giants.png",
    "Mumbai Indians": "mumbai_indians.png",
    "Punjab Kings": "punjab_kings.png",
    "Rajasthan Royals": "rajasthan_royals.png",
    "Royal Challengers Bengaluru": "royal_challengers_bengaluru.png",
    "Sunrisers Hyderabad": "sunrisers_hyderabad.png",
}

# Scorecard short names used in the data -> friendly display names.
PLAYER_DISPLAY_NAMES: dict[str, str] = {
    # Batters
    "V Kohli": "Virat Kohli",
    "S Dhawan": "Shikhar Dhawan",
    "RG Sharma": "Rohit Sharma",
    "DA Warner": "David Warner",
    "SK Raina": "Suresh Raina",
    "MS Dhoni": "MS Dhoni",
    "AB de Villiers": "AB de Villiers",
    "CH Gayle": "Chris Gayle",
    "G Gambhir": "Gautam Gambhir",
    "RV Uthappa": "Robin Uthappa",
    "YK Pathan": "Yusuf Pathan",
    "BB McCullum": "Brendon McCullum",
    "AC Gilchrist": "Adam Gilchrist",
    "A Symonds": "Andrew Symonds",
    "HH Gibbs": "Herschelle Gibbs",
    "SR Tendulkar": "Sachin Tendulkar",
    "KA Pollard": "Kieron Pollard",
    "AT Rayudu": "Ambati Rayudu",
    "SA Yadav": "Suryakumar Yadav",
    "KL Rahul": "KL Rahul",
    "Q de Kock": "Quinton de Kock",
    "F du Plessis": "Faf du Plessis",
    "GJ Maxwell": "Glenn Maxwell",
    "Shubman Gill": "Shubman Gill",
    "RR Pant": "Rishabh Pant",
    "SS Iyer": "Shreyas Iyer",
    "SV Samson": "Sanju Samson",
    "JC Buttler": "Jos Buttler",
    "YBK Jaiswal": "Yashasvi Jaiswal",
    "AD Russell": "Andre Russell",
    "N Rana": "Nitish Rana",
    "KD Karthik": "Dinesh Karthik",
    "AM Rahane": "Ajinkya Rahane",
    "RA Jadeja": "Ravindra Jadeja",
    "RD Gaikwad": "Ruturaj Gaikwad",
    "KS Williamson": "Kane Williamson",
    "DA Miller": "David Miller",
    "HH Pandya": "Hardik Pandya",
    "N Pooran": "Nicholas Pooran",
    "MP Stoinis": "Marcus Stoinis",
    "DR Smith": "Dwayne Smith",
    "SR Watson": "Shane Watson",
    "SE Marsh": "Shaun Marsh",
    "V Sehwag": "Virender Sehwag",
    "MA Agarwal": "Mayank Agarwal",
    "MK Pandey": "Manish Pandey",
    "MK Tiwary": "Manoj Tiwary",
    "WP Saha": "Wriddhiman Saha",
    "PA Patel": "Parthiv Patel",
    "RA Tripathi": "Rahul Tripathi",
    "DJ Hooda": "Deepak Hooda",
    "Abhishek Sharma": "Abhishek Sharma",
    "B Sai Sudharsan": "B Sai Sudharsan",
    "AJ Finch": "Aaron Finch",
    "BJ Hodge": "Brad Hodge",
    "DPMD Jayawardene": "Mahela Jayawardene",
    "JD Ryder": "Jesse Ryder",
    "Yuvraj Singh": "Yuvraj Singh",
    "SPD Smith": "Steve Smith",
    # Bowlers
    "YS Chahal": "Yuzvendra Chahal",
    "PP Chawla": "Piyush Chawla",
    "DJ Bravo": "Dwayne Bravo",
    "B Kumar": "Bhuvneshwar Kumar",
    "SP Narine": "Sunil Narine",
    "A Mishra": "Amit Mishra",
    "SL Malinga": "Lasith Malinga",
    "Harbhajan Singh": "Harbhajan Singh",
    "JJ Bumrah": "Jasprit Bumrah",
    "R Ashwin": "Ravichandran Ashwin",
    "Rashid Khan": "Rashid Khan",
    "RA Jadeja": "Ravindra Jadeja",
    "AD Russell": "Andre Russell",
    "KA Pollard": "Kieron Pollard",
    "SR Watson": "Shane Watson",
    "Yuvraj Singh": "Yuvraj Singh",
    "A Zampa": "Adam Zampa",
    "A Nortje": "Anrich Nortje",
    "AB Dinda": "Ashok Dinda",
    "AJ Tye": "Andrew Tye",
    "AR Patel": "Axar Patel",
    "AS Joseph": "Alzarri Joseph",
    "Arshdeep Singh": "Arshdeep Singh",
    "Avesh Khan": "Avesh Khan",
    "BA Stokes": "Ben Stokes",
    "BJ Hodge": "Brad Hodge",
    "CV Varun": "Varun Chakaravarthy",
    "DL Chahar": "Deepak Chahar",
    "DS Kulkarni": "Dhawal Kulkarni",
    "DW Steyn": "Dale Steyn",
    "HV Patel": "Harshal Patel",
    "Imran Tahir": "Imran Tahir",
    "JA Morkel": "Albie Morkel",
    "JD Unadkat": "Jaydev Unadkat",
    "JP Faulkner": "James Faulkner",
    "K Rabada": "Kagiso Rabada",
    "KH Pandya": "Krunal Pandya",
    "Kuldeep Yadav": "Kuldeep Yadav",
    "MJ McClenaghan": "Mitchell McClenaghan",
    "MM Sharma": "Mohit Sharma",
    "Mohammed Shami": "Mohammed Shami",
    "Mohammed Siraj": "Mohammed Siraj",
    "Mohsin Khan": "Mohsin Khan",
    "Naveen-ul-Haq": "Naveen-ul-Haq",
    "Noor Ahmad": "Noor Ahmad",
    "P Kumar": "Praveen Kumar",
    "PP Ojha": "Pragyan Ojha",
    "R Sharma": "Rahul Sharma",
    "R Vinay Kumar": "Vinay Kumar",
    "RJ Harris": "Ryan Harris",
    "RP Singh": "RP Singh",
    "Ravi Bishnoi": "Ravi Bishnoi",
    "S Kaul": "Siddarth Kaul",
    "S Sreesanth": "S Sreesanth",
    "SK Trivedi": "Siddharth Trivedi",
    "SK Warne": "Shane Warne",
    "Sandeep Sharma": "Sandeep Sharma",
    "T Natarajan": "T Natarajan",
    "UT Yadav": "Umesh Yadav",
    "WD Parnell": "Wayne Parnell",
    "Z Khan": "Zaheer Khan",
}

# Scorecard name -> exact card file (used for well-known / ambiguous players).
# Only files that actually exist in assets/players are listed.
_EXPLICIT_CARDS: dict[str, str] = {
    "V Kohli": "rcb/690_V_Kohli.png",
    "S Dhawan": "pbks/PBKS_01_Shikhar_Dhawan.png",
    "RG Sharma": "mi/520_RG_Sharma.png",
    "SK Raina": "csk/596_SK_Raina.png",
    "MS Dhoni": "csk/405_MS_Dhoni.png",
    "YS Chahal": "rcb/723_YS_Chahal.png",
    "DJ Bravo": "csk/166_DJ_Bravo.png",
    "B Kumar": "srh/017_Bhuvneshwar_Kumar.png",
    "SP Narine": "kkr/612_SP_Narine.png",
    "Shubman Gill": "gt/GT_01_Shubman_Gill.png",
    "KA Pollard": "mi/299_KA_Pollard.png",
    "JJ Bumrah": "mi/269_JJ_Bumrah.png",
    "Harbhajan Singh": "mi/233_Harbhajan_Singh.png",
    "SL Malinga": "mi/599_SL_Malinga.png",
    "SA Yadav": "mi/579_SA_Yadav.png",
    "AT Rayudu": "mi/068_AT_Rayudu.png",
    "SR Tendulkar": "mi/614_SR_Tendulkar.png",
    "KL Rahul": "lsg/LSG_02_KL_Rahul.png",
    "Q de Kock": "mi/490_Q_de_Kock.png",
    "F du Plessis": "rcb/200_F_du_Plessis.png",
    "AB de Villiers": "rcb/033_AB_de_Villiers.png",
    "CH Gayle": "rcb/133_CH_Gayle.png",
    "GJ Maxwell": "rcb/215_GJ_Maxwell.png",
    "R Ashwin": "csk/491_R_Ashwin.png",
    "RA Jadeja": "csk/512_RA_Jadeja.png",
    "Rashid Khan": "gt/GT_06_Rashid_Khan.png",
    "Ravi Bishnoi": "lsg/LSG_08_Ravi_Bishnoi.png",
    "CV Varun": "kkr/148_CV_Varun.png",
    "AD Russell": "kkr/042_AD_Russell.png",
    "Arshdeep Singh": "pbks/PBKS_10_Arshdeep_Singh.png",
    "T Natarajan": "srh/660_T_Natarajan.png",
    "Mohammed Shami": "gt/GT_08_Mohammed_Shami.png",
    "Mohammed Siraj": "rcb/419_Mohammed_Siraj.png",
    "Yuvraj Singh": "mi/731_Yuvraj_Singh.png",
}
_EXPLICIT_CARDS = {
    name: rel
    for name, rel in _EXPLICIT_CARDS.items()
    if (PLAYER_CARDS_DIR / rel).is_file()
}

# Logo/photo folders copied under assets/players (kept for future pages).
_TEAM_FOLDER_KEYS = ("csk", "dc", "gt", "kkr", "lsg", "mi", "pbks", "rr", "rcb", "srh")


def _normalise_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", name.lower()).strip()


def _team_slug(team: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", team.lower()).strip("_")


@lru_cache(maxsize=128)
def _file_data_uri(path_text: str) -> str:
    path = Path(path_text)
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        mime = "image/jpeg"
    elif suffix == ".webp":
        mime = "image/webp"
    else:
        mime = "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def _webp_or_original(web_path: Path, original_path: Path) -> Path:
    return web_path if web_path.is_file() else original_path


# ---------------------------------------------------------------------------
# Dashboard art (cropped IPL logo, sidebar backdrop, Overview banner)
# ---------------------------------------------------------------------------
def ipl_logo_data_uri() -> str:
    path = _webp_or_original(IPL_LOGO_WEB_PATH, IPL_LOGO_PATH)
    return _file_data_uri(str(path))


def sidebar_stadium_data_uri() -> str:
    path = _webp_or_original(SIDEBAR_STADIUM_WEB_PATH, SIDEBAR_STADIUM_PATH)
    return _file_data_uri(str(path))


def overview_hero_data_uri() -> str:
    path = _webp_or_original(OVERVIEW_HERO_WEB_PATH, OVERVIEW_HERO_PATH)
    return _file_data_uri(str(path))


# ---------------------------------------------------------------------------
# Team logos / initials badges
# ---------------------------------------------------------------------------
def team_logo_path(team: str) -> Path | None:
    """Local logo file for a current team, otherwise ``None``."""
    filename = TEAM_LOGO_FILES.get(team)
    if filename is None:
        slug = _team_slug(team)
        for candidate in TEAM_LOGOS_DIR.glob(f"{slug}.png"):
            return candidate
        return None
    path = TEAM_LOGOS_DIR / filename
    return path if path.is_file() else None


def team_logo_data_uri(team: str) -> str | None:
    path = team_logo_path(team)
    if path is None:
        return None
    web_path = TEAM_LOGOS_WEB_DIR / f"{path.stem}.webp"
    return _file_data_uri(str(_webp_or_original(web_path, path)))


def team_banner_path(team: str) -> Path | None:
    """Local banner file for a team with one, otherwise ``None``."""
    filename = TEAM_BANNER_FILES.get(team)
    if filename is None:
        return None
    path = TEAM_BANNERS_DIR / filename
    return path if path.is_file() else None


def team_banner_data_uri(team: str) -> str | None:
    path = team_banner_path(team)
    if path is None:
        return None
    web_path = TEAM_BANNERS_WEB_DIR / f"{path.stem}.webp"
    return _file_data_uri(str(_webp_or_original(web_path, path)))


def team_short_name(team: str) -> str:
    if team in TEAM_SHORT_NAMES:
        return TEAM_SHORT_NAMES[team]
    letters = "".join(part[0] for part in team.split() if part)
    return letters[:3].upper() or "IPL"


def team_initials(team: str) -> str:
    short = team_short_name(team)
    return short[:2] if len(short) > 3 else short


def _init_index(seed: str) -> int:
    return sum(ord(ch) for ch in seed) % 6


def team_badge_html(team: str, size: str = "md", css_class: str = "") -> str:
    """Logo image when available, otherwise a coloured initials badge."""
    path = team_logo_path(team)
    extra = f" {css_class}" if css_class else ""
    if path is not None:
        return (
            f'<img class="team-logo team-logo-{size}{extra}" '
            f'src="{team_logo_data_uri(team)}" alt="{team} logo">'
        )
    return (
        f'<span class="initials-badge initials-{size} init-{_init_index(team)} '
        f'team-initials{extra}" aria-label="{team}">{team_initials(team)}</span>'
    )


# ---------------------------------------------------------------------------
# Player cards / initials badges
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _card_index() -> dict[str, Path]:
    """Map normalised card names (e.g. ``v kohli``) to copied card PNGs."""
    index: dict[str, Path] = {}
    if not PLAYER_CARDS_DIR.is_dir():
        return index
    for folder in sorted(PLAYER_CARDS_DIR.iterdir()):
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.png")):
            stem = path.stem
            if "player_" in stem.lower():
                # Generic DC_Player_01 / RR_Player_02 cards carry no name.
                continue
            clean = re.sub(r"^(?:[A-Za-z]+_)?\d+_", "", stem)
            key = _normalise_name(clean)
            if key and key not in index:
                index[key] = path
    return index


def player_card_path(player: str) -> Path | None:
    """Local card image for a scorecard player name, else ``None``."""
    explicit = _EXPLICIT_CARDS.get(player)
    if explicit is not None:
        path = PLAYER_CARDS_DIR / explicit
        if path.is_file():
            return path
    return _card_index().get(_normalise_name(player))


def player_card_data_uri(player: str) -> str | None:
    path = player_card_path(player)
    return _file_data_uri(str(path)) if path is not None else None


def player_portrait_path(player: str) -> Path | None:
    """Generated head-and-shoulders portrait matching the player's card."""
    card = player_card_path(player)
    if card is None:
        return None
    try:
        rel = card.relative_to(PLAYER_CARDS_DIR).with_suffix(".jpg")
    except ValueError:
        return None
    portrait = PORTRAITS_DIR / rel
    return portrait if portrait.is_file() else None


def player_portrait_data_uri(player: str) -> str | None:
    """Portrait JPEG when available, otherwise the original card PNG."""
    portrait = player_portrait_path(player)
    if portrait is not None:
        return _file_data_uri(str(portrait))
    return player_card_data_uri(player)


def display_player_name(player: str) -> str:
    return PLAYER_DISPLAY_NAMES.get(player, player)


def player_initials(player: str) -> str:
    name = display_player_name(player).replace(".", " ").strip()
    parts = [part for part in name.split() if part]
    if not parts:
        return "P"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


def player_badge_html(player: str, size: str = "md") -> str:
    """Portrait when available, otherwise a coloured initials badge."""
    path = player_portrait_path(player) or player_card_path(player)
    name = display_player_name(player)
    if path is not None:
        return (
            f'<img class="player-card-img player-card-{size}" '
            f'src="{_file_data_uri(str(path))}" alt="{name}">'
        )
    return (
        f'<span class="initials-badge initials-{size} init-{_init_index(player)} '
        f'player-initials" aria-label="{name}">{player_initials(player)}</span>'
    )


# Convenience for views that need the raw data URI directly (hero art).
__all__ = [
    "ASSETS_DIR",
    "IPL_LOGO_PATH",
    "IPL_LOGO_WEB_PATH",
    "OVERVIEW_HERO_PATH",
    "OVERVIEW_HERO_WEB_PATH",
    "PLAYER_CARDS_DIR",
    "PORTRAITS_DIR",
    "SIDEBAR_STADIUM_PATH",
    "SIDEBAR_STADIUM_WEB_PATH",
    "TEAM_BANNERS_DIR",
    "TEAM_BANNERS_WEB_DIR",
    "TEAM_BANNER_FILES",
    "TEAM_LOGOS_DIR",
    "TEAM_LOGOS_WEB_DIR",
    "WEB_ASSETS_DIR",
    "display_player_name",
    "ipl_logo_data_uri",
    "overview_hero_data_uri",
    "player_badge_html",
    "player_card_data_uri",
    "player_card_path",
    "player_initials",
    "player_portrait_data_uri",
    "player_portrait_path",
    "sidebar_stadium_data_uri",
    "team_badge_html",
    "team_banner_data_uri",
    "team_banner_path",
    "team_initials",
    "team_logo_data_uri",
    "team_logo_path",
    "team_short_name",
]
