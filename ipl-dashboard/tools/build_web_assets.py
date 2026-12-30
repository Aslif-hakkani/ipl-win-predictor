"""Build resized, compressed WebP copies of the large dashboard artwork.

The original PNG files under ``assets/`` are never modified.  Optimised copies
are written to ``assets/web/`` with the same relative layout so the app can
prefer them and fall back to the original files if a copy is missing.

Run from ``ipl-dashboard``::

    ..\\.venv\\Scripts\\python.exe tools\\build_web_assets.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

DASHBOARD_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = DASHBOARD_ROOT / "assets"
WEB_DIR = ASSETS_DIR / "web"

# (source relative to assets/, output relative to assets/web/, max_width, quality)
ROOT_SPECS: tuple[tuple[str, str, int, int], ...] = (
    ("ipl_logo.png", "ipl_logo.webp", 128, 82),
    ("sidebar_stadium.png", "sidebar_stadium.webp", 428, 82),
    ("overview_hero.png", "overview_hero.webp", 1280, 82),
)
TEAM_LOGO_MAX_WIDTH = 160
TEAM_LOGO_QUALITY = 82
TEAM_BANNER_MAX_WIDTH = 1600
TEAM_BANNER_QUALITY = 82


def _save_webp(source: Path, target: Path, max_width: int, quality: int) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as image:
        image = image.copy()
        if image.width > max_width:
            new_height = max(1, round(image.height * max_width / image.width))
            image = image.resize((max_width, new_height), Image.Resampling.LANCZOS)
        image.save(target, "WEBP", quality=quality, method=6)
    print(
        f"{source.relative_to(ASSETS_DIR)} -> {target.relative_to(ASSETS_DIR)} "
        f"({source.stat().st_size / 1024:.0f} KB -> "
        f"{target.stat().st_size / 1024:.0f} KB)"
    )


def build() -> None:
    for src_rel, dst_rel, width, quality in ROOT_SPECS:
        source = ASSETS_DIR / src_rel
        if source.is_file():
            _save_webp(source, WEB_DIR / dst_rel, width, quality)

    logos_dir = ASSETS_DIR / "teams"
    for source in sorted(logos_dir.glob("*.png")):
        _save_webp(
            source,
            WEB_DIR / "teams" / f"{source.stem}.webp",
            TEAM_LOGO_MAX_WIDTH,
            TEAM_LOGO_QUALITY,
        )

    banners_dir = ASSETS_DIR / "team_banners"
    for source in sorted(banners_dir.glob("*.png")):
        _save_webp(
            source,
            WEB_DIR / "team_banners" / f"{source.stem}.webp",
            TEAM_BANNER_MAX_WIDTH,
            TEAM_BANNER_QUALITY,
        )


if __name__ == "__main__":
    build()
