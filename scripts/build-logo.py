#!/usr/bin/env python3
"""Regenerate the logo files in assets/ (the PNG needs macOS `sips`)."""

import shutil
import subprocess
from pathlib import Path

ASSETS = Path(__file__).resolve().parent.parent / "assets"
GREEN, MINT, DARK = "#3fa36a", "#d6ffe6", "#101a15"


def svg(diamond: str, letter: str, width: int) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="512" height="512" viewBox="0 0 1024 1024">
  <g id="background"><rect width="1024" height="1024" rx="230" fill="{DARK}"/></g>
  <g id="symbol">
    <path d="{diamond}" fill="{MINT}" stroke="{MINT}" stroke-width="28" stroke-linejoin="round"/>
    <path d="{letter}" fill="none" stroke="{GREEN}" stroke-width="{width}" stroke-linecap="round" stroke-linejoin="round"/>
  </g>
</svg>
"""


def main() -> None:
    logo = ASSETS / "logo.svg"
    logo.write_text(svg("M512 192L620 300L512 408L404 300Z", "M224 752V352L512 632L800 352V752", 120))
    # Up to 32 px: bigger diamond and thicker strokes.
    (ASSETS / "favicon.svg").write_text(svg("M512 120L660 268L512 416L364 268Z", "M184 800V360L512 672L840 360V800", 160))
    if shutil.which("sips"):
        subprocess.run(["sips", "-s", "format", "png", logo, "--out", ASSETS / "logo-512.png"], check=True, stdout=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
