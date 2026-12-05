"""Download and cache original SkillIcons vector SVGs styled for the dark teal HUD."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ICONS_DIR = ROOT_DIR / "assets" / "icons"

ICONS = [
    "java", "cpp", "js", "ts", "python", "mysql",
    "react", "nextjs", "html", "css", "tailwind", "vite",
    "nodejs", "express",
    "mongodb", "postgres", "redis",
    "aws", "docker", "git", "github", "postman", "vscode",
]


def main() -> int:
    ICONS_DIR.mkdir(parents=True, exist_ok=True)
    for name in ICONS:
        url = f"https://skillicons.dev/icons?i={name}&theme=dark"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        svg = urllib.request.urlopen(req, timeout=20).read().decode("utf-8")
        match = re.search(r'<svg[^>]*width="256"[^>]*>.*?</svg>', svg, re.DOTALL)
        if not match:
            print(f"[warn] Could not extract icon for {name}")
            continue
        inner = match.group(0)
        # Preserve the exact original vector logo while adapting the tile background to #101A19
        inner = inner.replace(
            'fill="#242938"',
            'fill="#101A19" stroke="#00FFC2" stroke-opacity="0.28" stroke-width="6"',
        )
        (ICONS_DIR / f"{name}.svg").write_text(inner, encoding="utf-8")
        print(f"Saved {name}.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
