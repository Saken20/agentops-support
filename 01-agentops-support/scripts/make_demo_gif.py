"""Record ``python -m agentops.demo`` as a terminal-style animated GIF (docs/demo.gif).

The transcript is produced by a real demo run (same code path as ``make demo-local``); this
script only renders it frame by frame. Needs Pillow (``pip install -e ".[demo]"``) and a
monospace font with Kazakh glyphs (Cascadia Mono / DejaVu Sans Mono).

Usage: ``python scripts/make_demo_gif.py [--llm configured|offline] [--out docs/demo.gif]``
"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import sys
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from agentops.agents.offline import build_offline_llm
from agentops.core.config import get_settings
from agentops.demo import run_demo

ROOT = Path(__file__).resolve().parents[1]
FONTS = (
    "C:/Windows/Fonts/CascadiaMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/Library/Fonts/DejaVuSansMono.ttf",
)
COLS, ROWS, FONT_PX = 104, 30, 15
BG, FG = (24, 26, 33), (220, 223, 228)
COLORS = {"USER": (130, 200, 255), "BOT": (150, 230, 150), "OPERATOR": (255, 200, 110)}


def _font() -> ImageFont.FreeTypeFont:
    for path in FONTS:
        if Path(path).exists():
            return ImageFont.truetype(path, FONT_PX)
    raise SystemExit("no monospace font with Cyrillic/Kazakh glyphs found")


def transcript(llm_mode: str) -> list[str]:
    buf = io.StringIO()
    settings = get_settings().model_copy(update={"log_level": "WARNING"})
    llm = build_offline_llm() if llm_mode == "offline" else None
    asyncio.run(run_demo(settings, llm=llm, out=buf))
    lines = [f"$ python -m agentops.demo --llm {llm_mode}", ""]
    for raw in buf.getvalue().splitlines():
        raw = raw.replace("=" * 78, "-" * 60)
        # never bake local paths (user names) into a published GIF
        raw = re.sub(r"\S*agentops-demo-[^\\/\s]+", "<tmp>", raw)
        lines += textwrap.wrap(raw, COLS, subsequent_indent="      ") or [""]
    return lines


def _color(line: str) -> tuple[int, int, int]:
    head = line.strip().split(" ", 1)[0]
    if line.strip().startswith(("demo-operator", "OPERATOR")):
        return COLORS["OPERATOR"]
    return COLORS.get(head, FG)


def render(lines: list[str], out: Path, *, max_seconds: float = 100.0) -> int:
    font = _font()
    cw = int(font.getlength("M"))
    lh = FONT_PX + 5
    size = (cw * COLS + 24, lh * ROWS + 24)
    frames: list[Image.Image] = []
    durations: list[int] = []
    # one frame per line; pause longer on bot answers so they can be read
    per_line = max(60, int(max_seconds * 1000 * 0.6 / max(1, len(lines))))
    for i in range(1, len(lines) + 1):
        img = Image.new("RGB", size, BG)
        draw = ImageDraw.Draw(img)
        for row, line in enumerate(lines[max(0, i - ROWS) : i]):
            draw.text((12, 12 + row * lh), line, font=font, fill=_color(line))
        frames.append(img.quantize(colors=32))
        pause = 1600 if lines[i - 1].lstrip().startswith(("BOT", "demo-operator")) else per_line
        durations.append(pause)
    durations[-1] = 5000
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    return sum(durations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", choices=["configured", "offline"], default="configured")
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "demo.gif")
    args = parser.parse_args(argv)
    lines = transcript(args.llm)
    total_ms = render(lines, args.out)
    print(f"wrote {args.out} ({len(lines)} lines, {total_ms / 1000:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
