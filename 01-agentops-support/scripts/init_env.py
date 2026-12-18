"""Create ``.env`` from ``.env.example`` with fresh random secrets.

Every ``__GENERATE__`` placeholder becomes its own random token, so a fresh checkout never
runs with shared default passwords. Usage: ``python scripts/init_env.py [--force]``.
"""

from __future__ import annotations

import argparse
import re
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLACEHOLDER = "__GENERATE__"


def render(template: str) -> str:
    return re.sub(re.escape(PLACEHOLDER), lambda _m: secrets.token_urlsafe(24), template)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite an existing .env")
    parser.add_argument("--example", type=Path, default=ROOT / ".env.example")
    parser.add_argument("--out", type=Path, default=ROOT / ".env")
    args = parser.parse_args(argv)
    if args.out.exists() and not args.force:
        print(f"{args.out} exists; keep it (use --force to regenerate)")
        return 0
    text = render(args.example.read_text(encoding="utf-8"))
    args.out.write_text(text, encoding="utf-8")
    login = re.search(r"^OPERATOR_ACCOUNTS=(\S+)", text, re.MULTILINE)
    print(f"wrote {args.out} with random secrets")
    if login:
        print(f"operator panel login (name:password): {login.group(1)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
