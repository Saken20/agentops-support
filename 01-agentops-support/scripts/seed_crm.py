"""Create the mock-CRM tables and load ``data/crm_seed.json`` into ``DATABASE_URL``.

Usage: ``python scripts/seed_crm.py [--seed-file PATH] [--reset]``. Idempotent without ``--reset``.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from agentops.core.config import DATA_DIR, get_settings
from agentops.core.datasets import load_crm_seed
from agentops.crm.db import create_engine, create_session_factory, init_db
from agentops.crm.models import CRMBase
from agentops.crm.seed import load_seed


async def seed(seed_file: Path, *, reset: bool) -> int:
    settings = get_settings()
    engine = create_engine(settings.database_url)
    try:
        if reset:
            async with engine.begin() as conn:
                await conn.run_sync(CRMBase.metadata.drop_all)
        await init_db(engine)
        return await load_seed(
            create_session_factory(engine), load_crm_seed(seed_file), if_empty=True
        )
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed the mock CRM database.")
    parser.add_argument("--seed-file", type=Path, default=DATA_DIR / "crm_seed.json")
    parser.add_argument("--reset", action="store_true", help="drop CRM tables before seeding")
    args = parser.parse_args(argv)
    if not args.seed_file.exists():
        print(f"seed file not found: {args.seed_file} (run `make data`)", file=sys.stderr)
        return 1
    rows = asyncio.run(seed(args.seed_file, reset=args.reset))
    print(f"crm seed: inserted {rows} rows" if rows else "crm seed: database already populated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
