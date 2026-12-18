"""Kazakhstan IIN/BIN checksum (shared by the PII masker and the data generator).

IIN layout: YYMMDD + C (century/sex 1..6) + NNNN (serial) + K (check digit).
Check digit: sum(d_i * w_i) % 11 with weights 1..11; if that equals 10, repeat with
weights 3..11,1,2; if still 10 the number is never issued.
"""

from __future__ import annotations

import calendar
import random

_W1 = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11)
_W2 = (3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2)


def checksum_digit(first11: str) -> int | None:
    """Check digit for 11 leading digits, or None if no valid digit exists."""
    digits = [int(c) for c in first11]
    k = sum(d * w for d, w in zip(digits, _W1, strict=True)) % 11
    if k == 10:
        k = sum(d * w for d, w in zip(digits, _W2, strict=True)) % 11
    return None if k == 10 else k


def has_valid_checksum(number: str) -> bool:
    if len(number) != 12 or not number.isdigit():
        return False
    return checksum_digit(number[:11]) == int(number[11])


def is_valid_iin(number: str, *, check_date: bool = True) -> bool:
    """Checksum plus (optionally) a plausible birth date and century digit."""
    if not has_valid_checksum(number):
        return False
    if not check_date:
        return True
    yy, mm, dd, century = int(number[0:2]), int(number[2:4]), int(number[4:6]), int(number[6])
    if not 1 <= century <= 6 or not 1 <= mm <= 12:
        return False
    year = {1: 1800, 2: 1800, 3: 1900, 4: 1900, 5: 2000, 6: 2000}[century] + yy
    return 1 <= dd <= calendar.monthrange(year, mm)[1]


def generate_iin(rng: random.Random, *, min_year: int = 1960, max_year: int = 2005) -> str:
    """Random synthetic but checksum-valid IIN (deterministic for a seeded rng)."""
    while True:
        year = rng.randint(min_year, max_year)
        month = rng.randint(1, 12)
        day = rng.randint(1, calendar.monthrange(year, month)[1])
        male = rng.random() < 0.5
        century = (3 if male else 4) if year < 2000 else (5 if male else 6)
        first11 = f"{year % 100:02d}{month:02d}{day:02d}{century}{rng.randint(0, 9999):04d}"
        check = checksum_digit(first11)
        if check is not None:
            return f"{first11}{check}"


def generate_bin(rng: random.Random) -> str:
    """Synthetic checksum-valid BIN: YYMM + entity type (4..6) + attr + 5-digit serial + K."""
    while True:
        first11 = (
            f"{rng.randint(0, 24):02d}{rng.randint(1, 12):02d}"
            f"{rng.choice('456')}{rng.randint(0, 3)}{rng.randint(0, 99999):05d}"
        )
        check = checksum_digit(first11)
        if check is not None:
            return f"{first11}{check}"
