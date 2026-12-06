"""The provisional small-count rule for deaths, and every total built under it.

The rule, set in limits.json (mask_deaths_below, mask_rule_version) and pending the data owners' decision:

1. In a health district and a week, deaths from 1 to mask_deaths_below - 1 are masked: empty, marked 'fewer than N'.
2. Every total of deaths (a region or the nation in a week, a year, any period, a ranking, a case fatality rate, a chart)
   is computed from the masked district weeks, never from the unmasked counts or from a total stored apart.
3. A total that includes k masked district-weeks is a range: low = visible sum + k * 1, high = visible sum
   + k * (mask_deaths_below - 1), with k given beside it. Its exact value is never given. A total that includes no
   masked cell is exact, as before.

So a total can never tell more about a masked cell than the masked table itself: a masked cell stays somewhere from 1
to mask_deaths_below - 1 whichever totals are combined.

A total is held in four columns: <col> (exact, or empty when masked cells are included), <col>_low, <col>_high and
<col>_masked_cells. A district-week holds <col> and <col>_masked ('fewer than N') instead; bounds() turns it into the
four columns.
"""
from __future__ import annotations

import pandas as pd

RANGE = ("_low", "_high", "_masked_cells")


def mask_small(df: pd.DataFrame, cols: list[str], below: int) -> pd.DataFrame:
    """Deaths from 1 to below - 1 become empty, and a column <col>_masked says 'fewer than <below>'. Zero stays zero."""
    out = df.copy()
    for col in cols:
        small = out[col].between(1, below - 1)
        out[col] = out[col].mask(small)
        out[f"{col}_masked"] = pd.Series(f"fewer than {below}", index=out.index, dtype=object).where(small)
    return out


def bounds(fine: pd.DataFrame, cols: list[str], below: int) -> pd.DataFrame:
    """The masked district weeks with <col>_low, <col>_high and <col>_masked_cells. A masked cell counts from 1 to
    below - 1; an unknown cell (a report not received) adds nothing and is not counted as masked."""
    out = fine.copy()
    for col in cols:
        masked = out[f"{col}_masked"].notna()
        out[f"{col}_low"] = out[col].where(~masked, 1.0)
        out[f"{col}_high"] = out[col].where(~masked, float(below - 1))
        out[f"{col}_masked_cells"] = masked.astype(int)
    return out


def finish(t: pd.DataFrame, col: str) -> pd.DataFrame:
    """<col> is exact only where no masked cell is included."""
    t[f"{col}_masked_cells"] = t[f"{col}_masked_cells"].fillna(0).astype(int)
    t[col] = t[f"{col}_low"].where(t[f"{col}_masked_cells"].eq(0))
    return t


def total(t: pd.DataFrame, keys: list[str], cols: list[str]) -> pd.DataFrame:
    """Sum of bounded rows (district weeks after bounds(), or totals already built here) by keys. A group with no known
    value stays empty: no data, not zero."""
    g = t.groupby(keys, dropna=False)
    sums = g[[f"{col}{s}" for col in cols for s in ("_low", "_high")]].sum(min_count=1)
    cells = g[[f"{col}_masked_cells" for col in cols]].sum()
    out = pd.concat([sums, cells], axis=1).reset_index()
    for col in cols:
        finish(out, col)
    return out[keys + [c for col in cols for c in (col, *(col + s for s in RANGE))]]


def rate(t: pd.DataFrame, num: str, den: pd.Series, name: str, scale: float = 100, digits: int = 2) -> pd.DataFrame:
    """A rate of a bounded count over an exact denominator: <name> exact where the count is, and <name>_low,
    <name>_high from the count's range."""
    ok = den > 0
    t[f"{name}_low"] = (scale * t[f"{num}_low"] / den).where(ok).round(digits)
    t[f"{name}_high"] = (scale * t[f"{num}_high"] / den).where(ok).round(digits)
    t[name] = t[f"{name}_low"].where(t[f"{num}_masked_cells"].eq(0))
    return t


def range_columns(base: str) -> list[str]:
    return [base + s for s in RANGE]
