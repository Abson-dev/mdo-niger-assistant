"""Build the assistant's tables in data/ from the outputs of the msf-mdo-niger project.

    python build_agent_data.py                         # project in ../MDO - Niger, or MDO_NIGER_PROJECT
    python build_agent_data.py --project PATH --out data
    python build_agent_data.py --purge                 # delete the real tables, for example when the agreement ends

Building from real data needs a valid data-sharing agreement in agreement.local.json (see mdo_agent/agreement.py).

This is the only step that reads the project's files. The tools read only the folder written here. This step reshapes
the tables, keeps the total population as the one denominator and marks district reports that were not received. It
changes values in one way only: deaths from 1 to 4 in a district and a week are masked (the provisional small-count
rule in limits.json), after the regional and national totals are computed. Every table it writes must hold only the
columns allowed in mdo_agent/columns.py: otherwise nothing is written.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from mdo_agent import agreement, columns
from mdo_agent.catalog import MODEL_TABLES

REPO = Path(__file__).resolve().parent
LIMITS = json.loads((REPO / "limits.json").read_text(encoding="utf-8"))
MATERNAL = ["deaths_notified", "deaths_investigated"]
PROCESSED = ["mdo_long", "mdo_annual", "mdo_regional", "mdo_district", "mdo_weekly", "mdo_weekly_region", "mdo_summary", "mdo_years",
             "completeness_weekly", "completeness_2024_cumulative", "maternal_deaths", "dhis2_vs_workbook_2024", "district_regions",
             "validation_checks"]
APP = ["meningitis_district_week", "dhis2_cases_region_week", "dhis2_completeness_region_week"]


def read(folder: Path, name: str) -> pd.DataFrame:
    path = folder / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run the project's pipeline first (rebuild_data.bat in msf-mdo-niger).")
    return pd.read_csv(path, low_memory=False)


def mask_small_deaths(df: pd.DataFrame, cols: list[str], below: int) -> pd.DataFrame:
    """Deaths from 1 to below - 1 become empty, and a column <col>_masked says 'fewer than <below>'. Zero stays zero."""
    out = df.copy()
    for col in cols:
        small = out[col].between(1, below - 1)
        out[col] = out[col].mask(small)
        out[f"{col}_masked"] = pd.Series(f"fewer than {below}", index=out.index, dtype=object).where(small)
    return out


def maternal_tables(source: pd.DataFrame, below: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Maternal deaths by year and by week, national, by region and by district. Totals are summed from the unmasked
    district weeks; only the district weeks are masked. min_count: a period with nothing recorded stays empty."""
    def total(keys: list[str]) -> pd.DataFrame:
        return source.groupby(keys)[MATERNAL].sum(min_count=1).reset_index()

    def levels(keys: list[str], mask: bool) -> pd.DataFrame:
        district = total(keys + ["region", "district"]).rename(columns={"district": "place"}).assign(level="district")
        parts = [total(keys).assign(level="national", region="", place="Niger"),
                 total(keys + ["region"]).assign(level="region", place=lambda d: d.region),
                 mask_small_deaths(district, MATERNAL, below) if mask else district]
        return pd.concat(parts, ignore_index=True)

    year = levels(["year"], mask=False)[columns.ALLOWED["maternal_deaths_year"]]
    week = levels(["year", "week"], mask=True)[columns.ALLOWED["maternal_deaths_week"]]
    return year, week


def annual_table(source: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One long table of yearly figures, national, by region and by district."""
    years = source["mdo_years"].set_index("year")
    nat = source["mdo_annual"].drop(columns="partial_year").assign(level="national", region="", place="Niger")
    reg = source["mdo_regional"].assign(level="region", place=lambda d: d.region)
    dis = source["mdo_district"].assign(level="district", place=lambda d: d.district).drop(columns="district")
    out = pd.concat([nat, reg, dis], ignore_index=True)
    out["through_week"] = out.year.map(years.last_week)
    out["partial_year"] = out.year.map(~years.complete)
    cols = ["disease", "year", "level", "region", "place", "cases", "deaths", "population", "cfr_pct", "incidence_per_100k", "through_week", "partial_year"]
    return out[cols]


def weekly_tables(source: dict[str, pd.DataFrame], below: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """National and regional weeks with the number of reports not received; district weeks with their report status
    and their small death counts masked."""
    grid = source["completeness_weekly"]
    missing = grid[grid.status == "N"]
    nat_miss = missing.groupby(["year", "week"]).size().rename("reports_not_received").reset_index()
    reg_miss = missing.groupby(["year", "week", "region"]).size().rename("reports_not_received").reset_index()
    have_grid = set(grid.year)

    nat = source["mdo_weekly"].assign(level="national", place="Niger").merge(nat_miss, how="left", on=["year", "week"])
    reg = (source["mdo_weekly_region"].assign(level="region", place=lambda d: d.region).drop(columns="region")
           .merge(reg_miss.rename(columns={"region": "place"}), how="left", on=["year", "week", "place"]))
    weekly = pd.concat([nat, reg], ignore_index=True)
    weekly["reports_not_received"] = weekly.reports_not_received.where(~weekly.year.isin(have_grid), weekly.reports_not_received.fillna(0))

    last = source["mdo_years"].set_index("year").last_week
    long = source["mdo_long"]
    long = long[long.week <= long.year.map(last)][["year", "week", "region", "district", "disease", "cases", "deaths"]]
    status = grid[["year", "week", "district", "status"]].rename(columns={"status": "report"})
    long = long.merge(status, how="left", on=["year", "week", "district"])
    long["report"] = long.report.map({"T": "on time", "L": "late", "N": "not received"})
    # A report not received is unknown, not zero.
    gone = long.report == "not received"
    long.loc[gone, ["cases", "deaths"]] = float("nan")
    return weekly[["disease", "year", "week", "level", "place", "cases", "deaths", "reports_not_received"]], mask_small_deaths(long, ["deaths"], below)


def malaria_testing(source: dict[str, pd.DataFrame]) -> pd.DataFrame:
    long = source["mdo_long"]
    t = long[(long.disease == "Paludisme confirmé") & long.tested.notna()]
    parts = [t.groupby("year")[["tested", "cases"]].sum().reset_index().assign(level="national", place="Niger"),
             t.groupby(["year", "region"])[["tested", "cases"]].sum().reset_index().rename(columns={"region": "place"}).assign(level="region"),
             t[t.year >= 2017].groupby(["year", "district"])[["tested", "cases"]].sum().reset_index().rename(columns={"district": "place"}).assign(level="district")]
    out = pd.concat(parts, ignore_index=True).rename(columns={"cases": "positive"})
    out["positivity_pct"] = (100 * out.positive / out.tested).where(out.tested > 0).round(1)
    return out[["year", "level", "place", "tested", "positive", "positivity_pct"]]


def check_columns(tables: dict[str, pd.DataFrame], models: Path) -> None:
    """Refuse the build, before anything is written, if a table has a column off its list."""
    problems = []
    for name, table in tables.items():
        try:
            columns.check(name, table.columns)
        except columns.ColumnError as e:
            problems.append(str(e))
    for name in MODEL_TABLES:
        path = models / f"{name}.csv"
        if path.exists():
            try:
                columns.check(f"models/{name}", pd.read_csv(path, nrows=0).columns)
            except columns.ColumnError as e:
                problems.append(str(e))
    if problems:
        raise SystemExit("Build refused, nothing written:\n" + "\n".join(problems))


def build(project: Path, out: Path, synthetic: bool = False) -> dict:
    if not synthetic:
        try:
            agreement.check_agreement()
        except agreement.AgreementError as e:
            raise SystemExit(str(e)) from None
    processed, app, models = project / "data" / "processed", project / "app" / "data", project / "analysis" / "output" / "tables"
    source = {n: read(processed, n) for n in PROCESSED} | {n: read(app, n) for n in APP}
    below = int(LIMITS["mask_deaths_below"])

    weekly, district_week = weekly_tables(source, below)
    maternal_year, maternal_week = maternal_tables(source["maternal_deaths"], below)
    tables = {
        "annual": annual_table(source),
        "weekly": weekly,
        "disease_summary": source["mdo_summary"],
        "years": source["mdo_years"],
        "places": source["district_regions"],
        "reporting_grid": source["completeness_weekly"],
        "reporting_2024": source["completeness_2024_cumulative"],
        "maternal_deaths_year": maternal_year,
        "maternal_deaths_week": maternal_week,
        "malaria_testing": malaria_testing(source),
        "dhis2_vs_workbook": source["dhis2_vs_workbook_2024"],
        "dhis2_region_week": source["dhis2_cases_region_week"],
        "dhis2_completeness": source["dhis2_completeness_region_week"],
        "meningitis_week": source["meningitis_district_week"],
        "validation_checks": source["validation_checks"],
    }
    check_columns(tables | {"district_week": district_week}, models)
    out.mkdir(parents=True, exist_ok=True)
    for stale in ("maternal_deaths.csv",):  # replaced by the masked tables: never leave the old one behind
        (out / stale).unlink(missing_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, encoding="utf-8")
    district_week.to_csv(out / "district_week.csv.gz", index=False, encoding="utf-8", compression={"method": "gzip", "mtime": 0})

    geo = processed / "regions.geojson"
    if geo.exists():
        shutil.copyfile(geo, out / "regions.geojson")
    logo = project / "app" / "www" / "logo_msf.png"
    if logo.exists():
        shutil.copyfile(logo, out / "logo.png")

    model_dir = out / "models"
    model_dir.mkdir(exist_ok=True)
    found = []
    for name in MODEL_TABLES:
        if (models / f"{name}.csv").exists():
            shutil.copyfile(models / f"{name}.csv", model_dir / f"{name}.csv")
            found.append(name)

    years = source["mdo_years"]
    info = {
        "synthetic": synthetic,
        "built_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "first_year": int(years.year.min()), "last_year": int(years.year.max()),
        "last_week_of_last_year": int(years.last_week.iloc[-1]),
        "diseases": int(source["mdo_summary"].disease.nunique()),
        "regions": int(source["district_regions"].region.nunique()),
        "districts": int(years.districts.max()),
        "district_weeks": int(len(district_week)),
        "model_tables": found,
        "mask_deaths_below": below,
    }
    (out / "build_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=os.environ.get("MDO_NIGER_PROJECT", str(REPO.parent / "MDO - Niger")))
    p.add_argument("--out", default=str(REPO / "data"))
    p.add_argument("--purge", action="store_true", help="delete the real tables in --out (when the agreement ends) and stop")
    a = p.parse_args()
    if a.purge:
        out = Path(a.out)
        raise SystemExit(f"{out} holds synthetic tables: nothing to purge." if agreement.is_synthetic(out)
                         else f"Deleted {agreement.purge(out)} entries of real tables in {out}.")
    info = build(Path(a.project), Path(a.out))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
