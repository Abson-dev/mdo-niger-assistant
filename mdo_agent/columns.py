"""The columns each table of data/ may hold. The build refuses a table with any other column, and the tools refuse to
read one, so that a new column in the project's outputs (a name, a village, a facility) cannot reach the model unseen.

To allow a new column, check that it holds no identifying or individual data, then add it here, in the same change.
No figure from the surveillance data is written here, so this file can be public.
"""
from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from .catalog import DISEASES

# A total of deaths summed from the masked district weeks: exact, or empty with its range (mdo_agent/masking.py).
DEATHS = ["deaths", "deaths_low", "deaths_high", "deaths_masked_cells"]
CFR = ["cfr_pct", "cfr_pct_low", "cfr_pct_high"]
MATERNAL = [f"{c}{s}" for c in ("deaths_notified", "deaths_investigated") for s in ("", "_low", "_high", "_masked_cells")]

# Built from the project's processed tables (build_agent_data.py).
ALLOWED: dict[str, list[str]] = {
    "annual": ["disease", "year", "level", "region", "place", "cases", *DEATHS, "population", *CFR, "incidence_per_100k", "through_week", "partial_year"],
    "weekly": ["disease", "year", "week", "level", "place", "cases", *DEATHS, "reports_not_received"],
    "district_week": ["year", "week", "region", "district", "disease", "cases", "deaths", "report", "deaths_masked"],
    "disease_summary": ["disease", "years_reported", "first_year", "last_year", "total_cases", "total_deaths", "total_deaths_low", "total_deaths_high",
                        "total_deaths_masked_cells", *CFR, "peak_year", "peak_cases"],
    "years": ["year", "last_week", "districts", "population", "complete"],
    "places": ["district", "region"],
    "reporting_grid": ["year", "week", "region", "district", "status", "received", "on_time"],
    "reporting_2024": ["year", "through_week", "level", "name", "completeness_pct", "timeliness_pct", "region"],
    "maternal_deaths_year": ["level", "year", "region", "place", *MATERNAL],
    "maternal_deaths_week": ["level", "year", "week", "region", "place", *MATERNAL, "deaths_notified_masked", "deaths_investigated_masked"],
    "malaria_testing": ["year", "level", "place", "tested", "positive", "positivity_pct"],
    "dhis2_vs_workbook": ["disease", "week", "workbook_cases", "dhis2_cases"],
    # DHIS2 deaths by region are not kept: with the workbook's district weeks they could give a masked count back.
    "dhis2_region_week": ["disease", "week", "region", "cases"],
    "dhis2_completeness": ["week", "region", "completeness_pct"],
    "meningitis_week": ["year", "week", "region", "district", "population", "cases", "rate_per_100k", "status"],
    "validation_checks": ["check", "year", "item", "reference", "parsed", "diff", "status"],
    # Model tables, copied unchanged from analysis/output/tables (the column names written by the project's R scripts).
    "models/t01_overdispersion": ["Disease", "District-weeks", "Variance \u00f7 mean", "Cameron\u2013Trivedi \u03b4", "t-statistic", "NB \u03b8",
                                  "LR statistic NB vs Poisson"],
    "models/t02_nb_summary": ["Disease", "Years", "Districts", "Peak week", "Peak \u00f7 trough", "IRR in last year vs 2017 (95% CI)"],
    "models/t03_year_irr_long": ["disease", "year", "irr", "lo", "hi", "irr_ppml", "lo_ppml", "hi_ppml"],
    "models/t04_nb_vs_ppml": ["Disease", "Years compared", "Largest difference in log IRR, NB vs PPML", "Correlation of year effects"],
    "models/t05_regional_seasonality": ["Region"],
    "models/t06_hurdle_comparison": ["Disease", "Districts", "District-weeks", "Zero weeks", "AIC NB", "AIC ZINB", "AIC hurdle NB", "Best (AIC)"],
    "models/t07_hurdle_effects": ["Disease", "Last week's cases in", "OR of any case", "p (any)", "IRR of case count", "p (count)"],
    "models/t08_hhh4_parameters": ["Disease", "Parameter", "Estimate"],
    "models/t09_hhh4_shares": ["Component"],
    "models/t10_hhh4_scores": ["Disease", "Model", "Log score", "Dawid\u2013Sebastiani", "Ranked prob. score", "Best log score"],
    "models/t11_forecasts_long": ["disease", "h", "origin", "target", "obs", "ar_mean", "ar_lo", "ar_hi", "ar_logs", "harm_mean", "harm_lo",
                                  "harm_hi", "harm_logs", "naive"],
    "models/t12_forecast_accuracy": ["Disease", "Horizon", "Weeks", "MAE: NB autoregression", "MAE: harmonic NB", "MAE: seasonal naive",
                                     "Skill vs naive", "90% interval coverage (NB autoregression)"],
    "models/t13_reporting_logit": ["Variable", "Odds ratio (95% CI)", "p"],
    # Deaths and Crude CFR are not copied (WITHHELD_MODEL_COLUMNS in build_agent_data.py): national totals of deaths not
    # built from the masked district weeks.
    "models/t14_cfr_models": ["Disease", "District-years", "Cases","Dispersion \u03c6", "F (regions)", "p (regions)"],
    "models/t15_cfr_by_region": ["Region"],
    "models/t16_outbreak_alarms": ["Disease", "Year", "Weeks monitored", "Alarm weeks", "First alarm week", "Last alarm week"],
}

# Tables pivoted by disease: one more column per disease, named in English or French.
BY_DISEASE = {"models/t05_regional_seasonality", "models/t09_hhh4_shares", "models/t15_cfr_by_region"}
DISEASE_NAMES = frozenset({*DISEASES, *(info["en"] for info in DISEASES.values())})


class ColumnError(ValueError):
    pass


def table_name(path: Path, root: Path | None = None) -> str:
    """'annual' for annual.csv, 'district_week' for district_week.csv.gz, 'models/t03_year_irr_long' for a model table."""
    stem = path.name.removesuffix(".gz").removesuffix(".csv")
    parent = path.parent.name if root is None else "/".join(path.relative_to(root).parts[:-1])
    return f"models/{stem}" if parent == "models" else stem


def unexpected(name: str, columns: Iterable[str]) -> list[str]:
    """The columns of a table that are not on its list."""
    allowed = set(ALLOWED.get(name, [])) | (DISEASE_NAMES if name in BY_DISEASE else set())
    return [str(c) for c in columns if str(c) not in allowed]


def check(name: str, columns: Iterable[str]) -> None:
    if name not in ALLOWED:
        raise ColumnError(f"Table '{name}' has no list of allowed columns in mdo_agent/columns.py.")
    extra = unexpected(name, columns)
    if extra:
        raise ColumnError(f"Table '{name}' has columns that are not allowed: {extra}. Check that they hold no identifying or "
                          "individual data, then add them to mdo_agent/columns.py.")
