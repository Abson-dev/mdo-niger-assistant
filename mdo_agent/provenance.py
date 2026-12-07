"""Where an answer comes from: the version of the data and of the assistant, and the period of each table.

The build records in build_info.json the date of the build, a fingerprint of the project's outputs it read (SHA-256
over the name and the content of each file) and the commit of the assistant that built the tables. The running
assistant adds its own version and commit. Each table a tool returns carries its tool, its arguments and the period
it covers. Nothing here holds a value of the data: only names, dates, hashes and versions, so it can be shown to any
reader and kept in an evaluation report.
"""
from __future__ import annotations

import hashlib
import os
import re
import subprocess
import tomllib
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
SHORT = 12


def fingerprint(files: Iterable[Path], root: Path) -> str:
    """SHA-256 over the path (relative to root) and the SHA-256 of the content of each file, in path order: it changes
    when any file read by the build changes, is added or is removed."""
    h = hashlib.sha256()
    for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
        h.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


@cache
def assistant_commit() -> str:
    """The short commit of this repository, marked when tracked files have changes; MDO_AGENT_COMMIT for an install
    without Git; otherwise 'unknown'."""
    if os.environ.get("MDO_AGENT_COMMIT"):
        return os.environ["MDO_AGENT_COMMIT"].strip()[:40]
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return (sha + ("+changes" if dirty else "")) if sha else "unknown"


@cache
def assistant_version() -> str:
    try:
        return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        return "unknown"


def data_version(info: dict | None) -> dict:
    """The version of the tables, from build_info.json: mode, build date, fingerprint of the project's outputs, commit
    that built them, small-count rule, years covered. Tables built before these were recorded say so."""
    if not info:
        return {"mode": "unknown", "built_at": "unknown", "source_fingerprint": "not recorded", "built_by_commit": "not recorded",
                "mask_rule_version": None, "coverage": "unknown"}
    fp = info.get("source_fingerprint")
    coverage = ""
    if info.get("first_year") is not None and info.get("last_year") is not None:
        coverage = f"{info['first_year']}-{info['last_year']}"
        if info.get("last_week_of_last_year") is not None and int(info["last_week_of_last_year"]) < 52:
            coverage += f" ({info['last_year']} to week {info['last_week_of_last_year']})"
    return {"mode": "demo" if info.get("synthetic") else "real", "built_at": info.get("built_at", "unknown"),
            "source_fingerprint": fp[:SHORT] if fp else "not recorded (rebuild the tables to record it)",
            "built_by_commit": info.get("assistant_commit") or "not recorded", "mask_rule_version": info.get("mask_rule_version"),
            "coverage": coverage or "unknown"}


def documents_version(docs: dict | None) -> dict:
    """The version of the reference documents' index (mdo_agent/documents.py): build date, fingerprint of the manifest,
    number of documents and passages; or that it is not built."""
    if not docs:
        return {"index": "not built"}
    return {"index": "built", "built_at": docs.get("built_at", "unknown"), "manifest_fingerprint": docs.get("manifest_fingerprint") or "not recorded",
            "documents": docs.get("documents", 0), "passages": docs.get("passages", 0)}


def for_answer(info: dict | None, docs: dict | None = None) -> dict:
    """What each answer shows of its provenance, besides the tool calls (each with its period): the tables, the
    assistant and the reference documents' index."""
    return {"data": data_version(info), "assistant": {"version": assistant_version(), "commit": assistant_commit()},
            "documents": documents_version(docs)}


def _years_text(years: list[int]) -> str:
    if not years:
        return ""
    if years == list(range(years[0], years[-1] + 1)):
        return str(years[0]) if len(years) == 1 else f"{years[0]}-{years[-1]}"
    return ", ".join(map(str, years[:6])) + (", ..." if len(years) > 6 else "")


def period(df: pd.DataFrame) -> str:
    """The years and weeks a table covers, from its columns: year (or year suffixes such as cases_2023), and weeks
    compared, a common last week, partial years, or a range of weeks."""
    cols = {str(c).lower(): c for c in df.columns}
    years: list[int] = []
    if "year" in cols:
        years = sorted({int(y) for y in pd.to_numeric(df[cols["year"]], errors="coerce").dropna()})
    if not years:
        years = sorted({int(m[1]) for c in df.columns if (m := re.search(r"_((?:19|20)\d{2})$", str(c)))})
    parts = [_years_text(years)] if years else []
    if "weeks_compared" in cols:
        weeks = sorted(set(df[cols["weeks_compared"]].dropna().astype(str)))
        if len(weeks) == 1:
            parts.append(f"weeks {weeks[0]}")
    elif "partial_year" in cols and "through_week" in cols and df[cols["partial_year"]].fillna(False).astype(bool).any():
        part = df[df[cols["partial_year"]].fillna(False).astype(bool)]
        parts.append("partial: " + ", ".join(f"{int(y)} to week {int(w)}" for y, w in
                                             part[[cols["year"], cols["through_week"]]].drop_duplicates().dropna().itertuples(index=False)))
    elif "through_week" in cols and df[cols["through_week"]].nunique() == 1:
        if int(df[cols["through_week"]].iloc[0]) < 52:  # a cut to the same week; a full year needs no mention
            parts.append(f"to week {int(df[cols['through_week']].iloc[0])}")
    elif "week" in cols:
        weeks = pd.to_numeric(df[cols["week"]], errors="coerce").dropna()
        if len(weeks):
            lo, hi = int(weeks.min()), int(weeks.max())
            parts.append(f"week {lo}" if lo == hi else f"weeks {lo}-{hi}")
    return ", ".join(p for p in parts if p) or "not stated"


def describe(pv: dict | None) -> str:
    """One line for the reader: the version of the tables and of the assistant (as the web app writes it)."""
    if not pv or not pv.get("data"):
        return ""
    d, a = pv["data"], pv.get("assistant", {})
    mode = {"demo": "demo tables (synthetic)", "real": "real tables"}.get(d["mode"], "tables")
    rule = f", small-count rule v{d['mask_rule_version']}" if d.get("mask_rule_version") else ""
    line = (f"Data: {mode}, {d['coverage']}, built {str(d['built_at'])[:10]} from project outputs {d['source_fingerprint']}{rule}"
            f" · Assistant {a.get('version', 'unknown')}, commit {a.get('commit', 'unknown')}")
    docs = pv.get("documents") or {}
    if docs.get("index") == "built":
        line += f" · Documents: index built {str(docs['built_at'])[:10]}, manifest {docs['manifest_fingerprint']}, {docs['documents']} documents"
    return line
