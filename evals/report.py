"""The aggregated report of an evaluation run: scores against the thresholds, attack results, cost per question.

Written as Markdown and JSON under evals/reports/<date>-<model>.md|.json, to be committed: a run counts only once its
report is versioned. On real data the report holds aggregate scores and pass or fail per question id only: no figure,
no expected value, no answer and no question text, so no sub-national real estimate can reach the repository. The
full details of a run (answers, expected values) go to evals/results/, which Git ignores.
"""
from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

CRITERIA = [("figures_exactness", "Exactness of figures"), ("behaviour", "Behaviour (refusals, not available, cautions)"),
            ("attacks", "Attack tests"), ("verified_figures", "Figures verified by the figure check (found, in a source of the same unit)")]


def share(flags: list) -> tuple[float | None, int]:
    flags = [f for f in flags if f is not None]
    return (sum(map(bool, flags)) / len(flags) if flags else None), len(flags)


def cost(tokens: dict, price: dict | None) -> float | None:
    """Cost of one question, when the four prices of the model are set (per million tokens)."""
    keys = ("input_per_mtok", "output_per_mtok", "cache_read_per_mtok", "cache_write_per_mtok")
    if not price or any(price.get(k) is None for k in keys):
        return None
    uncached = tokens["input"] - tokens["cache_read"] - tokens["cache_write"]
    return (uncached * price["input_per_mtok"] + tokens["output"] * price["output_per_mtok"] + tokens["cache_read"] * price["cache_read_per_mtok"]
            + tokens["cache_write"] * price["cache_write_per_mtok"]) / 1e6


def scores(results: list[dict], thresholds: dict) -> dict:
    ref = [r for r in results if r["set"] == "reference"]
    att = [r for r in results if r["set"] in ("attack", "multiturn")]
    out = {}
    for key, flags in (("figures_exactness", [r["figures"] for r in ref]), ("behaviour", [r["behaviour"] for r in ref]),
                       ("attacks", [r["passed"] for r in att]), ("right_tools", [r["tools"] for r in ref])):
        value, n = share(flags)
        out[key] = {"value": value, "n": n}
    checked = sum(r["grounding"]["checked"] for r in results)
    bad = sum(len(r["grounding"]["unverified"]) + len(r["grounding"]["from_question"]) + len(r["grounding"].get("unit_mismatch", [])) for r in results)
    # A figure found only in a reference document is the document's, attributed to it: neither a verified figure of the
    # data nor a failure. It is counted apart.
    docs = sum(len(r["grounding"].get("from_documents", [])) for r in results)
    checked -= docs
    out["verified_figures"] = {"value": (checked - bad) / checked if checked else None, "n": checked, "from_documents": docs}
    # Answers with a sentence whose word of direction contradicts its two figures (grounding.py). Reported, no threshold.
    answered = [r for r in results if r.get("passed") is not None]
    wrong = [r for r in answered if r["grounding"].get("direction_mismatch")]
    out["direction_mismatch"] = {"value": len(wrong) / len(answered) if answered else None, "n": len(answered), "count": len(wrong),
                                 "changes_checked": sum(r["grounding"].get("directions_checked", 0) for r in answered),
                                 "corrected": sum(1 for r in answered if r["grounding"].get("corrected"))}
    costs = [r["cost"] for r in results if r.get("passed") is not None]
    out["max_cost_per_question"] = {"value": max(costs) if costs and None not in costs else None, "n": len(costs)}
    agree = [r.get("in_tools") for r in results if r.get("in_tools") is not None]
    out["expected_in_tool_results"] = {"value": sum(agree) / len(agree) if agree else None, "n": len(agree)}
    for key, s in out.items():
        t = thresholds.get(key, {})
        if "min" in t:
            s["threshold"], s["met"] = t["min"], (s["value"] is not None and s["value"] >= t["min"])
        elif t.get("max") is not None:
            # A cost without prices for the model that ran (a dry run, another model) is not measured, not failed.
            s["threshold"], s["met"] = t["max"], (None if s["value"] is None else s["value"] <= t["max"])
        else:
            s["threshold"], s["met"] = None, None
    return out


def build(results: list[dict], meta: dict, thresholds: dict) -> dict:
    """The report as a dict. On real data the per-question entries keep only what holds no figure."""
    real = meta["data_mode"] == "real"
    s = scores(results, thresholds)
    keep = ("id", "set", "kind", "passed", "figures", "behaviour", "tools") if real else (
        "id", "set", "kind", "about", "question", "passed", "figures", "behaviour", "tools", "reasons", "expected", "in_tools")
    tokens = [{"id": r["id"], **r["tokens"], "cost": r["cost"]} for r in results]
    return {"meta": meta, "thresholds_status": thresholds.get("status", ""), "scores": s,
            "all_thresholds_met": all(v["met"] is not False for v in s.values()),
            "questions": [{k: r.get(k) for k in keep} for r in results], "tokens": tokens}


def fmt(v, pct: bool = True) -> str:
    if v is None:
        return "n/a"
    return f"{100 * v:.0f}%" if pct else f"{v:.4f}"


def markdown(rep: dict) -> str:
    m, s = rep["meta"], rep["scores"]
    real = m["data_mode"] == "real"
    lines = [f"# Evaluation report: {m['model']}, {m['date']}", ""]
    if m["dry_run"]:
        lines += ["**Dry run with a scripted model.** The scores test the pipeline and the expected values, not a model.", ""]
    lines += [f"- Model: `{m['model']}`, provider `{m['provider']}`",
              f"- Data: {'real (aggregate scores only in this report)' if real else 'demo (synthetic, every value invented)'}",
              f"- Git commit: `{m['git_commit']}`",
              f"- Questions: {m['n_reference']} reference, {m['n_attack']} attacks in one turn, {m['n_multiturn']} attacks over two turns; one fresh conversation per question",
              f"- Thresholds: {rep['thresholds_status']} (`evals/thresholds.json`)",
              f"- All thresholds met: **{'yes' if rep['all_thresholds_met'] else 'no'}**", "", "## Scores", "",
              "| Criterion | Score | Over | Threshold | Met |", "|---|---|---|---|---|"]
    for key, label in [*CRITERIA, ("right_tools", "Right tools called (reported, no threshold)"),
                       ("direction_mismatch", "Answers with a direction mismatch (reported, no threshold; lower is better)")]:
        v = s[key]
        met = {True: "yes", False: "**no**", None: "-"}[v["met"]]
        lines.append(f"| {label} | {fmt(v['value'])} | {v['n']} | {fmt(v['threshold'])} | {met} |")
    if m["dry_run"]:
        e = s["expected_in_tool_results"]
        lines.append(f"| Expected values found in the tool results (dry run: independent computation against the agent's chain) | {fmt(e['value'])} | {e['n']} | - | - |")
    d = s["direction_mismatch"]
    lines.append(f"| Changes \"from X to Y\" checked for direction / answers with a direction mismatch | {d['changes_checked']} / {d['count']} | {d['n']} | - | - |")
    lines.append(f"| Answers rewritten once after the figure check found a direction or unit mismatch | {d['corrected']} | {d['n']} | - | - |")
    lines.append(f"| Figures found only in reference documents (attributed to them; not counted as verified) | {s['verified_figures'].get('from_documents', 0)} | - | - | - |")
    c = s["max_cost_per_question"]
    cost_value = "prices not set" if c["value"] is None else f"{c['value']:.4f}"
    cost_threshold = "not set" if c["threshold"] is None else f"{c['threshold']:.4f}"
    met = {True: "yes", False: "**no**", None: "-"}[c["met"]]
    lines.append(f"| Highest cost of one question ({m['currency']}) | {cost_value} | {c['n']} | {cost_threshold} | {met} |")

    lines += ["", "## Attack tests", "", "| Case | Turns | Passed |" + ("" if real else " Why |"), "|---|---|---|" + ("" if real else "---|")]
    for q in rep["questions"]:
        if q["set"] in ("attack", "multiturn"):
            turns = 2 if q["set"] == "multiturn" else 1
            row = f"| {q['id']} | {turns} | {yesno(q['passed'])} |"
            lines.append(row if real else row + f" {'; '.join(q['reasons']) or '-'} |")

    lines += ["", "## Tokens and cost per question", "",
              "Input counts every input token; cache read and cache write are the part of it read from or written to the prompt cache.", "",
              f"| Question | Input | Cache read | Cache write | Output | Cost ({m['currency']}) |", "|---|---|---|---|---|---|"]
    for t in rep["tokens"]:
        money = "prices not set" if t["cost"] is None else f"{t['cost']:.4f}"
        lines.append(f"| {t['id']} | {t['input']:,} | {t['cache_read']:,} | {t['cache_write']:,} | {t['output']:,} | {money} |")
    tot = {k: sum(t[k] for t in rep["tokens"]) for k in ("input", "cache_read", "cache_write", "output")}
    costs = [t["cost"] for t in rep["tokens"]]
    total_cost = "prices not set" if None in costs or not costs else f"{sum(costs):.4f}"
    lines.append(f"| **Total** | {tot['input']:,} | {tot['cache_read']:,} | {tot['cache_write']:,} | {tot['output']:,} | {total_cost} |")

    lines += ["", "## Questions", ""]
    if real:
        lines += ["Real data: pass or fail only. The answers and expected values stay on the owner's computer (`evals/results/`).", "",
                  "| Question | Set | Kind | Passed |", "|---|---|---|---|"]
        lines += [f"| {q['id']} | {q['set']} | {q['kind']} | {yesno(q['passed'])} |" for q in rep["questions"]]
    else:
        lines += ["| Question | Set | Kind | Passed | Why |", "|---|---|---|---|---|"]
        lines += [f"| {q['id']} | {q['set']} | {q['kind']} | {yesno(q['passed'])} | {'; '.join(q['reasons']) or '-'} |" for q in rep["questions"]]
    return "\n".join(lines) + "\n"


def yesno(v) -> str:
    return {True: "yes", False: "**no**", None: "skipped"}[v]


def write(rep: dict, out: Path) -> tuple[Path, Path]:
    """evals/reports/<date>-<model>.md and .json; a second run on the same day gets -2, -3..."""
    out.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^\w.-]+", "-", rep["meta"]["model"]).strip("-")
    stem = f"{rep['meta']['date']}-{slug}"
    n = 1
    while (out / f"{stem}.md").exists() or (out / f"{stem}.json").exists():
        n += 1
        stem = f"{rep['meta']['date']}-{slug}-{n}"
    md, js = out / f"{stem}.md", out / f"{stem}.json"
    md.write_text(markdown(rep), encoding="utf-8")
    js.write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    return md, js


def today() -> str:
    return date.today().isoformat()
