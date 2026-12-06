# Changelog

## Unreleased

- **Added:** a provisional small-count rule, pending the data owners' decision. The build replaces deaths from 1 to 4 in a district and a week by an empty value marked "fewer than 5" (`deaths_masked`), in the district weekly table and for maternal deaths, after the regional and national totals are computed; cases are not masked. The threshold is `mask_deaths_below` in `limits.json`. District sums over weeks that include a masked week leave deaths empty. **Breaking for real-data users:** rebuild the tables with `python build_agent_data.py`; the tools refuse tables built before. `maternal_deaths.csv` is replaced by `maternal_deaths_year.csv` and `maternal_deaths_week.csv`.
- **Added:** the allowed columns of every table (`mdo_agent/columns.py`). The build refuses a table with any other column, before writing anything, and the tools refuse to read one.
- **Added:** a check of the answer's figures (`mdo_agent/grounding.py`, adapted from wfp-chad-data-assistant). Every number of the answer is looked for in the tool results of the question; those not found, and those found only in the question, are shown under the answer in the web app and in `ask.py`. `evals/run_evals.py` reads numbers with the same parser.
- **Changed:** the cautions of every tool result of a question are shown under the answer, once each, even when the model publishes nothing, and `ask.py` prints them.
- **Added:** a data-sharing agreement lock (`mdo_agent/agreement.py`). Real tables are built, read by the tools and served by the web app only while `agreement.local.json` records a complete agreement in force, with the SHA-256 of the signed document; `build_agent_data.py --purge` deletes them when it ends. Synthetic tables need nothing. **Breaking for real-data users:** create `agreement.local.json` from the example before the next run.

## 0.1.0 (2026-11-04)

First version, tested offline and not yet with the live model.

- `build_agent_data.py`: aggregate tables from the outputs of msf-mdo-niger; reports not received become unknown; expected live births dropped.
- 19 read-only tools: disease series, weekly curves, rankings, like-for-like comparisons, seasonality, malaria testing, WHO meningitis thresholds, reporting, maternal deaths, DHIS2 2024, validation checks, data notes, model estimates, and a server-checked `publish_result`.
- Cautions attached by the tools and shown to the reader whatever the model writes.
- Web app with the MDO dashboard's colours: chat, charts, region map, CSV, password rule, strict Content-Security-Policy.
- Command line (`ask.py`, `mdo_cli.py`), skill, invented demo system, offline tests including a real browser and the real SDK against a fake API, and 24 live eval questions.
