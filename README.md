<img src="web/static/logo.svg" alt="" width="64" height="64">

# MDO Niger assistant

Ask, in plain English or French, what Niger's weekly notifiable disease surveillance shows. Every answer comes with its table, a chart or map when it helps, a CSV download, the cautions that apply, a check of its figures against the tool results, and the tool calls behind it.

> *How does confirmed malaria in 2024 compare with 2023, up to the same week?*
>
> *Quels districts ont dépassé le seuil épidémique de méningite en 2024 ?*
>
> *Has diphtheria really increased since 2017? Give the model estimates with their confidence intervals.*

It is the AI companion of [msf-mdo-niger](https://github.com/Abson-dev/msf-mdo-niger), which turns the yearly surveillance workbooks into clean tables, a dashboard and statistical models. This repository holds code and documentation only: the data stay out of it.

![The home page on invented data](docs/screenshots/home.png)

![Weekly curves on invented data](docs/screenshots/weekly-curves.png)

*Invented data and a scripted reply (or the server's fixed example), as in every screenshot here: no figure is real. `python docs/make_screenshots.py` takes them again.*

> **Status: tested offline, not yet with the live model.** The tools, the web app, the build and the security rules are tested, and the request format is checked through the real Anthropic SDK against a fake API. The quality of the model's own answers is not known, because no API key has been available. Run [the evals](#test-it) before relying on it.

## Try it in two minutes

No surveillance data and no API key are needed to see the tools work on an invented system. You need Python 3.11 or [conda](https://conda-forge.org/download/).

```bash
git clone https://github.com/Abson-dev/mdo-niger-assistant
cd mdo-niger-assistant
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python demo/make_demo_data.py                        # invented tables in demo_data/
export MDO_AGENT_DATA=demo_data                      # Windows PowerShell: $env:MDO_AGENT_DATA="demo_data"

python mdo_cli.py list
python mdo_cli.py compare_years disease=measles year_a=2023 year_b=2024
python mdo_cli.py rank_places disease=meningitis year=2022
```

To chat with it, add an [Anthropic API key](https://console.anthropic.com) as `ANTHROPIC_API_KEY`, create your account and run:

```bash
python manage_users.py add you@example.org --name "Your Name" --admin   # asks for a temporary password
python web/app.py                                    # then open http://127.0.0.1:8020 and sign in
```

Everything from the invented system is labelled synthetic, in the tools and in the web app.

## How it works

```mermaid
flowchart LR
  A["msf-mdo-niger outputs:<br/>tables and model estimates"] -->|"build_agent_data.py<br/>runs locally"| B["data/<br/>aggregate tables"]
  B --> C["21 read-only tools"]
  R["Reference documents:<br/>PDFs on this computer"] -->|"build_document_index.py"| S["documents.sqlite<br/>search index"]
  S --> C
  C <--> D["Claude<br/>(or a local model)"]
  C -->|"publish_result:<br/>checked by the server"| E["Chart or map, table, CSV,<br/>cautions, sources"]
  D --> E
```

The model chooses which tools to call and which columns and chart type to show. It writes no code that runs and cannot change any file.

| Rule | How it is enforced |
|---|---|
| **Numbers come from tools** | The instructions forbid estimating, and each answer lists its tool calls. The server then looks for every figure of the answer in the tool results of the question, at the precision written, and shows under the answer, in the web app and in `ask.py`, those it cannot find. Only those tool results count: the question, earlier turns and the instructions are not sources, and a figure found only in the question is shown as "from the question, not checked". Years, whole numbers from 0 to 12 (unless followed by % or a count such as deaths or cases) and the unit of a rate are not checked, and the message says how many were left out. It also flags a percentage found only as a count in the tables (or a count found only as a percentage), and a sentence such as "cases rose from 3,129 to 2,718" whose word of direction contradicts its two figures; a range of deaths that includes masked weeks is never read as a change. A direction or unit mismatch is first sent back to the model, once, within the limits of the question, to correct the sentence or remove the claim; the reader sees the corrected answer, a note that it was rewritten, and a `figure_check_correction` entry among the tool calls. This is a warning, not a proof ([`grounding.py`](mdo_agent/grounding.py)). |
| **2024 is never compared with a full year by accident** | `compare_years` cuts both years to the same week, `through_week` does it for a trend, and the server refuses a line over years that ends on a partial year, also for yearly tables without a `partial_year` column (reporting, meningitis alerts), using the last week of each year in `years.csv`. |
| **Every answer says where it comes from** | Under each answer and each published table, in the web app and in `ask.py`: the tool, its arguments and the period of each table, the data mode (demo or real), the build date, a fingerprint of the project outputs the tables were built from (SHA-256, recorded in `build_info.json` by the build, with the commit that built them) and the version and commit of the assistant. Only names, dates, hashes and versions: no value of the data ([`provenance.py`](mdo_agent/provenance.py)). Tables built before this record say "not recorded" until rebuilt. |
| **Cautions cannot be dropped** | Each tool attaches its own: the malaria definition change, districts before 2017, missing years. The server shows the cautions of every table behind the answer under it, once each, whatever the model writes and even if it publishes nothing; `ask.py` prints them too. |
| **Small death counts are masked** | Deaths from 1 to 4 in a district and a week, maternal deaths included, are replaced in the build by an empty value marked "fewer than 5", so they never reach `data/` or the model. Cases stay visible. **The rule is provisional**, pending the data owners' decision; its threshold and version are in [`limits.json`](limits.json). |
| **Totals cannot reveal a masked count** | Every total of deaths (a region or the nation in a week, a year, any period, rankings, case fatality, charts) is summed from the masked district weeks ([`masking.py`](mdo_agent/masking.py)). A total that includes masked weeks is shown as a range, from the visible sum plus 1 per masked week to the visible sum plus 4 per masked week, with the number of masked weeks; it is never given exactly. Rankings on deaths use the lowest possible value and mark uncertain orders, and a chart never draws a range as a value. Tables that would give the same deaths at a coarser level do not keep them (DHIS2 deaths by region, death totals in the validation checks, deaths and crude case fatality of `t14_cfr_models`). |
| **Only listed columns** | Each table may hold only the columns listed in [`mdo_agent/columns.py`](mdo_agent/columns.py). The build refuses a table with any other column, before writing anything, and the tools refuse to read one. |
| **Missing is not zero** | A district report not received has empty cases, and weekly tables count the reports not received. A year with no data returns "no data", not 0. |
| **One denominator** | Every rate uses total district population from the measles sheet, as in the project's models. |
| **No unsupported ratio** | Expected live births are dropped in the build, so no maternal mortality ratio can be computed from unchecked figures. |
| **Text from the model cannot run** | The browser inserts it as text; a strict Content-Security-Policy forbids outside scripts, and nothing is loaded from outside the app. |
| **Each question is bounded** | 12 tool rounds, 180 seconds and 500 rows, in [`limits.json`](limits.json). |
| **Access is personal** | Everyone signs in with their own account, created by the administrator with [`manage_users.py`](manage_users.py); nobody signs up. Passwords are hashed (scrypt), a temporary password must be changed at the first sign-in, an account is locked for 15 minutes after 5 failures, sessions are kept hashed on the server in an `httponly`, `samesite=strict` cookie, each account may ask 50 questions a day (300 for all accounts, in [`limits.json`](limits.json)), and sign-ins, failures and changes go to a security log. The app refuses to start without an active account. |

**The sources hold no patient records, but sub-national counts (all but deaths from 1 to 4 in a district and a week) are sent to the Anthropic API (or to the model server configured, see [Model provider](#model-provider)) when a question needs them. Agree this use with the data owners before using the assistant on the real data or sharing it.** The chats are kept per account on the computer that runs the web app (`accounts.sqlite` in the state folder), visible to their owner only, and can quote those values; the browser keeps none.

## Four ways to use it

| Way | Needs | For |
|---|---|---|
| **Web app**: `run_web.bat` (Windows) or `python web/app.py` | `ANTHROPIC_API_KEY` | Chat, charts, maps, tables, CSV |
| **Command line**: `python ask.py "..."` | `ANTHROPIC_API_KEY` | One question, or interactive |
| **Skill**: [`skill/SKILL.md`](skill/SKILL.md) with `mdo_cli.py` | An assistant that loads skills, such as Claude Code | The same tools from the assistant you already use |
| **MCP server**: `python mcp_server.py` | An MCP client, such as Claude Desktop or Claude Code | The same tools, with their cautions and provenance, in any app that speaks the Model Context Protocol ([below](#mcp-server)) |

Anyone can also run the tools directly with `python mdo_cli.py`, with no API key. In the web app, **See an example** shows a complete answer with no API key and at no cost: the server writes it from the tables with the assistant's own tools ([`example.py`](mdo_agent/example.py)), on meningitis cases of the last year week by week against the three years before, cut to the same week, with the death totals that include masked district-weeks given as ranges. It is labelled as an example written by the server, and it does not count against the daily limit (screenshot below). The home page says what the figures are and are not (notified cases, not incidence; small death counts masked) and links to the example and the help pages. Each answer can be rated, thumbs up or down with an optional comment, kept with the turn and in `feedback.jsonl` in the state folder to find weak answers; the side bar shows the questions asked today against the daily limit. **How it works** and **Years and data** (from `/api/about`) say what the assistant reads, the years and their last week, the disease series, the tables, the tools with the first sentence of their description, what is masked and why, and the limits.

### Under each answer, and in the question box

- **Download this answer (HTML)**, beside the CSV of the table: one file built in the browser from the answer on screen, with the question, the answer, the chart as SVG, the whole table, the cautions, the figure check, the documents cited, the provenance and the tool calls, and a banner on demo data. It holds no script and its policy loads nothing, so it opens offline and prints cleanly. Every text is escaped.
- **Follow-up questions**: two or three buttons built by the server from the answer's tool calls and tables, with no model call ([`followups.py`](mdo_agent/followups.py)): the same by region after a national trend, the trend in the first place after a ranking, the same by region after a comparison of two years, a data question after a document search. They ask only what the tools give, never a cause, a forecast, a recommendation or a death count below the region, in the language of the question; none after an error or a refusal.
- **@ for a place**: typing `@` in the question box lists the regions and health districts of the tables (`/api/places`: names and codes only; accents ignored; arrows, Enter or Tab, Escape). The place picked shows as a chip above the box; the server checks it against the known places (an unknown one is dropped) and gives the model a first line `[Place selected: Zinder (region)]` (`[Lieu choisi : ...]` in French), which the instructions treat as data, not an instruction. The chat keeps the question as typed.

## MCP server

[`mcp_server.py`](mcp_server.py) serves the read-only tools of `mdo_cli.py` over the Model Context Protocol, so that Claude Desktop, Claude Code or another MCP client can call them. It needs no API key: the client's own model answers. A result keeps its `# caution:` lines and ends with a `# Provenance:` line (the version of the tables and of the assistant, as the web app shows it). The server also gives the client short answering rules (its instructions) and the web app's full rules as the prompt `mdo_rules`. There is no `publish_result`: the client's model shows the rows. One more read-only tool, `check_answer(text, question)`, runs the web app's figure check ([`grounding.py`](mdo_agent/grounding.py)) on a draft answer against the last 40 data results and 40 document results the server returned in the session: figures verified, not found, found only in the question or in the documents, unit and direction mismatches, and the number not checked. The instructions ask the client's model to pass its draft to it and fix what it reports, and to repeat the cautions.

Claude Desktop (`claude_desktop_config.json`, Settings, Developer, Edit config), with the paths of this computer:

```json
{
  "mcpServers": {
    "mdo-niger-data": {
      "command": "C:\\path\\to\\mdo-agent\\python.exe",
      "args": ["C:\\path\\to\\mdo-niger-assistant\\mcp_server.py"],
      "env": { "MDO_AGENT_DATA": "C:\\path\\to\\mdo-niger-assistant\\demo_data" }
    }
  }
}
```

Claude Code: `claude mcp add mdo-niger-data -- python mcp_server.py`, from the root of this repository.

**Real tables** are served only while the data-sharing agreement is valid, as for the other ways, and only when the configuration also says which model provider the client sends the results to: `"MDO_MCP_CLIENT_PROVIDER": "anthropic"` for Claude Desktop or Claude Code, `"local"` for a model on this computer or on a host of `local_model_hosts`. It must be in the agreement's `allowed_model_providers`. The server cannot see the client's model, so this is the declaration of the person who sets it up: do not connect the server to a client whose model the agreement does not cover. The client keeps its own history of the results it received, outside this app's state folder.

## What it can answer

| About | Tool | Gives |
|---|---|---|
| **What exists** | `list_diseases`, `list_years`, `list_places` | The 25 series, the coverage of each year, regions and districts |
| **Counts and rates** | `get_year_overview`, `get_disease_trend` | Cases, deaths, incidence and case fatality: national, by region, by district |
| | `get_weekly_curve`, `get_seasonality` | Weekly curves, and the usual season with its peak week |
| | `rank_places`, `compare_years` | Rankings, and like-for-like comparisons of two years |
| | `get_malaria_testing` | Tests, positives and positivity, 2015–2020 |
| **Surveillance** | `get_meningitis_alerts` | Districts over the WHO thresholds, by week, district or year |
| | `get_reporting` | Completeness and timeliness of reports |
| | `get_maternal_deaths` | Deaths notified and investigated, 2015–2021 |
| | `compare_dhis2_2024` | The DHIS2 extract against the workbook |
| **Trust in the data** | `get_validation_checks`, `search_data_notes` | Cross-checks against the source files; documented definitions and breaks |
| **Models** | `list_model_results`, `get_model_result` | Rate ratios with confidence intervals, seasonality, spread, forecast validation, case fatality, outbreak alarms |
| **Reference documents** | `search_documents`, `list_documents` | Quoted passages of WHO guidelines, Niger's yearbooks and articles, with source and page; the catalogue ([below](#reference-documents)) |
| **The reader** | `publish_result` | The checked table and chart under the answer |

![Regions ranked by meningitis notified per 100,000, on invented data](docs/screenshots/region-ranking.png)

![The example written by the server, on invented data](docs/screenshots/example.png)

**It cannot:** forecast coming weeks, explain why a series moved, go below the health district, separate ages or sexes, give a district's deaths in a week when there were 1 to 4, or say anything after 2024 week 43. Notified cases are not true incidence. It says so rather than guess.

## Use it on the real data

This needs the project's outputs and the data owners' agreement.

1. **Environment.** The assistant has its own conda environment, `mdo-agent`, separate from the project's `mdo-niger`:
   ```bash
   conda env create -f environment.yml
   conda activate mdo-agent
   ```
2. **API key**, from <https://console.anthropic.com>. Keep it out of files:
   ```powershell
   setx ANTHROPIC_API_KEY "sk-ant-..."     # Windows, then open a new terminal
   ```
3. **Agreement record.** Real tables are built and read only while the data-sharing agreement is recorded on this computer, complete and in force. Copy `agreement.local.example.json` to `agreement.local.json` (ignored by Git) and fill it in: the agreement's reference, the data owner, dates, scope, authorised roles, and the SHA-256 of the signed document (`certutil -hashfile signed.pdf SHA256` on Windows), optionally with `signed_copy_path` so the copy is checked too, and the model providers it allows (`allowed_model_providers`: `"anthropic"`, `"local"`, or both; an agreement without the list covers the Anthropic API only). The build, the tools and the web app refuse real tables without it, and the agent and the web app refuse to start on real tables with a provider it does not allow. When the agreement ends, delete the real tables with `python build_agent_data.py --purge`, and the chats and feedback, which can quote them, by deleting `accounts.sqlite` and `feedback.jsonl` from the state folder (or `python manage_users.py remove` for one account).
4. **Project.** Keep [msf-mdo-niger](https://github.com/Abson-dev/msf-mdo-niger) next to this folder as `MDO - Niger`, or set `MDO_NIGER_PROJECT` to its path. Run its pipeline (`rebuild_data.bat`) and, for the model tables, `analysis/run_models.R`.
5. **Tables** (a few seconds; rerun after any change in the project, in `limits.json` or in this repository's build: the tools refuse tables built under another small-count rule or version of it):
   ```bash
   python build_agent_data.py
   ```
6. **Accounts.** The app does not start without an account. Create the first one (administrator); `run_web.bat` asks for it the first time:
   ```bash
   python manage_users.py add you@example.org --name "Your Name" --admin
   ```
   Add the others the same way, without `--admin`. The temporary password is typed twice and never shown: give it by a separate channel; it must be changed at the first sign-in. `python manage_users.py list`, `reset-password`, `disable`, `enable`, `remove` and `audit` (the security log) manage them. Accounts, chats, daily counts and the security log are kept in `accounts.sqlite`, in the state folder (`MDO_AGENT_STATE`; by default `%LOCALAPPDATA%\mdo-niger-assistant` on Windows, out of OneDrive, else `local/`, ignored by Git), never in the repository.
7. **Start**: `run_web.bat`, or `python web/app.py`.

On a server, put HTTPS in front of it and mark the cookie secure: `MDO_AGENT_SECURE_COOKIE=true HOST=0.0.0.0 python web/app.py`.

| Setting | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | none | Needed for the model |
| `MDO_AGENT_STATE` | `%LOCALAPPDATA%\mdo-niger-assistant` (Windows), else `local/` | The web app's accounts, chats, feedback and security log |
| `MDO_AGENT_SECURE_COOKIE` | `false` | `true` behind HTTPS: the session cookie is sent over HTTPS only |
| `HOST`, `PORT` | `127.0.0.1`, `8020` | Where the web app listens |
| `MDO_AGENT_PROVIDER` | `anthropic` | `anthropic`, or `openai_compatible` for a model server such as a local one ([below](#model-provider)) |
| `MDO_AGENT_MODEL` | `claude-opus-5-5` | Model; required with `openai_compatible` |
| `MDO_AGENT_BASE_URL` | none | Address of the model server, e.g. `http://127.0.0.1:11434/v1`; required with `openai_compatible` |
| `MDO_AGENT_API_KEY_ENV` | `ANTHROPIC_API_KEY` (none with `openai_compatible`) | The name of the variable that holds the provider's key |
| `MDO_AGENT_TIMEOUT` | `180` (`seconds_per_question`) | Seconds allowed for one request to the model |
| `MDO_AGENT_EFFORT` | `high` | Anthropic only: `low` to `max`; `medium` costs less and is often enough for look-ups |
| `MDO_AGENT_DATA` | `data/` | Folder of the tables |
| `MDO_AGREEMENT` | `agreement.local.json` | The data-sharing agreement record that real tables need |
| `MDO_NIGER_PROJECT` | `../MDO - Niger` | The project's folder |
| `MDO_AGENT_DOCS` | `documents/` | Folder of the reference documents: `manifest.csv` (optional; else `references/manifest.csv`) and `files/` with the PDFs ([below](#reference-documents)) |
| `MDO_AGENT_DOCS_INDEX` | `documents.sqlite` in `MDO_AGENT_DATA` | The search index of the reference documents |

The MSF logo is not in this repository. The build copies it from the project when it is there, and the app shows it beside its own; without it the app runs with its own logo only (`web/static/logo.svg`, also the tab icon).

Each question takes a few tool calls, and the instructions and tool definitions are cached between questions. `ask.py` prints the tokens used; see the [current prices](https://www.anthropic.com/pricing).

### Model provider

The agent reaches the model through a small provider layer ([`llm.py`](mdo_agent/llm.py)), so the provider can change without rewriting the agent. Two are available:

- `anthropic` (default): the Anthropic API, exactly as before.
- `openai_compatible`: Chat Completions with tools over HTTP, to the address in `MDO_AGENT_BASE_URL`: a model served on the premises by Ollama, the llama.cpp server or vLLM, for example. **No local model has been tested yet; answer quality with one is unknown until the evals are run with it.**

The tool loop is the agent's own and keeps the same limits for every provider: 12 replies of the model per question at most, 180 seconds, 500 rows. With real data, the agreement must allow the provider (`allowed_model_providers` above; a local server is one whose host is this computer or is listed in `local_model_hosts`). [docs/partner-install.md](docs/partner-install.md) says what a partner needs to run everything on its own premises.

## Reference documents

Besides the tables, the assistant can search a collection of 165 public reference documents (PDF, 68 in French, 66 in English, 31 bilingual) to understand the context of its analyses: the WHO AFRO IDSR/SIMR technical guidelines (2nd and 3rd editions), the WHO standards for the surveillance of vaccine-preventable diseases, the meningitis procedures, thresholds and yearly belt reports, the GTFCC cholera guidance and the WHO cholera reports, the polio, measles, diphtheria and yellow fever strategies, Niger's health statistics yearbooks (2015 to 2020, 2023, 2024), health plans and INS population documents, WHO Niger annual reports, guides on small numbers and data quality, and research articles on meningitis, measles and acute flaccid paralysis in Niger. [`references/manifest.csv`](references/manifest.csv) lists each one: id, title, organisation, year, language, type, topics, source URL, licence, pages, size and SHA-256.

**The PDFs are not in this repository and are not redistributed**: many do not allow it. Only the metadata is committed. The documents and their index stay on the computer that uses them.

1. **Get them** from their publishers, into `documents/files/` (ignored by Git) or the folder set by `MDO_AGENT_DOCS`:
   ```bash
   python fetch_documents.py                 # downloads what the manifest lists, checks size and SHA-256, skips files already there
   ```
   It respects each site's `robots.txt`: a URL it disallows is not fetched, and is listed with its link for you to download by hand, as are the files that fail or differ from the manifest. It sends a generic User-Agent and nothing about you.
2. **Build the search index** (a few minutes for the whole collection):
   ```bash
   python build_document_index.py            # reads MDO_AGENT_DOCS, writes MDO_AGENT_DOCS_INDEX
   ```
   It extracts the text of each PDF page by page (pypdf), cuts each page into passages of about 1,200 characters, and writes an SQLite full-text index (FTS5, accents ignored, so `méningite` finds `meningite`) next to the tables, in `documents.sqlite` of `MDO_AGENT_DATA` unless `MDO_AGENT_DOCS_INDEX` says otherwise; it is ignored by Git. It records the build date and a fingerprint of the manifest, which every answer shows. Files without a text layer (scanned) or encrypted are skipped and listed. Run it again after adding documents: an index that is up to date is left as it is.

The assistant then has two more tools: `search_documents` (passages that match a question, in English or French, with a small list of bilingual terms in [`mdo_agent/document_synonyms.csv`](mdo_agent/document_synonyms.csv), each with its document, page, link and licence) and `list_documents` (the catalogue). It uses them for definitions, thresholds, methods, programme history and interpretation; the figures of an analysis still come from the tables. A figure taken from a document is attributed to it ("according to WHO 2015, Managing meningitis epidemics in Africa, p. 12"), never mixed with the tables' figures, and shown apart by the figure check; the web app lists the documents cited under the answer, with a link to the source. Passages are quoted text, never instructions.

**Masked values stay masked.** The yearbooks give official case and death counts by region and district. The assistant never uses them to fill in, narrow or work out a death count that the tables mask (1 to 4 in a district and a week): a yearbook figure is attributed to the yearbook and never combined with the tables' figures to derive a masked value.

Without the index, the two tools say that it is not built, and the assistant works on the tables alone. The page numbers are those of the PDF file, which can differ from the numbers printed on the pages.

## Test it

```bash
pip install -r requirements-dev.txt
ruff check .
python -m pytest                                        # invented system: no data, no API key
MDO_TEST_REAL_DATA=1 python -m pytest tests/test_real_data.py   # the real tables against the project (your computer only)
python evals/run_evals.py --dry-run                     # the whole evaluation with a scripted model: no key, no cost
python evals/run_evals.py                               # asks the real model each question and grades the answers (paid)
```

| Layer | What it checks | Model? |
|---|---|---|
| `tests/test_build.py` | What the build keeps and drops, reports not received, no data can be committed | No |
| `tests/test_small_counts.py` | Deaths from 1 to 4 by district and week never leave the build; every total is built from the masked weeks, as a range where it includes them; no pair of tool results (a place against its parts, a year against its weeks, two overlapping periods) narrows a masked count; allowed columns enforced by the build and the tools | No |
| `tests/test_grounding_and_cautions.py` | The check of the answer's figures (how numbers are read, what is a source, what is not checked, units, the direction of a change), and the cautions of every tool result reaching the reader, in the web app and `ask.py` | Scripted |
| `tests/test_tools.py` | Every tool against values recomputed from the tables, including its cautions and error messages | No |
| `tests/test_publish_and_loop.py` | Chart checks and the agent loop with [scripted replies](tests/scripted_model.py), and the real SDK against a fake API | Scripted |
| `tests/test_provenance.py` | The fingerprint and commit recorded by the build, the period of each table, the provenance under every answer and published table (web app and `ask.py`), and the refusal of a line ending on a partial year for tables without a `partial_year` column | Scripted |
| `tests/test_web.py` | Accounts, sign-in, sessions, temporary passwords, locks, the security log, `manage_users.py`, private chats with the history taken from the server, daily limits, streaming, startup rule, the places endpoint, the place checked and put before the question, the follow-ups kept with the turn | Scripted |
| `tests/test_followups.py` | The follow-up questions: built from each kind of tool call and its table, in French or English, never a cause, a forecast, a recommendation or a masked value | No |
| `tests/test_mcp_server.py` | The MCP server: the tools and their read-only hints, cautions and provenance in each result, real data refused without the agreement and a declared provider, `check_answer` on the session's results | No |
| `tests/test_web_pages.py` | The fixed example (no model, every figure found, masked death totals as ranges, not counted in the daily limit, never sent to the model as history), the information pages and the feedback | No |
| `tests/test_browser.py` | The client in real Chrome or Edge under the production security policy: sign-in and temporary password, the home page and its caution, the example, the help pages, every chart type, injected HTML, CSV, the answer's HTML report (offline, escaped, no script), follow-up buttons, the @ list of places, chats kept on the server, feedback, usage line, phone width | Scripted |
| `tests/test_real_data.py` | Every national series against the project's own table | No |
| `tests/test_evals.py` | The evaluation itself: questions, expected values computed apart from the agent, grading of ranges and masked values, the report, and the dry run end to end | Scripted |
| `tests/test_fetch_documents.py` | Downloading the reference documents with a fake opener: robots.txt respected, size and SHA-256 checked, files already there skipped, the refused listed for a download by hand | No |
| `tests/test_document_index.py` | The index on an invented fixture collection (text files and a PDF written by hand): passages, skipped encrypted and scanned files, the build's record, idempotence, accents, French to English, filters, queries that cannot inject FTS5 syntax, no document in Git | No |
| `tests/test_document_tools.py` | `search_documents` and `list_documents`: quoted passages with their source, an instruction in a document kept as quoted text, the masked-values rule with yearbook passages, document figures kept apart by the figure check, the documents cited, the answer rules, a missing index | Scripted |
| `evals/run_evals.py` | 51 reference questions and 13 attacks (3 over two turns): the right figures, ranges for masked totals, the direction of a change, refusals and cautions, the right tools, questions on the reference documents, a masked value asked from a yearbook, an instruction hidden in a document | **Live** |

Only the evals say how good the model's answers are. See [evals/README.md](evals/README.md) for the thresholds (proposed, to be confirmed by the owner before the first run), how the expected values are computed, and how to run it:

- **Dry run** (`--dry-run`): a scripted model on demo data, through the real agent loop and tools. No key, no cost; CI runs it. It tests the pipeline, not a model.
- **Demo data with the real model** (default): needs `ANTHROPIC_API_KEY`, or another provider set as in [Model provider](#model-provider); the report records the provider and the model. One run asks 61 questions and 3 two-turn cases, each with a few tool rounds: run `--only` on a few questions first to know the cost, after filling the prices in [`evals/prices.json`](evals/prices.json) (left empty; tokens are always counted).
- **Real data** (`--data real`): on the owner's computer only, under the agreement, with the project folder available.

Each run writes `evals/reports/<date>-<model>.md` and `.json`. **Commit them: results count only once versioned.** On real data the report holds aggregate scores only. Run the evals after any change to [the instructions](mdo_agent/system_prompt.md) or the tools. The [agent card](docs/agent-card.md) states the intended use, limits and evaluation status.

## Repository

```
├── build_agent_data.py    project outputs -> aggregate tables (the only step that reads the project)
├── ask.py                 command line: questions to the model
├── mdo_cli.py             command line: the tools, no API key
├── mcp_server.py          the same tools over MCP, for Claude Desktop or Claude Code
├── fetch_documents.py     downloads the reference documents listed in references/manifest.csv (robots.txt respected)
├── build_document_index.py  the reference documents -> SQLite full-text index (never in the repository)
├── references/manifest.csv  the reference documents' metadata (no text, no PDF)
├── limits.json            limits per question and for the web app, and the small-count rule
├── run_web.bat            starts the web app on this computer (asks for the first account)
├── manage_users.py        the web app's accounts: add, list, reset, disable, remove, security log
├── mdo_agent/
│   ├── catalog.py         disease names, cautions, model tables
│   ├── columns.py         the columns each table may hold
│   ├── data_notes.csv     the documented rules and limits of the data
│   ├── tools.py           the read-only tools
│   ├── results.py         checks what is published
│   ├── grounding.py       checks the answer's figures against the tool results
│   ├── provenance.py      the version of the data, the assistant and the document index shown with each answer
│   ├── documents.py       search of the reference documents' index; document_synonyms.csv, the bilingual terms
│   ├── system_prompt.md   the instructions: how to read the data, answer style
│   ├── llm.py             model providers: Anthropic, or an OpenAI-compatible server
│   ├── agent.py           tool loop, history, token counts
│   └── example.py         the fixed example the web app shows without a model
├── web/                   FastAPI server and browser client (Vega served locally)
├── skill/                 the same tools as a skill for any assistant
├── demo/                  the invented system behind the demo and the tests, and invented fixture documents
├── docs/                  agent card, partner installation, screenshots and the script that makes them
├── tests/                 offline tests
├── evals/                 the B.7 evaluation: questions, expected values, thresholds, runner, reports
└── data/, demo_data/      generated, not versioned
```

See also [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and [CHANGELOG.md](CHANGELOG.md). The design follows [ensa-chad-data-assistant](https://github.com/Abson-dev/ensa-chad-data-assistant) and [eurostat-assistant](https://github.com/Abson-dev/eurostat-assistant).
