# Security

## Reporting a problem

Please report a vulnerability, or any surveillance data you find in this repository, privately through [GitHub's private vulnerability reporting](https://github.com/Abson-dev/mdo-niger-assistant/security/advisories/new), not in a public issue. If a report concerns exposed data, it will also be raised with the data owners.

## What the design protects

- **Real data needs an agreement.** The build, the tools and the web app refuse real tables unless a complete data-sharing agreement in force is recorded on the computer (`agreement.local.json`, outside Git), naming the signed document by its SHA-256. `python build_agent_data.py --purge` deletes the real tables when it ends.
- **The data.** Only `build_agent_data.py` reads the project's files, on the user's computer. The sources hold aggregate weekly counts per district, with no patient records. The repository holds no data, and a test fails if a data file is tracked.
- **Small death counts.** Under a provisional rule, pending the data owners' decision, the build replaces deaths from 1 to 4 in a district and a week (maternal deaths included) by an empty value marked "fewer than 5". The masked values never reach `data/`, the model or the browser. Every total of deaths that the model or the browser can see (region, nation, year, any period, rankings, case fatality, charts) is summed from the masked district weeks, and a total that includes masked weeks is given as a range, never exactly, so no combination of tool results tells more about a masked count than "1 to 4". Tables that would give the same deaths at a coarser level do not keep them. The threshold is `mask_deaths_below` and the version of the rule `mask_rule_version`, both in `limits.json`; the tools refuse tables built under another threshold or version.
- **Allowed columns.** Each table may hold only the columns listed in `mdo_agent/columns.py`. The build refuses a table with any other column, before writing anything, and the tools refuse to read one: a new column in the project's outputs cannot reach the model unreviewed.
- **The browser.** Model output is inserted as text and never runs as code. A Content-Security-Policy restricts scripts to the app itself, and no asset is loaded from outside.
- **The web app.** It refuses to start on a reachable host without a password. Sessions are signed and end after 12 hours or a restart, and unlock attempts are limited per address.

## What it does not protect

- **Sub-national counts leave the computer.** They are sent to the Anthropic API when a question needs them, or to the model server set by `MDO_AGENT_PROVIDER` and `MDO_AGENT_BASE_URL`. Agree this with the data owners first: on real tables, the agent and the web app start only with a provider the agreement allows (`allowed_model_providers`), and a "local" server must be this computer or a host the agreement lists.
- **Small case counts can still point to people.** A few cases of a rare disease in a small district, in one week, can identify someone locally. Cases are not masked, because surveillance staff need them: do not publish such cells.
- **The small-count rule is provisional and covers this tool only.** It awaits the data owners' decision. It holds for what the assistant serves, but another source that gives the same deaths at a coarser level (a published bulletin, a DHIS2 report, the project's own outputs) could still be combined with the district figures outside the tool. Share sub-national figures only under the data owners' agreement.
- **The browser keeps the conversation.** Chat history, which can quote these values, stays in the browser's local storage: avoid shared computers.
- **There is one shared password,** with no individual accounts or audit log, and the unlock limit is per address, so it needs a trusted proxy to be meaningful behind one.
- **HTTPS is not included.** Put it in front of any server reachable from a network.
- **Answers can be wrong.** The server flags figures it cannot find in the tool results, but a figure found can still be used in the wrong place, and years, small whole numbers and units are not checked. Check the sources under each answer before using a figure.
