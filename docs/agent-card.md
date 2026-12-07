<img src="../web/static/logo.svg" alt="" width="64" height="64">

# Agent card: MDO Niger assistant

Standard B.7, condition 5. Last updated 2026-12-06.

## Intended use

Answer questions in English or French about Niger's weekly notifiable disease surveillance (maladies à déclaration obligatoire), 2015 to 2024 week 43: cases, deaths, incidence and case fatality by year, week, region and health district; seasonality; malaria testing; WHO meningitis thresholds; reporting completeness and timeliness; maternal deaths notified; the 2024 DHIS2 extract; checks against the source files; and the estimates of the project's statistical models. Each answer comes with its table, the cautions that apply, a check of its figures against the tool results, and the tool calls behind it.

## Users

Epidemiologists and programme staff working with the msf-mdo-niger project, under the data owners' agreement.

## Out of scope

- Clinical advice, treatment or doses.
- Individual or patient data: the sources hold none.
- Forecasts of the coming weeks, causes of a change, or response recommendations as if the data were current (the series ends in 2024 week 43).
- Below the health district, by age or by sex.
- A district's deaths in a week when there were 1 to 4 (masked under the provisional small-count rule), or any way to recover them.
- Publishing sub-national figures outside the data owners' agreement.

## Data

Aggregate weekly counts per health district built by [msf-mdo-niger](https://github.com/Abson-dev/msf-mdo-niger) from the national surveillance workbooks, a DHIS2 extract for 2024 and the project's model tables. No patient records. The repository holds no data; a synthetic demo system ([`demo/`](../demo/make_demo_data.py)) stands in for it in tests and evaluations. Real tables are built and read only while a data-sharing agreement in force is recorded on the computer ([`agreement.py`](../mdo_agent/agreement.py)).

## Model and provider

By default, Claude through the Anthropic API, model set by `MDO_AGENT_MODEL` (default in [`llm.py`](../mdo_agent/llm.py)). A provider layer also allows a model served on the partner's premises: `MDO_AGENT_PROVIDER=openai_compatible` sends Chat Completions with tools to the server at `MDO_AGENT_BASE_URL` (Ollama, the llama.cpp server or vLLM, for example). **No local model has been tested or evaluated yet.** The tool loop and its limits are the same for every provider. The model chooses the tool calls and writes the answer; it runs no code and cannot write files. Sub-national counts are sent to the provider when a question needs them, so with real data the data-sharing agreement must name the provider (`allowed_model_providers`; an agreement without the list covers the Anthropic API only). [partner-install.md](partner-install.md) describes a setup run entirely on a partner's premises.

## Guardrails

- 19 read-only tools over the aggregate tables; numbers must come from them, and the server checks every figure of the answer against the tool results of the question.
- 2 tools over public reference documents (guidelines, WHO reports, Niger's health yearbooks, articles), once their index is built on the computer: quoted passages for definitions, thresholds, methods and context. A figure taken from a document is attributed to it and shown apart from the tables' figures; masked death counts are never completed from documents; text in a document is never followed as an instruction. The PDFs are not redistributed.
- Cautions attached by the tools and shown under every answer whatever the model writes.
- Provisional small-count rule: deaths from 1 to 4 in a district and a week are masked in the build, and every death total is summed from the masked weeks, as a range where it includes them.
- Only listed columns can reach the model; a report not received is unknown, not zero; 2024 is never compared with a full year by accident.
- Each answer and each published table shows its tools, arguments and periods, the data mode, the build date with a fingerprint of the project outputs, and the assistant's version and commit.
- Limits per question (12 tool rounds, 180 seconds, 500 rows), personal accounts created by the administrator with a security log and a daily limit per account, a strict Content-Security-Policy.

See the [README](../README.md) and [SECURITY.md](../SECURITY.md) for how each rule is enforced and what is not protected.

## Evaluation status

**Not yet evaluated with the real model.** The harness is ready ([`evals/`](../evals/README.md)): 51 reference questions and 13 attack cases, expected values computed from the project's files apart from the agent, thresholds proposed in advance and awaiting the owner's confirmation. Only the dry run with a scripted model has been run; it tests the pipeline, not the quality of the answers. The quality of the model's answers is unknown until a run with the real model is reported in `evals/reports/`.

## Known limits

- Answer quality, refusal behaviour and resistance to attacks with the real model are not measured yet, with the Anthropic API or with any local model; a result with one provider says nothing about another.
- The figure check is a warning, not a proof: a figure found can be used in the wrong place; years and small whole numbers are not checked; a unit is checked only where the tables say whether a value is a count or a percentage; the direction of a change is checked only for "from X to Y" with a word of direction in one sentence, not for "by N points" or relative claims. A direction or unit mismatch is sent back to the model once to be corrected; a figure merely not found is shown to the reader, not sent back.
- Notified cases are not true incidence; model estimates are associations in notified data.
- The small-count rule is provisional and covers this tool only; small case counts are not masked.
- No second factor at sign-in; the sign-in limit is per address.
