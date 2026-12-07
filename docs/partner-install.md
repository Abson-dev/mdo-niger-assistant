# Running the assistant fully on a partner's premises

How a partner can run the MDO Niger assistant without sending any data outside its own network, with a model served on its own machine.

> **No local model has been tested with this assistant yet.** The provider layer is tested offline against a fake server, not against a real local model. The quality of the answers with a local model (right figures, cautions, refusals, resistance to attacks) is unknown until the evaluation in [`evals/`](../evals/) is run with it, and its report committed. Do not use a local model on real data before that.

## What runs where

| Part | Where it runs | What it holds |
|---|---|---|
| The project's pipeline ([msf-mdo-niger](https://github.com/Abson-dev/msf-mdo-niger)) | The partner's analysis computer | The surveillance workbooks and their processed tables |
| `build_agent_data.py` | The same computer | Reads the project's outputs, writes the aggregate tables to `data/` (masked small death counts, allowed columns only) |
| The assistant (web app or `ask.py`) | The same computer, or a server on the partner's network | Reads `data/` only; sends the question, the instructions and the tool results to the model |
| The model server | A machine on the partner's network, with a GPU | Receives the question, the instructions and the tool results; keeps nothing if configured so |
| The browser | Users' computers | Nothing: the chats are kept per account by the web app, in its state folder |

With a local model nothing leaves the partner's network: the aggregate tables, the tool results and the answers stay on its machines.

## Hardware

A local model must call tools reliably and follow long instructions. As an order of magnitude, not a tested requirement:

| Model size class (open weights, with tool calling) | GPU memory, 4-bit quantized | Computer memory |
|---|---|---|
| About 30 billion parameters | 24 GB | 32 GB or more |
| About 70 billion parameters | 48 GB (one or two GPUs) | 64 GB or more |

Smaller models run on less but are more likely to miss a tool call, a caution or a refusal. The assistant itself needs little: Python 3.11, a few hundred MB of memory, any recent CPU. Each question takes a few model replies (at most 12), so answer time depends mostly on the model server.

## Software

- The assistant: Python 3.11 with the pinned packages of `requirements.txt` (or `conda env create -f environment.yml`).
- A model server with an OpenAI-compatible Chat Completions endpoint that supports tools (function calling), for example Ollama, the llama.cpp server or vLLM. Check that its version supports tool calls for the chosen model.
- Chrome, Edge or Firefox for the web app.
- HTTPS in front of the web app if it is reachable from other computers.

## Network

- The assistant reaches the model server at its base URL (for example `http://127.0.0.1:11434/v1` on the same machine, or `http://gpu-server.lan:8000/v1` on the network). Nothing else is needed: no internet access, no outside asset (the web app serves its own scripts).
- Keep the model server reachable only from the assistant's machine, or behind the partner's firewall.
- The web app listens on `127.0.0.1` by default; on a server set `HOST` and `MDO_AGENT_SECURE_COOKIE=true` and put HTTPS in front. Everyone signs in with a personal account created with `manage_users.py`.

## Configuring the provider

Environment variables (see the README for all settings):

```bash
export MDO_AGENT_PROVIDER=openai_compatible
export MDO_AGENT_BASE_URL=http://127.0.0.1:11434/v1     # the model server's address, up to /v1
export MDO_AGENT_MODEL=<the model id the server exposes>
export MDO_AGENT_TIMEOUT=170                           # seconds for one reply; at most 180 per question in limits.json
# only if the server needs a key: the NAME of the variable that holds it
export MDO_AGENT_API_KEY_ENV=LOCAL_MODEL_KEY
```

On Windows PowerShell: `$env:MDO_AGENT_PROVIDER="openai_compatible"`, and so on.

Then build the tables and start the assistant as in the README (`python build_agent_data.py`, then `python web/app.py` or `python ask.py "..."`).

## The data-sharing agreement

Real tables are used only while the agreement is recorded in `agreement.local.json`, and only with a provider it allows:

```json
"allowed_model_providers": ["local"],
"local_model_hosts": ["gpu-server.lan"]
```

- `"local"` allows a model server on this computer (`localhost`, `127.0.0.1`, `::1`) or on a host listed in `local_model_hosts`.
- `"anthropic"` allows the Anthropic API. An agreement without the list covers the Anthropic API only, as before.
- Any other server is refused: the build still works, but the tools, the web app and `ask.py` refuse to start on real tables.

## Before using it on real data

1. Run the evaluation with the local model on the demo data (`python evals/run_evals.py`, with the provider configured as above), commit its report, and compare it with the thresholds set in advance.
2. If it meets them, run it on the real data on the partner's computer (`--data real`); the report holds aggregate scores only.
3. Update the agent card with the model, the provider and the results.
