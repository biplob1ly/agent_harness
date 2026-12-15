# agent_harness

A small, readable reference **agent harness**: everything around the model that turns "an LLM
that can emit text" into "an agent that answers questions with tools, memory and guardrails".
Python standard library only, no framework. The model is swappable (a remote vLLM server, Ollama,
OpenAI, Anthropic, or an offline mock) through one `.env` file.

> New to the idea? Read the companion article: [docs/agent-harness-blog.md](docs/agent-harness-blog.md).

- [Quick start](#quick-start) · [Configure the model](#configure-the-model) · [How it works](#how-it-works)
- [How the evals work](#how-the-evals-work) · [Layout](#layout) · [Extending](#extending) · [Troubleshooting](#troubleshooting)

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/) (it also fetches a suitable Python,
3.9 or newer; tested on 3.9 and 3.12) and, for a real model, network access to an LLM server.
The harness has **no runtime dependencies**; the only optional one is the `anthropic` SDK for that provider.

```bash
# 1. get the code and create the environment (.venv, from pyproject.toml / uv.lock)
git clone https://github.com/biplob1ly/agent_harness.git && cd agent_harness
uv sync                        # add `--extra anthropic` if you will use LLM_PROVIDER=anthropic

# 2. verify the harness itself: 19 checks, offline, deterministic, ~1 second
uv run python evals/run_evals.py

# 3. point it at a model
cp .env.example .env           # then edit; the default block targets the vLLM server below

# 4. ask a question (answers from the bundled knowledge base in data/kb/)
uv run python app.py --ask "What is the refund window for annual plans?" --trace

# 5. or chat interactively
uv run python app.py
```

`uv run` uses the project's `.venv` automatically, so there is nothing to activate. Without uv:
`python3 -m venv .venv && source .venv/bin/activate`, then use `python` in place of `uv run python`
(`pip install anthropic` only if needed).

Expected output of step 4 with a real model (the tool call is shown because of `--trace`):

```
[llm: openai model=gemma-4-31B-it endpoint=http://10.159.195.28:8000/v1] [config: .../.env]
     tool search_kb({'query': 'refund window annual plans'}) -> '[refunds#1] Refund Policy > Annual plans: ...'
bot> Annual plans can be refunded in full within 30 days of purchase [refunds#1]. ...
     [steps=2 tools=['search_kb'] ctx=766/6000 tok, llm_tokens in/out=1371/73]
```

More things to try in the chat: `Remember that my city is Paris` (long-term memory),
`What is (12.5 * 8) + 20?` (calculator), `Our revenue grew from 120 to 150, what is the growth percent?`
(loads a skill, then uses a skill-gated tool), `Compare the Pro and Free rate limits` (delegates to subagents).
No `.env`, or `uv run python app.py --mock`, runs everything offline against the scripted `MockLLM`.

## Configure the model

All model selection lives in `.env` (copy of [.env.example](.env.example); git-ignored). Real environment
variables override the file, so `LLM_NAME=other-model uv run python app.py` is a one-off switch.

| Variable | Meaning |
|---|---|
| `LLM_PROVIDER` | `mock` (default), `openai`, `ollama`, `anthropic` |
| `LLM_ENDPOINT` | Base URL, including `/v1` for OpenAI-style servers |
| `LLM_NAME` | Model name exactly as the server lists it (`curl $LLM_ENDPOINT/models`) |
| `LLM_API_KEY` | Bearer token; any string (`dummy`) if the server has auth disabled |
| `LLM_MAX_TOKENS`, `LLM_TEMPERATURE`, `LLM_TIMEOUT` | Optional (defaults 1024, 0, 120 s) |

Presets:

```bash
# remote vLLM (what .env.example ships with)
LLM_PROVIDER=openai
LLM_ENDPOINT=http://10.159.195.28:8000/v1
LLM_NAME=gemma-4-31B-it
LLM_API_KEY=dummy

# local Ollama (its /v1 endpoint speaks the OpenAI protocol; endpoint and key default sensibly)
LLM_PROVIDER=ollama
LLM_NAME=gemma4:31b

# Anthropic (needs `uv sync --extra anthropic`)
LLM_PROVIDER=anthropic
LLM_NAME=claude-sonnet-5-5
LLM_API_KEY=sk-ant-...
```

`openai` covers anything that implements `POST /chat/completions`: vLLM, Ollama, LM Studio,
llama.cpp, OpenAI, most gateways (`vllm` and `openai-compatible` are accepted aliases).
CLI overrides for a single run: `--mock`, `--provider`, `--model`, `--endpoint`.

Adding another API style means writing one class with a single method,
`complete(system, messages, tools, force_text) -> LLMResponse`, and one branch in
[harness/config.py](harness/config.py) `make_llm`. Nothing else in the harness knows which model is in use.

## How it works

### One user turn

```mermaid
flowchart TD
    U[User message] --> S[Session.add]
    S --> V["ToolRegistry.visible()<br/>hide skill-gated tools, apply allowlist"]
    V --> C["ContextBuilder.build()<br/>system prompt + memories + skills + messages, within token budget"]
    C --> L["LLM.complete()<br/>MockLLM / OpenAI-compatible / Anthropic"]
    L --> D{tool calls?}
    D -- no --> A[Final answer]
    D -- yes --> G{"step limit or<br/>duplicate-call guard?"}
    G -- tripped --> A
    G -- ok --> T["Run tools<br/>read-only in parallel, side-effects in order<br/>timeout, sanitise, truncate"]
    T --> R["Append results as tool messages"]
    R --> V
    A --> O["TurnResult: answer, steps, events (trace), tokens"]
```

The loop is [harness/agent.py](harness/agent.py) `run_turn`. The model is the planner; the harness only
builds its view of the world, executes what it asks for, and enforces limits (`max_steps`, per-tool
timeouts, repeated-call detection). When the step budget runs out the harness makes one last call with
tools disabled so the user still gets an answer.

### What the model sees at each step

```
┌ SYSTEM (stable)  ─ rules + skill catalog        identical every turn  → prompt-cache friendly
├──────────── cache boundary ────────────
├ SYSTEM (dynamic) ─ loaded skills, <memory>, <summary>   changes per turn
├ TOOLS            ─ JSON schemas of the currently visible tools
└ MESSAGES         ─ recent turns verbatim; old tool results replaced by stubs
```

If it does not fit `Budget.max_input`, the builder (1) clears old tool results, then (2) summarises the
oldest whole turn into `session.summary`, persisting durable facts to memory first. Memory text,
skill text and tool output are wrapped in tags and neutralised so they cannot forge the harness's own delimiters.

### Components

```mermaid
flowchart LR
    subgraph Harness
      A[agent.py<br/>loop + limits + trace] --> CB[context.py<br/>budget, compaction]
      A --> TR[tools.py<br/>registry, gating, sanitise]
      CB --> SK[skills.py<br/>catalog, SKILL.md]
      CB --> ME[memory.py<br/>SQLite, supersede, decay]
      TR --> RE[retrieval.py<br/>BM25 + vectors + RRF]
      TR --> ME
      TR --> SK
      F[factory.py<br/>wiring + delegate tool] --> A
      F -. "delegate tool spawns" .-> SA[Subagents<br/>fresh context, allowlist, no recursion]
    end
    A --> LLM["llm.py adapters"]
    CFG[".env → config.py"] --> LLM
    LLM --> M1[vLLM / Ollama / OpenAI]
    LLM --> M2[Anthropic]
    LLM --> M3[MockLLM]
    RE --> KB[(data/kb/*.md)]
    SK --> SD[(skills/*/SKILL.md)]
```

| Concern | Where | Key idea |
|---|---|---|
| Loop and limits | `agent.py` | plain while-loop; bounded steps, timeouts, loop guard, full event trace |
| Context | `context.py`, `core.py` | token budget, cache-aware ordering, clear-then-compact |
| Tools | `tools.py` | errors returned to the model, results capped and sanitised, per-session visibility |
| Retrieval | `retrieval.py` | heading-prefixed chunks, BM25 + hashed vectors fused with RRF, thresholds so "nothing found" is possible |
| Memory | `memory.py` | per-user SQLite; keyed facts supersede old ones; relevance × recency × importance |
| Skills | `skills.py`, `skills/*/SKILL.md` | one-line catalog always visible, body loaded on demand, tools hidden until loaded |
| Orchestration | `factory.py` | `delegate` is just a tool; subagents get a fresh session, an allowlist and a small budget |
| Model adapters | `llm.py`, `config.py` | one-method interface; provider chosen from `.env` |

## How the evals work

`uv run python evals/run_evals.py` runs **19 checks in about a second with no network**, because by default the
model is the scripted `MockLLM`. That is deliberate: the evals first prove the *harness* is correct
(plumbing, budgets, isolation, gating), independent of any model's mood.

```mermaid
flowchart LR
    subgraph "Layer 1 · components (no model)"
      R1[retrieval recall@k, MRR]
      R2[memory: supersede, isolation, noise]
      R3[context budget, cache-stable prefix]
    end
    subgraph "Layer 2 · trajectory (code-graded)"
      T1[right tools, right order]
      T2[step count within limit]
      T3[hidden tool call rejected]
    end
    subgraph "Layer 3 · outcome"
      O1[answer contains / lacks]
      O2[llm_judge hook, off by default]
    end
    R1 & R2 & R3 --> REP[eval_report.json]
    T1 & T2 & T3 --> REP
    O1 & O2 --> REP
    REP --> BASE{"--baseline<br/>previous report"}
    BASE --> OUT[regressions → exit code 1]
```

- **Cases** are functions decorated with `@case(id, *tags)` returning a list of `Check`s. A case passes only
  if every check passes; a crashing case counts as a failure, not a crashed suite.
- **Graders are code**, not models: `contains`, `lacks`, and assertions over the trace (`r.tool_names`,
  `r.steps`, `r.stopped_reason`). They are exact, free and free of judge noise. `llm_judge` is a stub for
  subjective qualities; calibrate any judge against human labels before trusting it.
- **Adversarial models** (`LoopingLLM`, `RampingLLM`) test that the *harness* bounds cost even when the model misbehaves.
- **Retrieval** is scored separately (recall@1, recall@3, MRR for `bm25`, `dense`, `hybrid`, split into lexical
  vs paraphrase queries) with a floor check. A failing trajectory case with a passing retrieval case points at the
  prompt or loop; the reverse points at the index.
- **Tags** summarise results by area (`memory`, `safety`, `context`, ...).

Commands:

```bash
uv run python evals/run_evals.py                              # offline, deterministic
uv run python evals/run_evals.py --out base.json              # save a report
uv run python evals/run_evals.py --baseline base.json         # after a change: lists cases that passed before and fail now; exit 1
uv run python evals/run_evals.py --real                       # same cases against the model in .env
uv run python evals/run_evals.py --real --repeat 3            # pass^3: a case passes only if all 3 runs pass
uv run python evals/run_evals.py --real --only memory,orchestration   # subset by id substring (skips the retrieval table)
```

**What `--real` means.** The cases were written against the mock's behaviour, so they are strict about
phrasing and exact trajectories. A real model that answers correctly but via a different route, or words things
differently, will fail some of them. Treat the first `--real` run as a calibration: read each failure and decide
whether the *model* is wrong, the *case* is over-specified (loosen it), or the *harness* needs work (prompt, tool
descriptions). Real models are stochastic, so use `--repeat` and compare pass rates, not single runs. Grow the
suite from real failures: every production bug becomes a regression case.

Measured on `gemma-4-31B-it` (one run, 6-16 s per model call, so the full suite takes several minutes): 19/19 after
three calibration fixes found by exactly this triage. (1) `delegate` had a fixed 30 s timeout, too short for a
subagent making several slow calls; it now scales with the model (`Harness(delegate_timeout=...)`). (2) The `remember`
tool relied on regexing "my X is Y"; real models rephrase, so it now takes an explicit `key` and old values are
superseded reliably. (3) The delegation case now asks for delegation explicitly, since a capable model rightly answers
simple comparisons itself. Your numbers will vary by model and run; use `--repeat`.

Caveats: 12 retrieval queries is a smoke test, and deltas under ~10 points are noise.

## Layout

```
pyproject.toml, uv.lock project metadata and locked environment (uv)
app.py                  chat CLI (reads .env)
.env.example            model configuration template
harness/core.py         Message, Session, SystemPrompt (cache boundary), turn grouping
harness/config.py       .env loader, LLMConfig, make_llm()
harness/llm.py          MockLLM, OpenAICompatLLM (stdlib urllib), AnthropicLLM
harness/retrieval.py    chunking, BM25, hashed-ngram vectors, RRF fusion
harness/memory.py       SQLite long-term memory: supersede, dedupe, decay, per-user scope
harness/skills.py       SKILL.md loader, catalog, retrieval shortlist
harness/tools.py        registry, gating, truncation, sanitising, safe calculator
harness/context.py      budgeted context builder + compaction
harness/agent.py        the loop: limits, parallel tools, loop guard, tracing
harness/factory.py      wiring + delegate tool (subagent orchestration)
data/kb/*.md            demo knowledge base
skills/*/SKILL.md       demo skills
evals/run_evals.py      component, trajectory and outcome evals
docs/agent-harness-blog.md   concepts, trade-offs, evaluation and maintenance
```

## Extending

- **New tool:** `registry.register(ToolSpec(name, description, json_schema, fn))` in `build_default_tools`. The
  description is prompt text: say *when* to use it. Set `read_only=False` for side effects (never parallelised)
  and `needs_approval=True` for anything irreversible.
- **New skill:** add `skills/<name>/SKILL.md` with `name`, `description`, optional `tools:` front matter and the instructions.
- **Your own documents:** drop `.md` files into `data/kb/`; they are chunked and indexed at startup.
- **Real embeddings / summariser:** `retrieval.py` has an `Embedder` seam and `ContextBuilder(summarizer=...)` takes any callable.
- **New eval case:** add an `@case("id", "tag")` function in `evals/run_evals.py`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `cannot reach http://…` | Wrong host/port or VPN. Check `curl $LLM_ENDPOINT/models`. |
| `HTTP 404 model not found` | `LLM_NAME` must match an id from `/v1/models` (Ollama: `ollama list`). |
| `HTTP 400 … tool choice` / the model never calls tools | vLLM needs `--enable-auto-tool-choice --tool-call-parser <parser for your model>`. Ollama needs a tool-capable model. |
| Answer begins with `<\|channel>thought` | Reasoning markers leaking into content; they are stripped in `llm.strip_reasoning`. Add a pattern there if your model uses another format. |
| `HTTP 400 maximum context length` | The server's context is smaller than `Budget.max_input` plus output. The demo server has 16,384; the default budget (6,000) fits. |
| `delegate` "timed out" | Subagents make several model calls inside one tool call; raise `Harness(delegate_timeout=...)` (default 240 s for real models). |
| `--real` run is slow | Each case makes several sequential model calls; use a faster/smaller model or fewer `--repeat`. |

MockLLM tests the harness, not model quality. The OpenAI-compatible adapter has been exercised against a
vLLM server serving `gemma-4-31B-it`; the Anthropic adapter is untested here.
