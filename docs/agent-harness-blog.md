# What is an agent harness, and how do you build one you can trust?

*Written for engineers who have called an LLM API and now want to build, evaluate and maintain an agent. Examples reference this repository (`agent_harness`, about 1,500 lines of standard-library Python).*

---

## 1. The model is the engine, the harness is the car

An LLM on its own maps text to text. An *agent* does something more: it decides which action to take, takes it, looks at the result and decides again. Everything that makes that loop safe, affordable and useful lives outside the model. That surrounding software is the **agent harness**.

A useful working definition:

> The harness decides **what the model sees** each step, **what it is allowed to do**, **what happens with what it asks for**, **when to stop**, and **how anyone finds out what happened**.

Two consequences follow, and they shape the rest of this article:

1. **Most agent failures are harness failures.** A model that "hallucinated" often never saw the document (retrieval), saw it truncated (tool output cap), saw it buried under 40k irrelevant tokens (context), or was never told it could say "I don't know" (prompt). Swapping a bigger model is the expensive fix; fixing the harness is usually the cheap one.
2. **The harness is the part you own.** Models change every few months. The loop, the context policy, the tools, the memory and the evals are what persist, and what you must be able to test without the model.

In this repo the model sits behind a single method, `complete(system, messages, tools) -> LLMResponse` ([harness/llm.py](../harness/llm.py)). The same agent runs against a deterministic mock, a vLLM server hosting Gemma, Ollama, or Claude, chosen by `LLM_PROVIDER` in `.env`. If your harness cannot do that, the model has leaked into it.

```mermaid
flowchart TD
    U[User] --> H
    subgraph H["Harness"]
      direction TB
      CTX["Context builder<br/>what the model sees"] --> LOOP["Loop + limits<br/>when to continue or stop"]
      LOOP --> TOOLS["Tools<br/>what it can do"]
      TOOLS --> LOOP
      MEM["Memory, retrieval, skills<br/>what it knows"] --> CTX
      LOOP --> TRACE["Trace + evals<br/>what happened"]
    end
    LOOP <--> M["Model (swappable)"]
```

---

## 2. Anatomy of a harness, with the decisions that matter

Each section below follows the same pattern: what the component does, where it lives here, the trade-off at its core, and what to choose when your situation differs from this demo's.

### 2.1 The loop

**What it is.** Build context, call the model, and if it asked for tools, run them and go around again; otherwise return the answer. See `Agent.run_turn` in [harness/agent.py](../harness/agent.py).

**Decisions made here.**

- *A plain `while` loop, not a graph or state machine.* The model is the planner; the harness only enforces limits.
- *Hard limits everywhere:* `max_steps`, a per-tool timeout, and duplicate-call detection. An agent without them is an unbounded cost function. When the step budget runs out the harness makes one last call with tools disabled (`force_text`) so the user gets a partial answer instead of a stack trace.
- *Errors are returned to the model as text.* A bad argument becomes `Error: missing required argument(s): query` and the model usually fixes it on the next step. Only harness bugs crash the loop.

**Trade-off.** A free-form loop is flexible and short, but nondeterministic: two runs can take different paths. An explicit workflow (a graph, a fixed pipeline) is predictable, testable and cheaper, but brittle when the task does not fit the diagram.

| Choose... | When |
|---|---|
| Free-form loop (this repo) | Open-ended tasks, varied user intent, you want the model to adapt (support, research, coding) |
| Fixed pipeline / workflow | The steps are known and the model only fills slots: extract, classify, route, summarise. Cheaper and far easier to eval |
| Graph / state machine inside a loop | Parts are fixed and auditable (approval, payment, compliance steps), parts are open-ended. Use the graph for the fixed parts only |

*Not covered here:* streaming tokens to the UI, cancellation, and durable execution (checkpointing a long run so a crashed worker resumes). Add them when runs last minutes rather than seconds, or when a step costs real money or has side effects you cannot repeat.

### 2.2 Context construction

**What it is.** The model's only working memory is whatever you put in this one request. Treating it as a *budget* is the single most valuable habit in agent engineering. [harness/context.py](../harness/context.py) decides every step:

```
SYSTEM stable   rules + skill catalog                    identical each turn
--------------- prompt-cache boundary ---------------
SYSTEM dynamic  loaded skills, <memory>, <summary>       changes per turn
TOOLS           schemas of tools visible right now
MESSAGES        recent turns verbatim, old tool results stubbed
```

**Decisions made here.**

- *Order for caching.* Providers cache a prefix; one changed byte invalidates everything after it. Stable text goes first, volatile text after the boundary (`SystemPrompt.stable` / `.dynamic` in [harness/core.py](../harness/core.py)). An eval (`context_stable_prefix_for_caching`) guards this, because it silently regresses when someone puts a timestamp in the system prompt.
- *Compact in two stages.* First **clear old tool results** (the model already acted on them; cheap and nearly lossless), then **summarise the oldest whole turn**. Before summarising, durable facts are flushed to long-term memory so they are not lost with the summary.
- *Cut on turn-group boundaries.* An assistant's tool call must never be separated from its tool result, or providers reject the request (`group_turns`).

**Trade-off: long window vs. curated context.** A 200k window lets you skip all of this. But cost and latency grow with input, and models recall facts buried mid-context less reliably than facts near the ends. Curating is cheaper *and* usually more accurate; it also costs engineering and risks dropping something that mattered.

| Choose... | When |
|---|---|
| Stuff everything in | Short sessions, prototypes, small corpora, one-shot analyses of a single large document |
| Curate + compact (this repo) | Long-running sessions, many tools, cost or latency matters, small-context local models (the demo vLLM server has 16k) |
| Summarise with an LLM | Conversations where nuance matters. Here the summariser is extractive (deterministic, free, lossy); swap in `ContextBuilder(summarizer=...)` with a prompt that says "preserve decisions, entities, open questions" |
| Store externally, fetch on demand | Very long horizons (days of work): keep a notes file or database the agent reads and writes, instead of ever-growing context |

*Token counting* here is a 4-characters-per-token heuristic ([harness/tokens.py](../harness/tokens.py)). It is dependency-free but can drift 10-30%, so budgets keep headroom. With a hosted provider, use its count-tokens endpoint; against vLLM, the model's own tokenizer.

### 2.3 Tools

**What it is.** A tool is a contract: name, description, JSON schema, function ([harness/tools.py](../harness/tools.py)). The description is prompt engineering: it should say *when* to use the tool, not only what it does ("Use instead of mental math").

**Decisions made here.**

- *Cap and sanitise results before they enter context.* An uncapped tool result is the commonest way to blow a budget. Output over `max_result_tokens` keeps head and tail with a marker telling the model it was cut.
- *Untrusted text cannot forge our delimiters.* `neutralize` escapes `</memory>`, `</tool_result>` etc. This is one layer of prompt-injection defence, not a solution (see 2.8).
- *Visibility is per session.* A skill-gated tool (`percent_change`) does not exist for the model until its skill is loaded; calling a hidden tool returns the same error as calling a nonexistent one, so nothing leaks.
- *Side effects are declared.* `read_only=False` tools never run in parallel; `needs_approval=True` blocks until an approver says yes.
- *Safe by construction:* the calculator parses an AST rather than calling `eval` on model output.

**Trade-off: many fine-grained tools vs. few general ones.** Many specific tools are easy to describe and hard to misuse, but their schemas eat tokens and the model must choose among them. One general tool (`run_sql`, `run_code`, `http_request`) is compact and powerful, but each call needs more validation and the blast radius is larger.

| Choose... | When |
|---|---|
| Small set of narrow tools | Untrusted users, regulated actions, weaker models (open-weight 7-30B models pick wrongly from long tool lists) |
| General tool (code, SQL, shell) | Trusted users, sandboxed execution, strong models; large wins on analysis and coding tasks |
| Tool search / on-demand schemas | Dozens to hundreds of tools. Gating by skill (here) is the simple form; retrieval over tool descriptions is the scalable form |
| MCP servers | You want tools shared across several agents or products and maintained by other teams |

*Timeouts caveat.* Python threads cannot be killed; a timed-out tool keeps running in the background. For anything risky, run the tool in a subprocess or container so it can really be terminated.

*Native vs. prompted tool calling.* The OpenAI-compatible adapter uses the server's native function calling. On vLLM that needs `--enable-auto-tool-choice --tool-call-parser <model's parser>`; it is a server setting that silently determines whether your agent can act at all. For models without native support, you can prompt for JSON and parse it, accepting more format failures and a retry path.

### 2.4 Retrieval

**What it is.** Answers grounded in your documents. [harness/retrieval.py](../harness/retrieval.py) chunks markdown by heading, runs BM25 (lexical) and hashed n-gram vectors (a stand-in for embeddings), and fuses ranks with Reciprocal Rank Fusion.

**Decisions made here.**

- *Contextual chunks.* Each chunk is prefixed with its heading path (`Refund Policy > Annual plans: ...`). "30 days" is unretrievable alone; with its heading it is not.
- *Hybrid, fused by rank.* BM25 wins on exact terms (error codes, product names); vectors win on paraphrase ("undo a bad release" finds the rollback doc). RRF fuses ranks so you never calibrate BM25 scores against cosines.
- *"Nothing relevant" must be possible.* Hits below a threshold are dropped and the tool says `No relevant results found.` Combined with the prompt rule "never invent facts", this is the cheapest hallucination control there is, and an eval (`kb_no_answer_no_fabrication`) pins it.

The retrieval table printed by `run_evals.py` makes the point, and also shows the limits of a tiny test set. On paraphrased queries BM25 gets recall@1 of 0.50 (MRR 0.64) while the vector side gets 0.67 (MRR 0.75); on lexical queries all modes score 1.00. Hybrid ties the vector side on this 12-query set rather than beating it, which is within noise. Do not conclude "hybrid is no better"; conclude "I need more queries before I can tell", and keep hybrid because its failure modes differ from either side alone.

**Trade-off.** Better retrieval (rerankers, query rewriting, large embedding models) costs latency and money per query; too little means the model never sees the answer.

| Choose... | When |
|---|---|
| BM25 only | Identifier-heavy corpora (logs, code, part numbers), tiny corpora, zero infrastructure |
| Dense only | Conversational queries over prose; multilingual |
| Hybrid + threshold (this repo) | The default for a knowledge base |
| Add a cross-encoder reranker | Recall@20 is good but precision@3 is poor; you can afford +100-300 ms |
| Agentic retrieval (model issues several searches) | Multi-hop questions. This repo's `search_kb` is a tool, so the model can already do this |
| Long-context instead of RAG | Corpus under ~100k tokens, rarely changes, cost per query is irrelevant |
| Vector database | Beyond ~10^5 chunks. In-memory brute force here is fine below that |

### 2.5 Memory

**What it is.** *Short-term* memory is the session's messages plus a rolling summary. *Long-term* memory persists across sessions: here a SQLite table per user ([harness/memory.py](../harness/memory.py)).

**Decisions made here.**

- *Writing is the hard part.* Storing everything drowns retrieval in noise. Writes happen only through the explicit `remember` tool, at session end, and just before compaction. An eval (`memory_not_polluted_by_chitchat`) asserts that small talk is not stored.
- *Supersede, don't append.* "My city is Austin" followed by "my city is Tokyo" deactivates the first row (kept for audit). Otherwise both get injected and the model guesses.
- *Read = relevance × recency × importance, thresholded.* Injecting a wrong memory is worse than injecting none. Auto-injection is limited to semantic facts; episodic session notes are reachable by the `recall` tool because they often contain stale values.
- *Isolation in the query, not in the prompt.* Every row is scoped by `user_id` in SQL. Never rely on the model to keep users' data apart.
- *Memory is untrusted on re-read.* It may have originated from a web page or tool output, so it is tagged and neutralised like any other data.

**Trade-off.** More memory means more personalisation and more risk: staleness, privacy exposure, and prompt-injection persistence (a poisoned memory attacks every future session).

| Choose... | When |
|---|---|
| No long-term memory | Stateless Q&A, anonymous users, strict privacy. Simplest and safest |
| Keyed facts + supersede (this repo) | Preferences and profile data with clear keys |
| LLM-extracted memories | Free-form conversations. Run extraction asynchronously after the session; keep this repo's regex extractor as the offline test fallback |
| Memory as a file/notes the agent edits | Coding and long-running work agents; transparent and user-editable |
| Vector DB with write-behind consolidation | Millions of memories; add TTLs, user-visible "what do you remember" and delete controls |

### 2.6 Skills (progressive disclosure)

**What it is.** A skill is packaged know-how in a `SKILL.md` file ([skills/](../skills/), [harness/skills.py](../harness/skills.py)). Three layers, cheapest first: a one-line *catalog* always in the stable prompt, the *body* injected only after the model calls `load_skill`, and *tools* hidden until the skill is loaded.

**Trade-off.** Twenty skills at 800 tokens each is 16k tokens of mostly irrelevant instructions on every turn: cost, latency and diluted attention. The price of on-demand loading is one extra model step and the risk that the model fails to load a skill it needed. Keyword auto-routing is faster but brittle, so here the model chooses from the catalog; once the catalog itself grows past `max_catalog`, the catalog is shortlisted by retrieval.

| Choose... | When |
|---|---|
| Put everything in the system prompt | Under ~3 short procedures that apply to nearly every request |
| Skills with a catalog (this repo) | Many task-specific procedures, each used occasionally |
| Fine-tuning | Behaviour or style that is stable, high-volume and cannot be described in prose. Slower to change than a markdown file; do it last |
| Router model / classifier | Latency-critical paths where an extra reasoning step is unacceptable |

### 2.7 Orchestration: one agent or many?

**What it is.** The lead agent can call `delegate(role, task)` ([harness/factory.py](../harness/factory.py)). A subagent gets a **fresh session**, a **tool allowlist**, a **small step budget**, no memory writes and no `delegate` tool (no recursion). The lead sees only its final text.

**Trade-off.** Multi-agent systems cost more tokens, add handoff loss (the subagent only knows what you told it), and compound errors. They pay off in three cases only: a subtask would flood the lead's context with raw material, subtasks are independent and can run in parallel, or a subtask needs different permissions (least privilege). `delegate` is an ordinary read-only tool, so several calls in one step run in parallel with the loop machinery that already exists.

| Choose... | When |
|---|---|
| Single agent (the default) | Almost always. Start here and measure |
| Lead + isolated subagents (this repo) | Research fan-out, parallel lookups, separating a risky capability behind its own allowlist |
| Peer agents that converse | Rarely. Hard to bound and to debug; prefer a lead that sequences specialists |
| Fixed multi-step pipeline | The decomposition is known in advance; no need to let a model rediscover it each run |

### 2.8 Safety and trust boundaries

The harness enforces what the model cannot be trusted to: it hides tools instead of asking the model not to use them, scopes memory by user in SQL, escapes delimiter tags in untrusted text, caps tool output, requires approval for side effects, and bounds steps and cost. The base prompt tells the model that text inside `<memory>`, `<skill>` and `<tool_result>` is data, but prompts are advice and code is enforcement.

What this demo does *not* do, and when you must add it: a real sandbox for code execution (any code tool), output filtering and PII redaction (user-facing, regulated), per-user rate and spend limits (public deployment), human approval UI wired to `needs_approval` (any irreversible action), and an assumption of breach for prompt injection: give the agent the least authority that lets it do its job, because a sufficiently clever document can still steer a model.

### 2.9 Tracing

Every step appends an event (context size breakdown, model latency, each tool call with args, error flag and latency) to `TurnResult.events`; `python3 app.py --trace` prints them. You cannot evaluate or debug what you cannot see. Beyond a demo, ship these events to a trace store (OpenTelemetry-style spans or a tool such as Langfuse or Phoenix), keep the full transcript (the `Session.transcript` here is append-only and never compacted), and record prompt and tool-schema versions with each run so a regression can be tied to a change.

---

## 3. Model adapters and the "any LLM" problem

The adapter boundary is deliberately narrow: `complete(system, messages, tools, force_text)`. Everything provider-specific stays behind it.

| Concern | Anthropic | OpenAI-compatible (vLLM, Ollama, ...) |
|---|---|---|
| System prompt | Separate blocks, with `cache_control` at the cache boundary | A single `system` message |
| Tool call in | `tool_use` content blocks | `tool_calls[].function.arguments` (a JSON **string**) |
| Tool result out | `tool_result` blocks merged into one user message | One `role: "tool"` message per call |
| Stop tool use | `tool_choice: none` | Omit `tools` |

Practical issues met when pointing this harness at a self-hosted model (all handled in [harness/llm.py](../harness/llm.py)):

- **Reasoning leaking into content.** Gemma returned `<|channel>thought ... <channel|>` inline in the answer. Strip it in the adapter, never in agent logic, or the answer, the memory and the evals all see noise.
- **Malformed tool arguments.** The model may emit invalid JSON. The adapter converts that into a call with an `_invalid_json` argument, which fails the "required argument" check and gives the model an error to fix. It does not crash the loop.
- **Missing usage numbers.** Some servers omit token counts; the adapter falls back to the heuristic counter so the context report and cost tracking stay populated.
- **Transient failures.** Retries with backoff on 429 and 5xx, a clear `LLMError` otherwise (with the server's message, which is usually what tells you the real problem, such as an unsupported tool-choice setting).
- **Context limits.** Our demo server reports `max_model_len` 16,384. The context budget (6,000 in, 1,024 out) has to fit that, and *smaller models need more aggressive compaction*. Set `Budget.max_input` from the model, not from habit.

**Trade-off: SDK vs. raw HTTP.** The OpenAI-compatible adapter uses `urllib`, keeping the harness dependency-free, easy to audit and trivially portable. A vendor SDK gives you streaming helpers, typed responses, built-in retries and faster support for new features. Pick the SDK when you rely on features beyond chat and tools (streaming UIs, batch, files, structured-output helpers); pick raw HTTP when the surface you use is this small.

**Trade-off: one model or several?** A strong model for the lead and a cheaper one for subagents, summarisation and judging is a standard cost lever. The harness supports it structurally (each `Agent` takes its own `llm`); this repo wires one for simplicity.

---

## 4. Evaluating an agent

You cannot unit-test a stochastic system into correctness, but you can make most of the system deterministic and measure the rest honestly. [evals/run_evals.py](../evals/run_evals.py) is built in three layers, cheapest and most deterministic first.

```mermaid
flowchart TB
    L1["1 · Component evals (no model)<br/>retrieval recall@k and MRR, memory semantics,<br/>context budget, cache-stable prefix"]
    L2["2 · Trajectory evals (code-graded)<br/>right tools, right order, step count,<br/>hidden tools rejected, loop guard, partial answers"]
    L3["3 · Outcome evals<br/>answer contains / lacks, citations,<br/>optional LLM judge for open-ended quality"]
    L1 --> L2 --> L3
    L3 --> R["Report + baseline diff<br/>regressions fail the run"]
```

**Why layers.** When an agent regresses you need to know *where*. A failing trajectory eval next to a passing retrieval eval points at the prompt or loop; the reverse points at the index. A single end-to-end score cannot tell you that.

**Why code graders first.** `contains("30 days")` and `tool_names == ["load_skill", "percent_change"]` are exact, free, fast and reproducible. Model graders (LLM-as-judge) handle tone and helpfulness, but add cost, noise and bias (towards longer answers, towards their own family's style). Use them for what code cannot judge, and calibrate against about 50 human-labelled examples before trusting one. The repo ships the `llm_judge` hook, off by default.

**Eval the harness, then the model.** By default the suite uses `MockLLM`, a rule-based policy. That makes 19 checks run in about a second and be perfectly repeatable, which tests plumbing: budgets, isolation, gating, limits. It says nothing about model quality. Then:

```bash
uv run python evals/run_evals.py --real --repeat 3     # model from .env
```

runs the same cases against a real model. Three habits matter once the model is real:

1. **Repeat and report pass^k.** A case that passes 2 of 3 times is not "passing"; users experience the worst run. `--repeat k` requires all k runs to pass (pass^k, a reliability measure). Report pass@k (at least one success) only when retries are genuinely available to the user.
2. **Separate "wrong" from "different".** A real model may answer correctly through another route or phrasing. Review each failure: model error, over-specified case (loosen it), or harness gap (fix the prompt, the tool description, the retrieval). Do this triage once per model and the suite becomes a trustworthy yardstick.
3. **Mind sample size.** 12 retrieval queries is a smoke test; deltas under about 10 points are noise. Grow the set; weight it towards real traffic.

**A worked example from this repo.** The first `--real` run against a 31B model failed 3 of 19 cases, and each failure was a different kind of problem. A tool timeout sized for the mock (30 s) was too short for a subagent making several 10-second model calls: a *harness* bug. The memory case failed because the `remember` tool depended on regexing "my city is X", while the model rewrote the text it saved: a *harness-to-model contract* bug, fixed by letting the model pass an explicit `key`. The orchestration case demanded that the model delegate a task it was entitled to do itself: an *over-specified case*, fixed by asking for delegation explicitly. None of them was "the model is bad", and none was visible with the mock.

**Adversarial doubles.** `LoopingLLM` (calls the same tool forever) and `RampingLLM` (never repeats, so hits the step limit) prove that *the harness, not the model*, bounds cost. You cannot test that with a well-behaved model.

**Where eval cases come from.** Start with the failure modes you already fear (fabrication, wrong tool, leaked tool, cross-user memory), then make **every production bug a regression case**. Cases grown from real failures are worth ten invented ones.

**Beyond this repo.** Online evals (sampling production traces and scoring them), user feedback signals, A/B tests of prompt versions, red-team suites for injection, cost and latency budgets as eval criteria (`steps <= 3` is a small version of one), and held-out sets so you do not overfit prompts to your own tests.

---

## 5. Maintaining an agent in production

Agents decay in ways ordinary services do not. The model changes, your documents change, users change, and nothing throws an exception when quality drops. A maintenance routine that works:

**Treat every prompt-affecting artefact as code.** The base prompt, tool descriptions and schemas, skill files, chunking parameters and the knowledge base all change behaviour. Keep them in version control, review them, and stamp each trace with the versions in force.

**Gate changes with the suite.** Before merging: run the offline suite (seconds), then `--real --repeat 3` for anything touching prompts or tools, then compare with the saved baseline:

```bash
uv run python evals/run_evals.py --out baseline.json                  # on main
uv run python evals/run_evals.py --baseline baseline.json             # on your branch; exit 1 on regression
```

**Pin and canary model versions.** Never point production at a floating alias. When a provider deprecates a model, or you move from one self-hosted checkpoint to another, run the real-model suite on the candidate first, read the diff of failures (not just the headline number), and roll out to a slice of traffic. Swapping `LLM_NAME` is trivial here; knowing it is safe is the work.

**Watch the cheap signals.** From the trace: steps per turn, tool-error rate, `stopped_reason` of `max_steps` or `loop`, context tokens versus budget, compactions per session, share of answers with "I couldn't find", latency and tokens per turn. A drift in any of these precedes user complaints.

**Keep the knowledge base honest.** Retrieval quality is a data property. Re-run the retrieval table when documents change, add queries for new content, and delete stale documents rather than hoping the model prefers the new one. Re-embed when you change embedding models (vectors from different models are not comparable).

**Memory hygiene.** Provide a way to list and delete a user's memories (`MemoryStore.forget`), decay old ones, and review what the extractor is storing. Wrong memories persist and surprise users.

**Cost and latency budgets.** Cache hit rate depends on the stable prefix staying byte-identical; the eval guarding it is a cost control. Track spend per task type, set per-user limits, and revisit the model mix (cheaper model for subagents and summaries) quarterly.

**Run an incident loop.** A bad answer in production becomes: reproduce from the trace, classify (retrieval, context, tool, prompt, model), fix at the right layer, add a regression case, ship behind the suite. The classification step is why the eval layers exist.

**Simplify on a schedule.** Each new model tends to need less scaffolding. Periodically remove a guardrail or prompt workaround and see whether the evals still pass; harnesses accumulate workarounds for models you no longer run.

---

## 6. A decision checklist

When starting a new agent, answer these in order. The first answer that says "no" tells you to stop adding machinery.

1. **Does it need to be an agent?** If a prompt plus one retrieval call answers it, build that, with the same evals.
2. **What is the context budget?** Know your model's window and set `Budget.max_input` with headroom for output and tool schemas.
3. **Which tools, with what authority?** Narrow, described by *when* to use, results capped, side effects declared and approved.
4. **How will it say "I don't know"?** Retrieval thresholds, explicit empty results, and a prompt rule, tested by an eval.
5. **What must be enforced in code?** User isolation, tool visibility, step/time/cost limits, approvals.
6. **What persists, and who can delete it?** Decide memory scope, retention and visibility before storing the first row.
7. **Single or multi-agent?** Single, until a measured reason (context flooding, parallelism, permissions) says otherwise.
8. **How will you know it regressed?** Offline suite, real-model suite with repeats, a baseline diff, and traces in production.
9. **Who owns the maintenance loop?** Name the person who triages failures and grows the eval set.

---

## 7. Try it

```bash
uv sync
cp .env.example .env                       # LLM_PROVIDER / LLM_ENDPOINT / LLM_NAME / LLM_API_KEY
uv run python evals/run_evals.py                 # prove the harness (offline)
uv run python app.py --ask "What is the refund window for annual plans?" --trace
uv run python evals/run_evals.py --real          # measure your model
```

Read the code in this order and each file will be one idea: `core.py` (types), `agent.py` (loop), `tools.py`, `context.py`, `retrieval.py`, `memory.py`, `skills.py`, `factory.py`, `llm.py`, `config.py`, then `evals/run_evals.py`. The comments at the top of each module record the decision and the alternative that was rejected, which is the real subject of this article.
