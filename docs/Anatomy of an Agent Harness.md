# Anatomy of an Agent Harness: From a Single Loop to Orchestrated Subagents

A language model on its own only maps text to text. The harness is everything around it. It decides what the model sees, which tools it can call, what it remembers, and when to stop. Most of an agent's reliability, cost and safety comes from this layer.

This post builds one up in eight steps. The pseudocode follows a small reference implementation (a stdlib-only Python package) that I'll call the harness throughout.

**Contents**

1. [The core is a loop](#step-1-the-core-is-a-loop)
2. [Context construction](#step-2-context-construction)
3. [Tools are contracts](#step-3-tools-are-contracts)
4. [Skills (progressive disclosure)](#step-4-skills-progressive-disclosure)
5. [Memory](#step-5-memory)
6. [Retrieval](#step-6-retrieval)
7. [Orchestration](#step-7-orchestration)
8. [Observability and evals](#step-8-observability-and-evals)
9. [The trade-offs in one table](#the-trade-offs-in-one-table)

---

## Step 1: The core is a loop

An agent is a loop. The model proposes an action, the harness executes it, and the result goes back to the model.

```mermaid
flowchart TD
    U["User message"] --> B["Build context"]
    B --> M["Call model"]
    M --> D{"Tool calls?"}
    D -- "yes" --> T["Run tools<br/>(parallel if read-only)"]
    T --> A["Append results to session"]
    A --> B
    D -- "no" --> F["Final answer"]
    M -. "step cap reached" .-> FT["Force a text-only answer"]
    FT --> F
```

```python
def run_turn(session, user_text):
    session.add(user(user_text))
    for step in 1..MAX_STEPS + 1:
        is_last = step > MAX_STEPS
        tools   = visible_tools(session)                    # Step 3
        ctx     = build_context(session, tools, user_text)  # Step 2
        resp    = model(ctx, force_text=is_last)

        if no resp.tool_calls or is_last:
            return resp.text                                # done

        session.add(assistant(resp))
        results = run_tools(resp.tool_calls)                # parallel if read-only
        session.add(tool_results(results))
```

Three choices in this loop matter:

- **It's a plain loop, not a graph framework.** The model is the planner, and the harness only enforces limits. Add explicit state machines later, only where a workflow really is fixed, such as approval flows.
- **Every limit is hard.** The loop has a step cap, a per-tool timeout and a duplicate-call guard. Without them, cost and latency are unbounded.
- **At the cap the harness still answers.** The last iteration sets `force_text`, so the user gets partial progress instead of a stack trace.

---

## Step 2: Context construction

The model has no memory except what you put in its context window. Treat that window as a budget and rebuild it deliberately on every step.

```mermaid
flowchart TB
    subgraph CTX["Context sent to the model"]
        direction TB
        subgraph S["STABLE: identical every turn, prompt-cacheable"]
            S1["Rules"]
            S2["Skill catalog"]
        end
        BND{{"cache boundary"}}
        subgraph DYN["DYNAMIC: changes per turn"]
            D1["Loaded skills"]
            D2["Retrieved memories"]
            D3["Rolling summary"]
        end
        TS["Tool schemas<br/>(visible tools only)"]
        MSG["Messages: recent turns, verbatim"]
        S --> BND --> DYN --> TS --> MSG
    end
```

Order matters. Providers cache a prompt prefix. If one byte changes early, everything after it is re-billed. So the stable part goes first and anything per-turn goes after the boundary.

When the messages don't fit, the harness reduces them in a fixed order, cheapest and least lossy first:

```mermaid
flowchart LR
    O["Messages over budget?"] -->|"yes"| C1["1. Clear old tool results<br/>(cheap, mostly harmless)"]
    C1 --> Q{"Still over?"}
    Q -->|"yes"| C2["2. Flush durable facts<br/>to long-term memory"]
    C2 --> C3["3. Summarize and drop<br/>the oldest whole turn"]
    C3 --> Q
    Q -->|"no"| OK["Send"]
    O -->|"no"| OK
```

```python
def build_context(session, tools, query):
    stable  = RULES + skill_catalog()
    dynamic = loaded_skills(session) + memories(query) + session.summary
    room    = BUDGET - tokens(stable, dynamic_caps, tools)

    view = clear_old_tool_results(session.messages)       # 1. cheap, mostly harmless
    while tokens(view) > room and len(turn_groups) > 1:
        flush_facts_to_memory(oldest_turn)                # 2. save durable facts first
        session.summary += summarize(oldest_turn)         # 3. then compact
        drop(oldest_turn)
        view = clear_old_tool_results(session.messages)
    return Context(stable, dynamic, view)
```

The design rules behind this:

- **A curated context beats a huge one.** Cost and latency grow with input tokens, and facts buried mid-context are recalled less reliably.
- **Clear tool output before summarizing.** The model has already acted on old tool results, and summaries are lossy.
- **Compact whole turns, never half of one.** Orphaning a tool result from its tool call breaks the API.
- **Keep the raw transcript.** The live window is compacted, and the full log is untouched for audit.

---

## Step 3: Tools are contracts

```mermaid
flowchart LR
    M["Model: call(name, args)"] --> R{"Registry checks"}
    R -->|"unknown or hidden"| E1["Error text: not available,<br/>lists available tools"]
    R -->|"missing args"| E2["Error text: missing args"]
    R -->|"needs approval, denied"| E3["Error text: not approved"]
    R -->|"ok"| X["Run with timeout"]
    X --> P["Cap size and escape delimiter tags"]
    P --> OUT["Return result as TEXT to the model"]
    E1 --> OUT
    E2 --> OUT
    E3 --> OUT
```

```python
def execute(call, session, visible):
    tool = find(visible, call.name)
    if not tool:            return error("not available; try: " + names(visible))
    if missing_args(call):  return error("missing: ...")
    if tool.needs_approval and not approved(call): return error("not approved")
    try:    out = tool.fn(call.args, session)
    except Exception as e:  out = f"Error: {e}"          # errors are DATA for the model
    return cap(escape_delimiters(out), tool.max_tokens)
```

- **Errors go back as text.** A model that sees "missing argument: query" fixes the call itself. Only harness bugs should crash the loop.
- **Results are capped before they enter context.** An uncapped tool result is the most common way an agent blows its budget.
- **Descriptions are prompt engineering.** They should say when to use the tool, not only what it does.
- **Tool output is untrusted.** The harness escapes closing tags such as `</memory>` so that content can't forge the harness's own delimiters. That is one layer of defense, not a complete fix for prompt injection.

---

## Step 4: Skills (progressive disclosure)

Putting every instruction in the system prompt doesn't scale. Twenty skills at 800 tokens each is 16k tokens of mostly irrelevant text on every turn. Skills load in layers instead:

```mermaid
flowchart LR
    L1["Layer 1: catalog line<br/>always present"] -->|"model decides<br/>a skill matches"| L2["Layer 2: full body<br/>loaded on demand"]
    L2 --> L3["Layer 3: skill tools<br/>unlocked on load"]
```

```python
def load_skill(name, session):
    session.loaded_skills.add(name)       # body lands in the system prompt next step
    return f"Loaded. New tools: {skills[name].tools}"

def visible_tools(session):
    return [t for t in ALL_TOOLS
            if t.requires_skill is None or t.requires_skill in session.loaded_skills]
```

Hiding tools until their skill loads does two things. It shrinks the tool schema, and it removes a class of wrong tool choices. It's also least privilege: calling a gated tool early returns the same "not available" error as calling a tool that doesn't exist.

When the catalog itself gets large, retrieval shortlists the top few skills for the query, and the model chooses among those.

---

## Step 5: Memory

Memory has two timescales:

| Timescale | What it holds | Lifetime |
|---|---|---|
| Short-term | Live message window plus rolling summary | This session |
| Long-term | Facts and preferences, episodic notes, scoped per user | Across sessions |

The write path is the hard part. An agent that stores everything drowns in noise, so writes happen only at defined moments:

Write path:

```mermaid
flowchart TD
    W1["remember tool"] --> K
    W2["Pre-compaction flush"] --> K
    W3["Session-end consolidation, off the hot path"] --> K
    K{"Keyed fact? For example: my city is Tokyo"}
    K -->|"yes"| SUP["Deactivate older fact with the same key (kept for audit), insert new"]
    K -->|"no"| DUP{"Near-duplicate?"}
    DUP -->|"yes"| BUMP["Bump importance and last-used"]
    DUP -->|"no"| INS["Insert"]
```

Read path:

```mermaid
flowchart TD
    Q["Current user message"] --> HS["Hybrid search, filtered by user_id"]
    HS --> TH{"Close enough? Lexical or semantic threshold"}
    TH -->|"no"| NONE["Inject nothing"]
    TH -->|"yes"| SC["Score = relevance x recency x importance"]
    SC --> INJ["Top-k into the memory block"]
```

```python
def add_memory(user, text):
    key, fact = extract_key(text)             # "my city is Tokyo" -> key="city"
    if key: deactivate(user, key)             # supersede, but keep the row for audit
    else if nearly_duplicate(user, text): return bump(existing)
    insert(user, fact)

def memories_for_prompt(user, query):
    hits = search(user, query, kinds=["semantic"])   # per-user filter lives in the query
    return [h for h in hits if relevant(h)]          # an empty list is a valid answer
```

Three details prevent real bugs:

- **Supersede, don't append.** If both "lives in Austin" and "lives in Tokyo" are injected, the model guesses.
- **Don't auto-inject episodic notes.** Old session summaries contain stale facts. Make them reachable through an explicit `recall` tool instead.
- **Enforce user isolation in the query.** Don't rely on the model to keep users' memories apart.

---

## Step 6: Retrieval

Retrieval grounds answers in documents. It works best as a hybrid of two methods:

```mermaid
flowchart LR
    Q["Query"] --> BM["BM25<br/>exact terms, IDs, error codes"]
    Q --> VE["Vectors<br/>paraphrase, synonyms"]
    BM --> RA["Ranked list A"]
    VE --> RB["Ranked list B"]
    RA --> F["RRF fusion<br/>1/(60+rankA) + 1/(60+rankB)"]
    RB --> F
    F --> TK["Top-k chunks"]
    BM -. "raw scores kept" .-> TH["Relevance threshold:<br/>nothing found is a valid answer"]
    VE -. "raw scores kept" .-> TH
```

```python
def hybrid_search(query, k):
    A = rank_by_bm25(query)
    B = rank_by_cosine(embed(query))
    for doc in union(A, B):
        doc.score = 1/(60 + rank_in(A, doc)) + 1/(60 + rank_in(B, doc))  # RRF
    return top_k(sorted_by_score)       # also keep raw bm25/cosine for thresholds
```

- **Fuse ranks, not scores.** RRF avoids calibrating BM25 scores against cosine similarities.
- **Keep the raw scores.** A fused rank score says nothing about whether any result is relevant, and a threshold on the raw scores gives the "nothing found" case. Returning `[]` and having the model say "I couldn't find that" is the anti-hallucination path.
- **Prefix chunks with their heading path.** The chunk `Refunds > Annual plans: ...30 days` is retrievable, but a bare chunk saying "30 days" is not.
- **Don't expect hybrid to always win.** On my 12-query smoke set, hybrid scored recall@3 of 0.92 overall but showed no gain over BM25 or dense alone on the paraphrase slice. The embedder there was a hashed-n-gram stand-in. Measure on your own queries.

---

## Step 7: Orchestration

Start with one agent. A multi-agent system costs more tokens and adds failure modes, including lost context at handoffs and compounding errors. Delegate only when it earns its cost:

| Delegate when | Don't when |
|---|---|
| A subtask would flood the lead's context | One tool call answers it |
| Subtasks are independent (parallelizable) | Steps depend tightly on each other |
| A subtask needs different permissions | The handoff would lose key context |

The pattern is a lead agent that fans out to isolated subagents and sees only their conclusions:

```mermaid
flowchart TD
    USER["User: Compare A and B"] --> LEAD["LEAD agent<br/>sees summaries only"]
    LEAD -->|"delegate (same step, runs in parallel)"| R1
    LEAD -->|"delegate (same step, runs in parallel)"| R2
    subgraph R1["researcher subagent 1"]
        direction TB
        a1["fresh context"]
        a2["tools: search only"]
        a3["no memory writes, no delegate"]
    end
    subgraph R2["researcher subagent 2"]
        direction TB
        b1["fresh context"]
        b2["tools: search only"]
        b3["no memory writes, no delegate"]
    end
    R1 -->|"A: 30 days"| LEAD
    R2 -->|"B: HTTP 429 + backoff"| LEAD
    LEAD --> ANS["Composed answer"]
```

Delegation is just another tool, so the existing loop, limits and tracing apply to it unchanged:

```python
tool delegate(role, task):                      # marked read_only -> parallel-safe
    spec  = ROLES[role]                         # {prompt, tool_allowlist, max_steps}
    sub   = Agent(prompt=spec.prompt,
                  tools=spec.allowlist,         # least privilege; no `delegate` -> no recursion
                  max_steps=spec.max_steps,
                  memory=None)                  # subagents never write long-term memory
    result = sub.run_turn(Session(fresh=True), task)   # parent history is NOT shared
    return result.final_text                    # a compressed result, not the working
```

The rules that make this safe and cheap:

- **Isolation.** Each subagent gets a fresh context, so raw search results never reach the lead's window. I tested this directly: the lead's transcript contains no raw `search_kb` messages.
- **Least privilege.** Each role has an allowlist, and every tool on it must be read-only. Read-only is what makes unattended parallel execution safe.
- **No recursion.** Subagents don't get `delegate`, so cost can't compound.
- **Parallelism.** The loop runs read-only calls from one step concurrently and collects results in the original order, which the API requires. Side-effecting calls run one at a time.
- **Small budgets.** Subagents get fewer steps and a smaller context than the lead.

---

## Step 8: Observability and evals

Every step emits an event: context size by section, model latency, and each tool call with its arguments and result. You can't improve or evaluate what you can't see.

Evals are layered, and each layer answers a different question:

```mermaid
flowchart LR
    C["1. COMPONENT<br/>retrieval recall/MRR, memory rules,<br/>context budget<br/>(no model needed)"] --> T["2. TRAJECTORY<br/>right tools? right order?<br/>step cap? isolation held?<br/>(graded by code)"]
    T --> O["3. OUTCOME<br/>final answer correct?<br/>(code first, then LLM judge)"]
```

```python
case "skill_gating":
    assert "percent_change" not in visible_tools(session)
    result = agent.run_turn(session, "revenue grew from 120 to 150, % change?")
    assert result.tools == ["load_skill", "percent_change"]
    assert "25" in result.answer
```

Layering tells you where a regression lives. A failing trajectory eval with a passing retrieval eval points at the prompt or loop, and the reverse points at the index.

Some practical rules:

- **Prefer code graders to model graders.** They're exact and free. Use an LLM judge only for open-ended quality, and calibrate it against human labels.
- **Mutation-test your evals.** I broke the harness on purpose: no supersede, no user scoping, no tool gating, no compaction. Each break turned the right cases red. An eval that can't fail proves nothing.
- **Grow the set from failures.** Every production bug becomes a regression case.
- **Run stochastic models several times.** Report pass@k or pass^k rather than a single result. My suite uses a deterministic mock model, so it tests the harness plumbing and says nothing about model quality.

---

## The trade-offs in one table

| Decision | Option chosen | What it costs | Revisit when |
|---|---|---|---|
| Control flow | Plain loop plus hard limits | Less explicit structure | Workflows become fixed and auditable |
| Context | Budgeted and curated | Compaction can lose detail | Facts get lost in summaries |
| Compaction | Clear tool output first, then summarize | Some detail is lost | You see summary-induced errors |
| Skills | Load on demand | One extra step to load | Catalog is small enough to inline |
| Memory writes | Rare, keyed, superseding | Some facts are missed | Recall misses outweigh noise |
| Retrieval | Hybrid, thresholded | Two indexes to run | One method dominates on your data |
| Orchestration | Single agent by default | Delegation adds tokens | Context floods or parallel work appears |
| Evals | Code graders first | Narrower coverage than a human reviewer | Quality is subjective |

## Takeaways

1. The model proposes and the harness disposes. Limits, permissions and budgets belong in code, not in prompts.
2. Context is the one scarce resource. Spend it deliberately, and put stable content first.
3. Memory is a write-policy problem more than a storage problem.
4. Delegate for isolation and parallelism, never for style.
5. If you can't trace it and can't eval it, you can't improve it.

---

*Where each step lives in the reference implementation:* `agent.py` (Step 1), `context.py` (Step 2), `tools.py` (Step 3), `skills.py` (Step 4), `memory.py` (Step 5), `retrieval.py` (Step 6), `factory.py` (Step 7), `evals/run_evals.py` (Step 8).
