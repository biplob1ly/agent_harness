"""Tiny chat CLI.  uv run python app.py [--user alice] [--db memory.sqlite] [--mock] [--ask "question"]

The model comes from .env / environment (see .env.example and harness/config.py):
LLM_PROVIDER=mock|openai|ollama|anthropic. With no .env the offline MockLLM is used.
--mock forces the MockLLM; --provider/--model/--endpoint override single settings for one run.
--ask answers one question and exits (handy for smoke tests); --trace prints each tool call.
"""
import argparse
import os

from harness.config import LLMConfig, load_dotenv, make_llm
from harness.factory import Harness

ap = argparse.ArgumentParser()
ap.add_argument("--user", default="demo"); ap.add_argument("--db", default=":memory:")
ap.add_argument("--mock", action="store_true", help="force the offline MockLLM")
ap.add_argument("--provider"); ap.add_argument("--model"); ap.add_argument("--endpoint")
ap.add_argument("--ask", help="answer one question and exit"); ap.add_argument("--trace", action="store_true")
a = ap.parse_args()

env_file = load_dotenv()
cfg = LLMConfig.from_env("mock" if a.mock else a.provider)
cfg.name, cfg.endpoint = a.model or cfg.name, a.endpoint or cfg.endpoint
h = Harness(llm=make_llm(cfg=cfg), memory_path=a.db)
s = h.new_session(a.user)
print(f"[llm: {cfg.describe()}]" + (f" [config: {env_file}]" if env_file else " [no .env found]"))


def ask(text: str) -> None:
    """Run one turn and print the answer, plus (with --trace) each tool call and a one-line cost summary."""
    r = h.lead.run_turn(s, text)
    if a.trace:
        for e in r.events:
            if e["type"] == "tool":
                print(f"     tool {e['name']}({e['args']}) -> {e['preview']!r}{' [ERROR]' if e['is_error'] else ''}")
    ctx = [e for e in r.events if e["type"] == "context"][-1]  # the LAST context event = size of the final model call
    print(f"bot> {r.answer}\n     [steps={r.steps} tools={r.tool_names} ctx={ctx['total']}/{ctx['budget']} tok, "
          f"llm_tokens in/out={r.input_tokens}/{r.output_tokens}]")


if a.ask:
    ask(a.ask)
else:
    print("Type a message (ctrl-d to quit). Try: 'Remember that my city is Paris', 'What is the SLA uptime?'")
    try:
        while True:
            ask(input("you> "))
    except (EOFError, KeyboardInterrupt):
        h.lead.end_session(s)  # runs on exit (not per turn): extracts durable facts into memory
        print("\nsession consolidated to memory.")
