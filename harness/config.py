"""LLM configuration from environment / .env, and the one place that turns it into an adapter.

    LLM_PROVIDER   mock | openai | ollama | anthropic          (default: mock)
    LLM_ENDPOINT   base URL, e.g. http://host:8000/v1           (openai/ollama; optional for anthropic)
    LLM_NAME       model name as the server knows it            (e.g. gemma-4-31B-it, gemma4:31b)
    LLM_API_KEY    bearer token; any string for servers with auth disabled
    LLM_MAX_TOKENS / LLM_TEMPERATURE / LLM_TIMEOUT   optional generation knobs

Provider notes
- `openai` means "speaks the OpenAI chat-completions protocol": vLLM, Ollama's /v1, LM Studio,
  llama.cpp server, OpenAI itself, most gateways. `vllm` / `openai-compatible` are aliases.
- `ollama` is the same protocol with Ollama's local defaults filled in (endpoint, dummy key).
- Real environment variables win over .env, so `LLM_NAME=x uv run python app.py` is a one-off override.
- Lookup order for .env: $HARNESS_ENV_FILE, ./.env, then the repo root's .env.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_ALIASES = {"vllm": "openai", "openai-compatible": "openai", "openai_compatible": "openai", "claude": "anthropic"}
_OLLAMA_DEFAULT = "http://localhost:11434/v1"


def parse_env_line(line: str) -> tuple[str, str] | None:
    """KEY=value, optional `export `, quotes, and trailing ` # comment` on unquoted values.

    "LLM_PROVIDER=openai # ollama"  -> ("LLM_PROVIDER", "openai")     inline comment dropped
    'LLM_NAME="a # b"'              -> ("LLM_NAME", "a # b")           quotes protect the "#"
    "# note"  /  "" / "no equals"    -> None
    A "#" only starts a comment when preceded by a space, so URLs like http://h/#frag survive.
    """
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, _, val = line.partition("=")
    key = key.strip().removeprefix("export ").strip()
    val = val.strip()
    if val[:1] in "\"'" and val.count(val[0]) >= 2:  # quoted: take what is between the quotes, ignore the rest
        val = val[1 : val.index(val[0], 1)]
    else:
        val = val.split(" #", 1)[0].strip()
    return (key, val) if key else None


def load_dotenv(path: str | Path | None = None, override: bool = False) -> Path | None:
    """Load a .env file into os.environ (stdlib only). Returns the file used, or None.

    Real environment variables win unless override=True, so `LLM_NAME=x uv run python app.py` works.
    Only the FIRST file found is loaded (explicit path, else $HARNESS_ENV_FILE, ./.env, repo-root .env).
    """
    candidates = [Path(path)] if path else [Path(p) for p in (os.environ.get("HARNESS_ENV_FILE"),) if p] + [Path.cwd() / ".env", ROOT / ".env"]
    for p in candidates:
        if p.is_file():
            for line in p.read_text().splitlines():
                kv = parse_env_line(line)
                if kv and (override or kv[0] not in os.environ):
                    os.environ[kv[0]] = kv[1]
            return p
    return None


@dataclass
class LLMConfig:
    """Resolved model settings. Plain data so tests and CLIs can build or tweak one directly."""

    # Which adapter: "mock" | "openai" | "ollama" | "anthropic" (aliases normalised). From LLM_PROVIDER.
    provider: str = "mock"
    # Base URL including /v1 for OpenAI-style servers. e.g. "http://10.159.195.28:8000/v1". From LLM_ENDPOINT.
    endpoint: str = ""
    # Model id exactly as the server lists it. e.g. "gemma-4-31B-it" or "gemma4:31b". From LLM_NAME.
    name: str = ""
    # Bearer token; any text for servers without auth. e.g. "dummy". From LLM_API_KEY. Never printed.
    api_key: str = ""
    # Cap on tokens generated per call (NOT the context window). e.g. 1024. From LLM_MAX_TOKENS.
    max_tokens: int = 1024
    # Sampling randomness: 0 = most deterministic (best for evals), ~1 = varied. e.g. 0.0. From LLM_TEMPERATURE.
    temperature: float = 0.0
    # Seconds to wait for ONE HTTP response. e.g. 120. From LLM_TIMEOUT. (Big models can need 10+ s per call.)
    timeout: float = 120.0

    @classmethod
    def from_env(cls, provider: str | None = None) -> "LLMConfig":
        """Read LLM_* variables (call load_dotenv() first). `provider` overrides LLM_PROVIDER. Empty or
        unset values fall back to defaults; provider aliases (vllm -> openai) are normalised here."""
        e = os.environ.get
        p = (provider or e("LLM_PROVIDER") or "mock").strip().lower()
        p = _ALIASES.get(p, p)
        return cls(provider=p, endpoint=(e("LLM_ENDPOINT") or "").strip(), name=(e("LLM_NAME") or "").strip(),
                   api_key=e("LLM_API_KEY") or "", max_tokens=int(e("LLM_MAX_TOKENS") or 1024),
                   temperature=float(e("LLM_TEMPERATURE") or 0.0), timeout=float(e("LLM_TIMEOUT") or 120))

    def describe(self) -> str:
        """One-line, secret-free summary for logs: "openai model=gemma-4-31B-it endpoint=http://...". Never prints the key."""
        if self.provider == "mock":
            return "mock (offline, deterministic)"
        return f"{self.provider} model={self.name or '?'}" + (f" endpoint={self.endpoint}" if self.endpoint else "")


def make_llm(provider: str | None = None, cfg: LLMConfig | None = None):
    """Build the adapter named by config. `provider` overrides LLM_PROVIDER (used by --mock flags)."""
    from .llm import AnthropicLLM, MockLLM, OpenAICompatLLM

    cfg = cfg or LLMConfig.from_env(provider)
    # The one place that maps config -> adapter. Add a new provider here and in llm.py, nowhere else.
    if cfg.provider == "mock":
        return MockLLM()
    if cfg.provider == "ollama":  # same wire protocol as "openai"; just fill in Ollama's local defaults
        cfg.endpoint = cfg.endpoint or _OLLAMA_DEFAULT
        cfg.api_key = cfg.api_key or "ollama"
        cfg.provider = "openai"
    if cfg.provider == "openai":
        if not cfg.endpoint or not cfg.name:
            raise ValueError("LLM_PROVIDER=openai needs LLM_ENDPOINT and LLM_NAME (see .env.example)")
        return OpenAICompatLLM(cfg.endpoint, cfg.name, cfg.api_key or "dummy", cfg.max_tokens, cfg.temperature, cfg.timeout)
    if cfg.provider == "anthropic":
        return AnthropicLLM(model=cfg.name or None, max_tokens=cfg.max_tokens, api_key=cfg.api_key or None,
                            base_url=cfg.endpoint or None)
    raise ValueError(f"unknown LLM_PROVIDER '{cfg.provider}' (use mock, openai, ollama or anthropic)")
