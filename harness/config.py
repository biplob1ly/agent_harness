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
    """KEY=value, optional `export `, quotes, and trailing ` # comment` on unquoted values."""
    line = line.strip()
    if not line or line.startswith("#") or "=" not in line:
        return None
    key, _, val = line.partition("=")
    key = key.strip().removeprefix("export ").strip()
    val = val.strip()
    if val[:1] in "\"'" and val.count(val[0]) >= 2:
        val = val[1 : val.index(val[0], 1)]
    else:
        val = val.split(" #", 1)[0].strip()
    return (key, val) if key else None


def load_dotenv(path: str | Path | None = None, override: bool = False) -> Path | None:
    """Load a .env file into os.environ (stdlib only). Returns the file used, or None."""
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
    provider: str = "mock"
    endpoint: str = ""
    name: str = ""
    api_key: str = ""
    max_tokens: int = 1024
    temperature: float = 0.0
    timeout: float = 120.0

    @classmethod
    def from_env(cls, provider: str | None = None) -> "LLMConfig":
        e = os.environ.get
        p = (provider or e("LLM_PROVIDER") or "mock").strip().lower()
        p = _ALIASES.get(p, p)
        return cls(provider=p, endpoint=(e("LLM_ENDPOINT") or "").strip(), name=(e("LLM_NAME") or "").strip(),
                   api_key=e("LLM_API_KEY") or "", max_tokens=int(e("LLM_MAX_TOKENS") or 1024),
                   temperature=float(e("LLM_TEMPERATURE") or 0.0), timeout=float(e("LLM_TIMEOUT") or 120))

    def describe(self) -> str:
        if self.provider == "mock":
            return "mock (offline, deterministic)"
        return f"{self.provider} model={self.name or '?'}" + (f" endpoint={self.endpoint}" if self.endpoint else "")


def make_llm(provider: str | None = None, cfg: LLMConfig | None = None):
    """Build the adapter named by config. `provider` overrides LLM_PROVIDER (used by --mock flags)."""
    from .llm import AnthropicLLM, MockLLM, OpenAICompatLLM

    cfg = cfg or LLMConfig.from_env(provider)
    if cfg.provider == "mock":
        return MockLLM()
    if cfg.provider == "ollama":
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
