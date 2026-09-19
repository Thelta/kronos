from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_ALIAS = "deepseek-flash"
DEFAULT_OPENAI_COMPAT_BASE_URL = "https://api.deepseek.com"


@dataclass(frozen=True, slots=True)
class ParserConfig:
    model_alias: str = DEFAULT_MODEL_ALIAS
    base_url: str = ""
    seed: int = 123
    max_tokens: int = 8192
    temperature: float = 0.0
    top_p: float = 1.0
    api_key: str | None = None
    request_log: bool = False
    prompt_output_dir: Path | None = None
    # Reasoning is expensive and produces no material benefit for the normal
    # deterministic-first workflow.  It remains an explicit opt-in.
    include_thoughts: bool = False
    thinking_budget: int | None = None
    thinking_level: str | None = None
    model_retries: int = 2
    retry_delay_seconds: float = 1.0
    request_timeout_seconds: float = 180.0
