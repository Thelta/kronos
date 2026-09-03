from __future__ import annotations

from typing import Any

from ..config import ParserConfig
from .openai_compat import OpenAICompatJsonProvider

_PROVIDER = OpenAICompatJsonProvider()


def generate_json(call_name: str, prompt: str, schema: dict[str, Any], config: ParserConfig) -> tuple[str, dict[str, Any]]:
    return _PROVIDER.generate_json(call_name, prompt, schema, config)
