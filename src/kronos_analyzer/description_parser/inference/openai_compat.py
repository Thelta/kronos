from __future__ import annotations

import json
import os
import re
from typing import Any

from ..config import DEFAULT_OPENAI_COMPAT_BASE_URL, ParserConfig
from ..errors import ConfigurationError
from .shared import BaseJsonInferenceProvider, PreparedJsonRequest, json_dumps


class OpenAICompatJsonProvider(BaseJsonInferenceProvider):
    provider_name = "openai"
    error_label = "OpenAI-compatible"
    no_thinking_debug_text = "[no reasoning returned]"
    log_provider = True

    def prepare_json_request(
        self,
        call_name: str,
        prompt: str,
        schema: dict[str, Any],
        config: ParserConfig,
    ) -> PreparedJsonRequest:
        api_key = config.api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ConfigurationError("DEEPSEEK_API_KEY or OPENAI_API_KEY is required for parsing")
        if not config.model_alias.strip():
            raise ConfigurationError("model cannot be empty")
        try:
            from openai import OpenAI
        except Exception as exc:  # pragma: no cover - depends on local installation
            raise ConfigurationError("openai is not installed; run `uv sync`") from exc

        body = openai_chat_body(prompt, schema, config, call_name)
        return PreparedJsonRequest(
            {
                "client": OpenAI(
                    api_key=api_key,
                    base_url=(config.base_url or DEFAULT_OPENAI_COMPAT_BASE_URL),
                    timeout=config.request_timeout_seconds,
                ),
                "body": body,
            },
            request_debug_text=json_dumps(body),
        )

    def send_json_request(self, request: PreparedJsonRequest, config: ParserConfig) -> object:
        payload = request.payload
        if not isinstance(payload, dict):  # pragma: no cover - defensive guard
            raise TypeError("OpenAI-compatible request payload must be a dict")
        client = payload["client"]
        body = payload["body"]
        if not isinstance(body, dict):  # pragma: no cover - defensive guard
            raise TypeError("OpenAI-compatible request body must be a dict")
        try:
            return client.chat.completions.create(**body)
        except TypeError as exc:
            if "response_format" not in str(exc):
                raise
            fallback_body = {key: value for key, value in body.items() if key != "response_format"}
            return client.chat.completions.create(**fallback_body)

    def extract_answer_text(self, response: object, response_dump: object) -> str:
        content = extract_message_content(response_dump)
        if content:
            return content
        reasoning = self.extract_thinking_text(response_dump)
        return extract_trailing_json(reasoning)

    def extract_thinking_text(self, response_dump: object) -> str:
        message = _first_message(response_dump)
        if not message:
            return ""
        chunks: list[str] = []
        for key in ("reasoning", "reasoning_content"):
            value = message.get(key)
            if isinstance(value, str) and value.strip():
                chunks.append(value.strip())
        return "\n\n".join(chunks)

    def finish_reason(self, response_dump: object) -> str:
        if not isinstance(response_dump, dict):
            return ""
        choices = response_dump.get("choices")
        if not isinstance(choices, list) or not choices:
            return ""
        first = choices[0]
        if not isinstance(first, dict):
            return ""
        return str(first.get("finish_reason") or "")

    def stopped_early_message(self, finish_reason: str, response_dump: object) -> str:
        return (
            f"OpenAI-compatible model stopped early ({finish_reason}); increase --max-tokens. "
            "For DeepSeek thinking mode, max_tokens includes reasoning_content and visible content. "
            f"visible_response_chars={len(extract_message_content(response_dump))}"
        )


def openai_chat_body(prompt: str, schema: dict[str, Any], config: ParserConfig, call_name: str) -> dict[str, object]:
    body: dict[str, object] = {
        "model": config.model_alias,
        "messages": [
            {
                "role": "system",
                "content": "Return a single valid JSON object only. Do not include markdown fences or text outside the JSON object.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": config.temperature,
        "top_p": config.top_p,
        "max_tokens": config.max_tokens,
        "seed": config.seed,
        "response_format": {"type": "json_object"},
    }
    extra_body = openai_compat_extra_body(config)
    if extra_body:
        body["extra_body"] = extra_body
    return body


def openai_compat_extra_body(config: ParserConfig) -> dict[str, object]:
    if not _is_deepseek_request(config):
        return {}
    thinking_type = "enabled" if config.include_thoughts else "disabled"
    extra_body: dict[str, object] = {"thinking": {"type": thinking_type}}
    effort = _deepseek_reasoning_effort(config.thinking_level)
    if config.include_thoughts and effort is not None:
        extra_body["reasoning_effort"] = effort
    return extra_body


def _is_deepseek_request(config: ParserConfig) -> bool:
    base_url = (config.base_url or DEFAULT_OPENAI_COMPAT_BASE_URL).lower()
    return "deepseek.com" in base_url or config.model_alias.lower().startswith("deepseek-")


def _deepseek_reasoning_effort(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized in {"xhigh", "max"}:
        return "max"
    if normalized in {"low", "medium", "high"}:
        return "high"
    return None


def _first_message(response_dump: object) -> dict[str, object] | None:
    if not isinstance(response_dump, dict):
        return None
    choices = response_dump.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first = choices[0]
    if not isinstance(first, dict):
        return None
    message = first.get("message")
    return message if isinstance(message, dict) else None


def extract_message_content(response_dump: object) -> str:
    message = _first_message(response_dump)
    content = message.get("content") if message else None
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        texts = [str(part.get("text", "")) for part in content if isinstance(part, dict) and part.get("text")]
        return "".join(texts).strip()
    return ""


def extract_trailing_json(text: str) -> str:
    stripped = text.strip()
    for start_char, end_char in (("{", "}"), ("[", "]")):
        start = stripped.rfind(start_char)
        if start < 0:
            continue
        candidate = stripped[start:]
        end = candidate.rfind(end_char)
        if end < 0:
            continue
        candidate = candidate[: end + 1]
        try:
            json.loads(candidate)
        except json.JSONDecodeError:
            continue
        return candidate
    fenced = re.search(r"```(?:json)?\s*(\{.*\}|\[.*\])\s*```", stripped, re.DOTALL | re.IGNORECASE)
    if fenced:
        candidate = fenced.group(1)
        try:
            json.loads(candidate)
        except json.JSONDecodeError:
            return ""
        return candidate
    return ""
