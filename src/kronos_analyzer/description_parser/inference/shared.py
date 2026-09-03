from __future__ import annotations

from dataclasses import dataclass
import json
import re
import sys
import time
from typing import Any, Protocol

from ..config import ParserConfig
from ..errors import BackendError


@dataclass(frozen=True, slots=True)
class PreparedJsonRequest:
    payload: object
    request_debug_text: str | None = None


class JsonInferenceProvider(Protocol):
    provider_name: str
    error_label: str
    no_thinking_debug_text: str
    log_provider: bool

    def prepare_json_request(
        self,
        call_name: str,
        prompt: str,
        schema: dict[str, Any],
        config: ParserConfig,
    ) -> PreparedJsonRequest: ...

    def send_json_request(self, request: PreparedJsonRequest, config: ParserConfig) -> object: ...

    def dump_response(self, response: object) -> object: ...

    def extract_answer_text(self, response: object, response_dump: object) -> str: ...

    def extract_thinking_text(self, response_dump: object) -> str: ...

    def finish_reason(self, response_dump: object) -> str: ...

    def stopped_early_message(self, finish_reason: str, response_dump: object) -> str: ...

    def generate_json(
        self,
        call_name: str,
        prompt: str,
        schema: dict[str, Any],
        config: ParserConfig,
    ) -> tuple[str, dict[str, Any]]: ...


class BaseJsonInferenceProvider:
    provider_name = ""
    error_label = "Model"
    no_thinking_debug_text = "[no reasoning returned]"
    log_provider = True

    def prepare_json_request(
        self,
        call_name: str,
        prompt: str,
        schema: dict[str, Any],
        config: ParserConfig,
    ) -> PreparedJsonRequest:
        raise NotImplementedError

    def send_json_request(self, request: PreparedJsonRequest, config: ParserConfig) -> object:
        raise NotImplementedError

    def dump_response(self, response: object) -> object:
        if isinstance(response, (dict, list)):
            return response
        return dump_response(response)

    def extract_answer_text(self, response: object, response_dump: object) -> str:
        raise NotImplementedError

    def extract_thinking_text(self, response_dump: object) -> str:
        raise NotImplementedError

    def finish_reason(self, response_dump: object) -> str:
        return ""

    def stopped_early_message(self, finish_reason: str, response_dump: object) -> str:
        return f"{self.error_label} model stopped early ({finish_reason})"

    def generate_json(
        self,
        call_name: str,
        prompt: str,
        schema: dict[str, Any],
        config: ParserConfig,
    ) -> tuple[str, dict[str, Any]]:
        request = self.prepare_json_request(call_name, prompt, schema, config)
        request_id = request_id_for_call(call_name)
        prompt_chars = len(prompt)
        prompt_lines = prompt.count("\n") + 1
        provider_log = f" provider={self.provider_name}" if self.log_provider else ""
        log_request(
            config,
            f"[model] start id={request_id} call={call_name}{provider_log} model={config.model_alias} "
            f"prompt_chars={prompt_chars} prompt_lines={prompt_lines} include_thoughts={config.include_thoughts}",
        )
        write_request_debug(config, request_id, call_name, "prompt.txt", prompt)
        if request.request_debug_text is not None:
            write_request_debug(config, request_id, call_name, "request.json", request.request_debug_text)

        started = time.monotonic()
        response: object | None = None
        attempts = max(config.model_retries, 0) + 1
        for attempt in range(1, attempts + 1):
            try:
                response = self.send_json_request(request, config)
                break
            except Exception as exc:
                elapsed_ms = int((time.monotonic() - started) * 1000)
                if attempt < attempts and is_retryable_model_error(exc):
                    delay = config.retry_delay_seconds * (2 ** (attempt - 1))
                    log_request(
                        config,
                        f"[model] retry id={request_id} call={call_name}{provider_log} attempt={attempt}/{attempts} "
                        f"elapsed_ms={elapsed_ms} delay_s={delay:g} error={exc}",
                    )
                    if delay > 0:
                        time.sleep(delay)
                    continue
                log_request(
                    config,
                    f"[model] error id={request_id} call={call_name}{provider_log} attempt={attempt}/{attempts} "
                    f"elapsed_ms={elapsed_ms} error={exc}",
                )
                raise BackendError(f"{self.error_label} model inference failed after {attempt} attempt(s): {exc}") from exc

        if response is None:  # pragma: no cover - defensive guard
            raise BackendError(f"{self.error_label} model inference failed without a response")

        response_dump = self.dump_response(response)
        finish_reason = self.finish_reason(response_dump)
        if finish_reason in {"length", "max_output_tokens"}:
            write_request_debug(config, request_id, call_name, "response.full.json", json_dumps(response_dump))
            raise BackendError(self.stopped_early_message(finish_reason, response_dump))

        text = self.extract_answer_text(response, response_dump)
        if not text:
            elapsed_ms = int((time.monotonic() - started) * 1000)
            log_request(config, f"[model] empty id={request_id} call={call_name}{provider_log} elapsed_ms={elapsed_ms}")
            raise BackendError(f"{self.error_label} model returned empty content: {response_dump}")

        elapsed_ms = int((time.monotonic() - started) * 1000)
        thinking_text = self.extract_thinking_text(response_dump)
        write_request_debug(config, request_id, call_name, "response.json", text)
        write_request_debug(config, request_id, call_name, "response.full.json", json_dumps(response_dump))
        if config.include_thoughts:
            write_request_debug(
                config,
                request_id,
                call_name,
                "thinking.txt",
                thinking_text or self.no_thinking_debug_text,
            )
        log_request(
            config,
            f"[model] done id={request_id} call={call_name}{provider_log} elapsed_ms={elapsed_ms} "
            f"response_chars={len(text)} thinking_chars={len(thinking_text)}",
        )
        return text, {
            "request_id": request_id,
            "call": call_name,
            "provider": self.provider_name,
            "model": config.model_alias,
            "prompt_chars": prompt_chars,
            "prompt_lines": prompt_lines,
            "elapsed_ms": elapsed_ms,
            "text": text,
            "include_thoughts": config.include_thoughts,
            "thinking_budget": config.thinking_budget,
            "thinking_level": config.thinking_level,
            "thinking": thinking_text,
            "thinking_available": bool(thinking_text),
            "response": response_dump,
        }


def dump_response(response: object) -> object:
    if hasattr(response, "model_dump"):
        try:
            return response.model_dump(mode="json", exclude_none=True)
        except TypeError:
            try:
                return response.model_dump(exclude_none=True)
            except Exception:
                pass
        except Exception:
            pass
    if hasattr(response, "to_json_dict"):
        try:
            return response.to_json_dict()
        except Exception:
            pass
    return repr(response)


def is_retryable_model_error(exc: Exception) -> bool:
    text = str(exc)
    status_codes = [int(match) for match in re.findall(r"\b([1-5]\d\d)\b", text)]
    if any(code >= 500 for code in status_codes):
        return True
    if 429 in status_codes:
        return True
    return any(
        marker in text
        for marker in (
            "DEADLINE_EXCEEDED",
            "Deadline expired",
            "timed out",
            "TimeoutError",
            "ReadTimeout",
            "DeadlineExceeded",
            "network error:",
        )
    )


def json_dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, default=repr)


def request_id_for_call(call_name: str) -> str:
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "-", call_name).strip("-") or "request"
    return f"{int(time.time() * 1000)}-{safe_name}"


def log_request(config: ParserConfig, message: str) -> None:
    if config.request_log:
        print(message, file=sys.stderr, flush=True)


def write_request_debug(
    config: ParserConfig,
    request_id: str,
    call_name: str,
    filename: str,
    content: str,
) -> None:
    if config.prompt_output_dir is None:
        return
    safe_call = re.sub(r"[^A-Za-z0-9_.-]+", "-", call_name).strip("-") or "request"
    request_dir = config.prompt_output_dir / f"{request_id}-{safe_call}"
    request_dir.mkdir(parents=True, exist_ok=True)
    (request_dir / filename).write_text(content.rstrip() + "\n", encoding="utf-8")
