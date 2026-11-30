from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from importlib.resources import files
from uuid import uuid4

import httpx

from .config import Config, thinking_parameters
from .schema import parse_response, schema

log = logging.getLogger(__name__)
GENERATOR = "rubric_generator"
JUDGE = "rubric_quality_judge"


class TechnicalError(RuntimeError):
    def __init__(self, message: str, calls: list[dict]):
        super().__init__(message)
        self.calls = calls


class PermanentHTTPError(RuntimeError):
    pass


class InvalidResponse(ValueError):
    pass


def server_error_details(response: httpx.Response, api_key: str) -> dict[str, str]:
    """Extract the provider's error without storing the request or raw response."""
    try:
        payload = response.json()
    except (ValueError, RecursionError):
        payload = None

    raw = payload.get("error", payload) if isinstance(payload, dict) else payload
    if isinstance(raw, str):
        raw = {"message": raw}
    elif not isinstance(raw, dict):
        raw = {}
    detail = raw.get("detail")
    if isinstance(detail, str):
        raw = {**raw, "message": raw.get("message") or detail}
    elif isinstance(detail, list) and detail and isinstance(detail[0], dict):
        item = detail[0]
        location = item.get("loc")
        param = None
        if isinstance(location, list):
            param = ".".join(str(part) for part in location if isinstance(part, (str, int)))
        raw = {**raw, "message": raw.get("message") or item.get("msg"),
               "param": raw.get("param") or param, "type": raw.get("type") or item.get("type")}
    if not raw.get("message") and response.headers.get("content-type", "").lower().startswith("text/plain"):
        raw = {**raw, "message": response.text}

    result = {}
    for field in ("message", "type", "code", "param"):
        value = raw.get(field)
        if isinstance(value, (str, int)) and not isinstance(value, bool):
            value = str(value)
            if api_key and api_key != "EMPTY":
                value = value.replace(api_key, "[redacted]")
            value = re.sub(r"(?i)\bbearer\s+[^\s,;]+", "Bearer [redacted]", value)
            value = " ".join(value.split())
            if value:
                result[field] = value[:500] + "…" if len(value) > 500 else value
    return result


def messages_for(stage: str, payload: dict, repair: str | None) -> list[dict]:
    prompts = files("legal_conclusion").joinpath("prompts")

    if stage == "revision":
        system = prompts.joinpath("generator.txt").read_text("utf-8")
        system += "\n\n" + prompts.joinpath("revision.txt").read_text("utf-8")
    else:
        filename = "generator.txt" if stage == "generation" else "quality_judge.txt"
        system = prompts.joinpath(filename).read_text("utf-8")
    system += "\nSchema JSON bắt buộc:\n" + json.dumps(schema(stage), ensure_ascii=False)
    if repair:
        system += "\nPhản hồi trước không hợp lệ: " + repair + ". Hãy trả lại JSON đầy đủ theo schema."
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, allow_nan=False)},
    ]


class APIClient:
    def __init__(self, config: Config, role: str, transport: httpx.AsyncBaseTransport | None = None):
        self.config = config
        self.role = role
        self.settings = config.generator if role == GENERATOR else config.judge
        self.thinking = thinking_parameters(self.settings.thinking_mode)
        self.http = httpx.AsyncClient(
            timeout=config.api_timeout, transport=transport, trust_env=False,
            limits=httpx.Limits(max_connections=config.concurrency, max_keepalive_connections=config.concurrency),
        )

    async def close(self) -> None:
        await self.http.aclose()

    def body(self, stage: str, payload: dict, repair: str | None = None) -> dict:
        response_format = {"type": self.settings.response_format}
        if self.settings.response_format == "json_schema":
            response_format["json_schema"] = {"name": f"conclusion_{stage}", "strict": True, "schema": schema(stage)}
        return {
            "model": self.settings.model, "messages": messages_for(stage, payload, repair),
            "stream": False, "max_tokens": self.settings.max_output_tokens, "response_format": response_format,
            **self.thinking,
        }

    async def _backoff(self, attempt: int, retry_after: float = 0) -> None:
        delay = max(retry_after, min(60, self.config.retry_backoff * 2 ** min(attempt, 30)))
        if delay:
            await asyncio.sleep(delay + random.uniform(0, min(delay / 4, 1)))

    async def _complete(self, body: dict, doc_name: str, stage: str, calls: list[dict]) -> tuple[str, dict]:
        request_id = uuid4().hex
        for attempt in range(self.config.api_max_retries + 1):
            start = time.monotonic()
            call = {
                "role": self.role, "stage": stage, "request_id": request_id, "attempt": attempt + 1,
                "model": self.settings.model, "thinking_parameters": self.thinking,
                "max_tokens": body["max_tokens"], "response_format": body["response_format"]["type"],
            }
            calls.append(call)
            log.info("API role=%s doc_name=%s stage=%s request=%s attempt=%d",
                     self.role, doc_name, stage, request_id, attempt + 1)
            retry_after = 0.0
            try:
                response = await self.http.post(
                    self.settings.base_url + "/chat/completions", json=body,
                    headers={"Authorization": f"Bearer {self.settings.api_key}", "X-Request-ID": request_id},
                )
                status = response.status_code
                call["status_code"] = status
                if not response.is_success:
                    details = server_error_details(response, self.settings.api_key)
                    if details:
                        call["server_error"] = details
                    if status in {408, 409, 429} or status >= 500:
                        try:
                            retry_after = max(0.0, min(float(response.headers.get("retry-after", "0")), 60.0))
                        except ValueError:
                            pass
                        raise httpx.HTTPStatusError(f"HTTP {status}", request=response.request, response=response)
                    message = details.get("message") or response.reason_phrase
                    field = f" [{details['param']}]" if details.get("param") else ""
                    raise PermanentHTTPError(f"{self.role} HTTP {status}{field}: {message}")
                try:
                    data = response.json()
                    choice = data["choices"][0]
                    content = choice["message"]["content"]
                    finish_reason = choice.get("finish_reason")
                except (ValueError, KeyError, IndexError, TypeError, AttributeError):
                    raise InvalidResponse("Malformed chat completion envelope") from None

                call["finish_reason"] = finish_reason
                if finish_reason not in ("stop", None):
                    raise InvalidResponse("Incomplete chat completion")
                if not isinstance(content, str) or not content.strip():
                    raise InvalidResponse("Missing final message.content")
                # Only the final message content is ever consumed.
                return content, call
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                category = f"HTTP {call['status_code']}" if isinstance(exc, httpx.HTTPStatusError) else type(exc).__name__
                call["error"] = category
                log.warning("Transient API error role=%s doc_name=%s stage=%s error=%s",
                            self.role, doc_name, stage, category)
                if attempt == self.config.api_max_retries:
                    raise TechnicalError(f"Exhausted HTTP retries: {category}", calls) from None
            except (PermanentHTTPError, InvalidResponse) as exc:
                call["error"] = str(exc)
                raise
            finally:
                call["latency_seconds"] = time.monotonic() - start
            await self._backoff(attempt, retry_after)
        raise AssertionError("Unreachable HTTP retry state")

    async def request(self, doc_name: str, stage: str, payload: dict) -> tuple[dict, list[dict]]:
        calls = []
        repair = None
        for attempt in range(self.config.json_retries + 1):
            try:
                content, call = await self._complete(self.body(stage, payload, repair), doc_name, stage, calls)
                try:
                    return parse_response(content, stage, candidate=payload.get("candidate")), calls
                except (ValueError, RecursionError) as exc:
                    call["error"] = str(exc)
                    raise InvalidResponse(str(exc)) from None
            except PermanentHTTPError as exc:
                raise TechnicalError(str(exc), calls) from None
            except InvalidResponse as exc:
                repair = str(exc)
                log.warning("Structured output rejected role=%s doc_name=%s stage=%s error=%s",
                            self.role, doc_name, stage, repair)
                if attempt < self.config.json_retries:
                    await self._backoff(attempt)
        raise TechnicalError(f"Exhausted JSON retries: {repair}", calls)
