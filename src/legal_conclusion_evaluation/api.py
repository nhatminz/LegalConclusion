from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from functools import lru_cache
from importlib.resources import files
from uuid import uuid4

import httpx

from legal_conclusion.api import InvalidResponse, PermanentHTTPError, TechnicalError, server_error_details

from .config import Endpoint, EvaluationConfig
from .scoring import judge_schema

log = logging.getLogger(__name__)


@lru_cache
def prompt_text(name: str) -> str:
    return files(__package__).joinpath("prompts", f"evaluate_{name}.txt").read_text("utf-8")


class EvaluationClient:
    def __init__(self, config: EvaluationConfig, endpoint: Endpoint, stage: str, transport=None):
        self.config = config
        self.endpoint = endpoint
        self.stage = stage
        self.http = httpx.AsyncClient(
            timeout=config.api_timeout, transport=transport, trust_env=False,
            limits=httpx.Limits(max_connections=endpoint.concurrency, max_keepalive_connections=endpoint.concurrency),
        )

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.http.aclose()

    def _body(self, payload: dict | str, repair: str | None) -> dict:
        judge = self.endpoint.response_format is not None
        system = prompt_text("judge" if judge else "model")
        if judge:
            system += "\nSchema JSON bắt buộc:\n" + json.dumps(judge_schema(), ensure_ascii=False)
        if repair:
            system += "\nPhản hồi trước chưa hợp lệ. " + repair + ". Trả lại JSON đầy đủ theo schema."
        body = {
            "model": self.endpoint.model, "stream": False, "max_tokens": self.endpoint.max_output_tokens,
            **self.endpoint.thinking,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": payload if isinstance(payload, str) else json.dumps(
                    payload, ensure_ascii=False, allow_nan=False,
                )},
            ],
        }
        if judge:
            response_format = {"type": self.endpoint.response_format}
            if self.endpoint.response_format == "json_schema":
                response_format["json_schema"] = {"name": "conclusion_evaluation", "strict": True, "schema": judge_schema()}
            body["response_format"] = response_format
        return body

    async def _backoff(self, attempt: int, retry_after: float = 0) -> None:
        delay = max(retry_after, min(60, self.config.retry_backoff * 2 ** min(attempt, 30)))
        if delay:
            await asyncio.sleep(delay + random.uniform(0, min(delay / 4, 1)))

    async def _post(self, doc_name: str, body: dict, calls: list[dict]) -> tuple[str, dict]:
        for attempt in range(self.config.api_max_retries + 1):
            request_id = uuid4().hex
            call = {"request_id": request_id, "stage": self.stage, "attempt": attempt + 1,
                    "max_tokens": body["max_tokens"], "thinking_parameters": self.endpoint.thinking,
                    "response_format": self.endpoint.response_format}
            calls.append(call)
            started = time.monotonic()
            retry_after = 0.0
            log.info("API request stage=%s doc_name=%s request=%s attempt=%d", self.stage, doc_name, request_id, attempt + 1)
            try:
                response = await self.http.post(
                    self.endpoint.base_url + "/chat/completions", json=body,
                    headers={"Authorization": f"Bearer {self.endpoint.api_key}", "X-Request-ID": request_id},
                )
                status = response.status_code
                call["status_code"] = status
                if not response.is_success:
                    details = server_error_details(response, self.endpoint.api_key)
                    call["server_error"] = details
                    message = f"HTTP {status}: {details.get('message') or response.reason_phrase}"
                    if status not in (408, 409, 429) and status < 500:
                        raise PermanentHTTPError(message)
                    try:
                        retry_after = max(0.0, min(float(response.headers.get("retry-after", "0")), 60.0))
                    except ValueError:
                        pass
                    raise httpx.HTTPStatusError(message, request=response.request, response=response)
                try:
                    envelope = response.json()
                    choice = envelope["choices"][0]
                    content = choice["message"].get("content")
                    reason = choice.get("finish_reason")
                except (IndexError, KeyError, ValueError, TypeError, AttributeError, RecursionError):
                    raise InvalidResponse("Malformed chat completion envelope") from None
                call["finish_reason"] = reason
                usage = envelope.get("usage")
                if isinstance(usage, dict):
                    call["usage"] = {key: usage[key] for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                                     if type(usage.get(key)) is int}
                allowed = ("stop", None, "length") if self.stage == "generation" else ("stop", None)
                if reason not in allowed:
                    raise InvalidResponse("Incomplete chat completion")
                if not isinstance(content, str) or not content.strip():
                    raise InvalidResponse("Missing final message.content")
                return content, call
            except PermanentHTTPError as exc:
                call["error"] = str(exc)
                raise TechnicalError(f"{self.stage}: {exc}", calls) from None
            except (httpx.TransportError, httpx.HTTPStatusError, InvalidResponse) as exc:
                detail = type(exc).__name__ if isinstance(exc, httpx.TransportError) else str(exc)
                call["error"] = detail
                log.warning("API failure stage=%s doc_name=%s request=%s error=%s", self.stage, doc_name, request_id, detail)
                if attempt == self.config.api_max_retries:
                    raise TechnicalError(f"{self.stage}: exhausted API attempts: {detail}", calls) from None
            finally:
                call["latency_seconds"] = time.monotonic() - started
            await self._backoff(attempt, retry_after)
        raise AssertionError("Unreachable API retry state")

    async def request(self, doc_name: str, payload: dict | str, *, parse=None) -> tuple[str, list[dict] | None, list[dict]]:
        calls = []
        repair = None
        attempts = self.config.judge_json_retries + 1 if parse is not None else 1
        for attempt in range(attempts):
            content, call = await self._post(doc_name, self._body(payload, repair), calls)
            if parse is None:
                return content, None, calls
            try:
                return content, parse(content), calls
            except (ValueError, RecursionError) as exc:
                repair = str(exc)
                call["error"] = repair
                log.warning("Judge validation failed doc_name=%s request=%s error=%s", doc_name, call["request_id"], repair)
                if attempt < attempts - 1:
                    await self._backoff(attempt)
        raise TechnicalError(f"evaluation: exhausted Judge JSON attempts: {repair}", calls)
