from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from legal_conclusion.config import (
    DEFAULT_BASE_URL, DEFAULT_MODEL, DEFAULT_PROJECT_ROOT, DEFAULT_THINKING_MODE, thinking_parameters,
)

EVALUATION_DATASET = "input/final/final_570_rule_conclusion_revised.jsonl"


def _integer(env, key: str, default: int, *, minimum: int = 1) -> int:
    try:
        value = int(env.get(key, str(default)))
        if value >= minimum:
            return value
    except ValueError:
        pass
    raise ValueError(f"{key} must be an integer >= {minimum}")


def _float(env, key: str, default: int, *, positive: bool) -> float:
    try:
        value = float(env.get(key, str(default)))
        if isfinite(value) and (value > 0 if positive else value >= 0):
            return value
    except ValueError:
        pass
    raise ValueError(f"{key} must be finite and {'positive' if positive else 'nonnegative'}")


def _thinking(env, role: str, model: str) -> dict:
    model_name = model.casefold()
    deepseek = ("deepseek" in model_name and re.search(r"v4(?:\D|$)", model_name) is not None
                and "qwen" not in model_name and "llama" not in model_name)
    mode = env.get(f"{role}_THINKING_MODE", "").strip().lower()
    effort = env.get(f"{role}_REASONING_EFFORT", "").strip()
    if effort:
        if not deepseek or mode in {"default", "none", "off", "deepseek_vllm_off", "qwen3_on", "qwen3_off"}:
            raise ValueError(f"{role}_REASONING_EFFORT requires a DeepSeek V4 model with thinking enabled")
        if mode:
            thinking_parameters(mode, f"{role}_THINKING_MODE")
        return thinking_parameters(effort, f"{role}_REASONING_EFFORT")
    if not mode:
        mode = DEFAULT_THINKING_MODE if deepseek and role == "JUDGE" else "default"
    if mode in {"default", "none"}:
        return {}
    if mode in {"qwen3_on", "qwen3_off"} and "qwen3" in model_name:
        return {"chat_template_kwargs": {"enable_thinking": mode == "qwen3_on"}}
    if deepseek:
        return thinking_parameters(mode, f"{role}_THINKING_MODE")
    raise ValueError(f"{role}_THINKING_MODE={mode!r} is incompatible with {model!r}; use default or the model's mode")


@dataclass(frozen=True)
class Endpoint:
    base_url: str
    model: str
    api_key: str = field(repr=False)
    max_output_tokens: int
    concurrency: int
    thinking: dict
    response_format: str | None

    @classmethod
    def from_env(cls, env, role: str) -> Endpoint:
        judge = role == "JUDGE"
        url_key = f"{role}_BASE_URL"
        default_url = DEFAULT_BASE_URL if judge else "http://127.0.0.1:8001/v1"
        url = env.get(url_key, default_url).strip().rstrip("/").removesuffix("/chat/completions").rstrip("/")
        parts = urlsplit(url)
        if (parts.scheme not in {"http", "https"} or not parts.hostname or parts.username is not None
                or parts.query or parts.fragment or parts.port == 0):
            raise ValueError(f"{url_key} must be an HTTP(S) URL without credentials, query or fragment")
        model = env.get(f"{role}_MODEL", DEFAULT_MODEL if judge else "Qwen/Qwen3-4B").strip()
        if not model:
            raise ValueError(f"{role}_MODEL cannot be blank")
        response_format = env.get("JUDGE_RESPONSE_FORMAT", "json_schema") if judge else None
        if judge and response_format not in {"json_schema", "json_object"}:
            raise ValueError("JUDGE_RESPONSE_FORMAT must be json_schema or json_object")
        return cls(url, model, env.get(f"{role}_API_KEY", "EMPTY"),
                   _integer(env, f"{role}_MAX_OUTPUT_TOKENS", 65536 if judge else 32768),
                   _integer(env, f"{role}_CONCURRENCY", 100), _thinking(env, role, model), response_format)

    def request_settings(self) -> dict:
        return {"base_url": self.base_url, "model": self.model, "max_output_tokens": self.max_output_tokens,
                "response_format": self.response_format, **self.thinking}


@dataclass(frozen=True)
class EvaluationConfig:
    input_path: Path
    output_dir: Path
    generation_path: Path | None
    run_id: str
    mode: str
    resume: bool
    limit: int | None
    expected_count: int
    batch_size: int
    generator: Endpoint
    judge: Endpoint
    api_timeout: float
    api_max_retries: int
    judge_json_retries: int
    retry_backoff: float

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run_id

    @classmethod
    def from_env(cls, env=None) -> EvaluationConfig:
        env = os.environ if env is None else env
        root = Path(env.get("PROJECT_ROOT") or DEFAULT_PROJECT_ROOT)
        mode = env.get("MODE", "full")
        if mode not in {"full", "judge-only", "validate-only"}:
            raise ValueError("MODE must be full, judge-only or validate-only")
        resume = env.get("RESUME", "0")
        if resume not in {"0", "1"}:
            raise ValueError("RESUME must be 0 or 1")
        run_id = env.get("RUN_ID")
        if not run_id and resume == "1":
            raise ValueError("RESUME=1 requires the original RUN_ID")
        if not run_id:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"{stamp}-{uuid4().hex[:8]}"
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id):
            raise ValueError("RUN_ID must start with a letter or digit and use letters, digits, _, . or -")
        expected_count = _integer(env, "EXPECTED_COUNT", 570)
        limit = None if env.get("LIMIT", "all") == "all" else _integer(env, "LIMIT", expected_count)
        if limit is not None and limit > expected_count:
            raise ValueError("LIMIT must be all or <= EXPECTED_COUNT")
        origin = env.get("GENERATION_JSONL") if mode == "judge-only" else None
        if mode == "judge-only" and not origin:
            raise ValueError("MODE=judge-only requires GENERATION_JSONL")
        return cls(
            input_path=Path(env.get("INPUT_JSONL") or root / EVALUATION_DATASET).resolve(),
            output_dir=Path(env.get("OUTPUT_DIR") or root / "outputs/evaluation").resolve(),
            generation_path=Path(origin).resolve() if origin else None,
            run_id=run_id, mode=mode, resume=resume == "1", limit=limit, expected_count=expected_count,
            batch_size=_integer(env, "BATCH_SIZE", 100),
            generator=Endpoint.from_env(env, "GENERATOR"), judge=Endpoint.from_env(env, "JUDGE"),
            api_timeout=_float(env, "API_TIMEOUT_SECONDS", 1800, positive=True),
            api_max_retries=_integer(env, "API_MAX_RETRIES", 3, minimum=0),
            judge_json_retries=_integer(env, "JUDGE_JSON_RETRIES", 2, minimum=0),
            retry_backoff=_float(env, "RETRY_BACKOFF_SECONDS", 2, positive=False),
        )
