from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

SHARED_USERS = Path("/workspace/storage-shared/nlp/users")
DEFAULT_PROJECT_ROOT = SHARED_USERS / "minhpn19/LegalConclusion"
DEFAULT_CONCLUSION_SOURCE = (
    SHARED_USERS / "minhpn19/LegalApplication/input/input_temp_18_11/input_conclusion.jsonl"
)
DEFAULT_APPLICATION_SOURCE = SHARED_USERS / "haipl/IssueSpotting/600_rule_application_v2.jsonl"
PREPARED_DATASET = "input/temp_570_conclusion.jsonl"
FINAL_DATASET = "input/final/final_570_rule_conclusion.jsonl"
MAX_REVISIONS = 4
MAX_CONCURRENCY = 100
DEFAULT_BASE_URL = "http://172.29.116.48:8000/v1"
DEFAULT_MODEL = "DeepSeek-V4.1-Flash-1017"
DEFAULT_THINKING_MODE = "deepseek_vllm_max"


def thinking_parameters(mode: str, variable: str = "THINKING_MODE") -> dict:
    """Match the DeepSeek vLLM template controls used in LegalApplication."""
    value = mode.strip().lower().removeprefix("deepseek_vllm_")
    efforts = {"low": 25, "high": 50, "xhigh": 75, "max": 100}
    accepted = "1..100, low, high, xhigh or max"
    if not variable.endswith("REASONING_EFFORT"):
        if value in {"default", "none"}:
            return {}
        if value in {"on", "off"}:
            return {"chat_template_kwargs": {"thinking": value == "on"}}
        accepted += ", on, off or default"
    if value in efforts:
        budget = efforts[value]
    elif re.fullmatch(r"[0-9]{1,3}", value) and 1 <= int(value) <= 100:
        budget = int(value)
    else:
        raise ValueError(f"{variable} must be {accepted}, got {mode!r}")
    return {"chat_template_kwargs": {"thinking": True, "reasoning_effort": budget}}


def role_thinking_mode(env, role: str) -> str:
    variables = (f"{role}_REASONING_EFFORT", f"{role}_THINKING_MODE", "REASONING_EFFORT", "THINKING_MODE")
    for variable in variables:
        if value := env.get(variable):
            thinking_parameters(value, variable)
            return value
    return DEFAULT_THINKING_MODE


@dataclass(frozen=True)
class ModelConfig:
    base_url: str
    model: str
    thinking_mode: str
    max_output_tokens: int
    response_format: str
    api_key: str = field(repr=False)

    @classmethod
    def from_env(cls, env, role: str) -> ModelConfig:
        def setting(name, default):
            key = f"{role}_{name}"
            value = env.get(key)
            return (key, value) if value else (name, env.get(name) or default)

        url_key, url = setting("BASE_URL", DEFAULT_BASE_URL)
        base_url = url.strip().rstrip("/").removesuffix("/chat/completions").rstrip("/")
        try:
            parts = urlsplit(base_url)
            valid_url = (parts.scheme in {"http", "https"} and parts.hostname and parts.username is None
                         and not parts.query and not parts.fragment and parts.port != 0)
        except ValueError:
            valid_url = False
        if not valid_url:
            raise ValueError(f"{url_key} must be an HTTP(S) endpoint without credentials, query or fragment")

        model_key, model = setting("MODEL", DEFAULT_MODEL)
        if not model.strip():
            raise ValueError(f"{model_key} must be nonempty")
        token_key, tokens = setting("MAX_OUTPUT_TOKENS", "65536")
        try:
            max_output_tokens = int(tokens)
            if max_output_tokens <= 0:
                raise ValueError
        except ValueError:
            raise ValueError(f"{token_key} must be a positive integer") from None
        format_key, response_format = setting("RESPONSE_FORMAT", "json_schema")
        if response_format not in {"json_schema", "json_object"}:
            raise ValueError(f"{format_key} must be json_schema or json_object")
        return cls(base_url, model.strip(), role_thinking_mode(env, role), max_output_tokens,
                   response_format, setting("API_KEY", "EMPTY")[1])

    def snapshot(self) -> dict:
        return {
            "base_url": self.base_url, "model": self.model,
            "max_output_tokens": self.max_output_tokens, "response_format": self.response_format,
            **thinking_parameters(self.thinking_mode),
        }


@dataclass(frozen=True)
class Config:
    input_path: Path
    final_path: Path
    output_dir: Path
    run_id: str
    resume: bool
    expected_count: int
    limit: int | None
    generator: ModelConfig
    judge: ModelConfig
    batch_size: int
    concurrency: int
    api_timeout: float
    api_max_retries: int
    json_retries: int
    retry_backoff: float

    @property
    def run_dir(self) -> Path:
        return self.output_dir / self.run_id

    @classmethod
    def from_env(cls, env=None) -> Config:
        env = os.environ if env is None else env
        project = Path(env.get("PROJECT_ROOT", str(DEFAULT_PROJECT_ROOT)))
        resume_value = env.get("RESUME", "0")
        if resume_value not in {"0", "1"}:
            raise ValueError("RESUME must be 0 or 1")
        resume = resume_value == "1"
        run_id = env.get("RUN_ID")
        if not run_id and resume:
            raise ValueError("RESUME=1 requires the original RUN_ID")
        if not run_id:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            run_id = f"{stamp}-{uuid4().hex[:8]}"
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", run_id):
            raise ValueError("RUN_ID must start with a letter or digit and use letters, digits, _, . or -")

        limit_value = env.get("LIMIT", "all")
        limit = None if limit_value == "all" else int(limit_value)
        expected_count = int(env.get("EXPECTED_COUNT", "570"))
        if expected_count <= 0 or (limit is not None and not 1 <= limit <= expected_count):
            raise ValueError("EXPECTED_COUNT must be positive and LIMIT must be all or 1..EXPECTED_COUNT")
        final_default = project / FINAL_DATASET
        if limit is not None and limit < expected_count:
            final_default = final_default.with_name(f"final_rule_conclusion_{run_id}.jsonl")

        config = cls(
            input_path=Path(env.get("INPUT_JSONL") or project / PREPARED_DATASET).resolve(),
            final_path=Path(env.get("FINAL_OUTPUT_JSONL") or final_default).resolve(),
            output_dir=Path(env.get("OUTPUT_DIR") or project / "outputs").resolve(),
            run_id=run_id, resume=resume, expected_count=expected_count, limit=limit,
            generator=ModelConfig.from_env(env, "GENERATOR"), judge=ModelConfig.from_env(env, "JUDGE"),
            batch_size=int(env.get("BATCH_SIZE", "100")), concurrency=int(env.get("CONCURRENCY", "100")),
            api_timeout=float(env.get("API_TIMEOUT_SECONDS", "1800")),
            api_max_retries=int(env.get("API_MAX_RETRIES", "3")),
            json_retries=int(env.get("JSON_RETRIES", "2")),
            retry_backoff=float(env.get("RETRY_BACKOFF_SECONDS", "2")),
        )
        if not 1 <= config.concurrency <= MAX_CONCURRENCY:
            raise ValueError(f"CONCURRENCY must be in 1..{MAX_CONCURRENCY}")
        if config.batch_size <= 0:
            raise ValueError("BATCH_SIZE must be positive")
        if (not isfinite(config.api_timeout) or config.api_timeout <= 0
                or not isfinite(config.retry_backoff) or config.retry_backoff < 0
                or min(config.api_max_retries, config.json_retries) < 0):
            raise ValueError("API_TIMEOUT_SECONDS must be positive and retry settings must be nonnegative")
        return config

    def snapshot(self, input_sha256: str, implementation_sha256: str) -> dict:
        return {
            "identity": {
                "run_id": self.run_id, "input_jsonl": str(self.input_path), "input_sha256": input_sha256,
                "final_output_jsonl": str(self.final_path), "expected_count": self.expected_count,
                "limit": self.limit, "generator": self.generator.snapshot(), "judge": self.judge.snapshot(),
                "max_revisions": MAX_REVISIONS, "implementation_sha256": implementation_sha256,
            },
            "runtime": {
                "output_dir": str(self.output_dir), "batch_size": self.batch_size, "concurrency": self.concurrency,
                "api_timeout_seconds": self.api_timeout, "api_max_retries": self.api_max_retries,
                "json_retries": self.json_retries, "retry_backoff_seconds": self.retry_backoff,
            },
        }
