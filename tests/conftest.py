import json
from pathlib import Path

import httpx
import pytest

from legal_conclusion.config import Config
from legal_conclusion.storage import atomic_jsonl


def source_sample(name):
    return {
        "doc_name": name, "category": "Hình sự",
        "input": {
            "facts_clean": f"Dữ kiện vụ án {name}.", "issues": ["Trách nhiệm hình sự?"],
            "rules": [{"law_str": "Bộ luật Hình sự", "citation_str": "Điều 173", "context_text": "Văn bản điều luật."}],
            "application": "Đủ căn cứ xác định hành vi trộm cắp, thuộc khung hình phạt tù.",
        },
        "expected_answer": "Xử phạt bị cáo 30 tháng tù.",
    }


def candidate(description="Nêu loại và mức hình phạt tù hợp lý, gần tham chiếu.", **extra):
    return {
        "criteria": [{"criterion_id": "C1", "description": description, "evidence": "Xử phạt 30 tháng tù."}],
        **extra,
    }


def review(approved=True, *, problems=None, missing=None):
    return {
        "approved": approved, "problems": problems or [], "missing_criteria": missing or [],
        "overall_feedback": "Đã đối chiếu toàn bộ quyết định.",
    }


def problem(dimension="correctness", severity="major"):
    return {
        "criterion_id": "C1", "dimension": dimension, "severity": severity,
        "description": "Mô tả chưa đúng.", "suggestion": "Đối chiếu quyết định thực tế.",
    }


def completion(value, *, finish="stop"):
    content = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return httpx.Response(200, json={"choices": [{"finish_reason": finish, "message": {
        "content": content, "reasoning_content": "PRIVATE_REASONING_MARKER",
    }}]})


def unpack(request):
    body = json.loads(request.content)
    assert [message["role"] for message in body["messages"]] == ["system", "user"]
    return body, json.loads(body["messages"][1]["content"])


@pytest.fixture
def make_run(tmp_path: Path):
    def factory(count=1, **overrides):
        samples = [source_sample(f"doc-{index}") for index in range(count)]
        env = {
            "PROJECT_ROOT": str(tmp_path), "INPUT_JSONL": str(tmp_path / "prepared.jsonl"),
            "RUN_ID": "fixture", "EXPECTED_COUNT": str(count), "CONCURRENCY": "3",
            "API_MAX_RETRIES": "0", "JSON_RETRIES": "0", "RETRY_BACKOFF_SECONDS": "0",
            **overrides,
        }
        atomic_jsonl(Path(env["INPUT_JSONL"]), samples)
        return Config.from_env(env), samples

    return factory
