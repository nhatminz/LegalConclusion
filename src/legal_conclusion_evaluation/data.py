from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from jsonschema import Draft202012Validator

from legal_conclusion.schema import require_text, schema, validate
from legal_conclusion.storage import read_hashed_jsonl, strict_json

RULE_FIELDS = ("law_str", "citation_str", "context_text")


def canonical_hash(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Sample:
    identity: dict
    model_input: dict | str
    expected_answer: str
    criteria: list[dict]

    @property
    def doc_name(self) -> str:
        return self.identity["doc_name"]

    def judge_input(self, model_answer: str) -> dict:
        return {"input": self.model_input, "expected_answer": self.expected_answer,
                "rubrics": {"criteria": self.criteria}, "model_answer": model_answer}


@lru_cache
def _text_input_validator() -> Draft202012Validator:
    definition = schema("final_dataset")
    return Draft202012Validator({
        **definition, "properties": {**definition["properties"], "input": {"type": "string", "minLength": 1}},
    })


def _model_input(row: dict) -> dict | str:
    original = row.get("input")
    if isinstance(original, str):
        require_text(original, "input")
        stripped = original.lstrip()
        if not stripped.startswith("{"):
            error = next(_text_input_validator().iter_errors(row), None)
            if error is not None:
                raise ValueError(f"evaluation dataset at {error.json_path}: failed {error.validator} validation")
            return original
        try:
            original = strict_json(stripped)
        except ValueError as exc:
            raise ValueError(f"input contains an invalid JSON object: {exc}") from None
    if not isinstance(original, dict):
        raise ValueError(f"input must be a JSON object or non-blank text, got {type(original).__name__}")

    validate("final_dataset", {**row, "input": original})
    return {
        "facts_clean": require_text(original["facts_clean"], "input.facts_clean"),
        "issues": original["issues"],
        "rules": [{key: rule[key] for key in RULE_FIELDS} for rule in original["rules"]],
        "application": original["application"],
    }


def read_dataset(path: Path) -> tuple[dict[str, Sample], str]:
    rows, digest = read_hashed_jsonl(path)
    if not rows:
        raise ValueError(f"{path}: dataset is empty")
    samples = {}
    for line, row in enumerate(rows, 1):
        try:
            model_input = _model_input(row)
            name = require_text(row["doc_name"], "doc_name")
            if name in samples:
                raise ValueError(f"duplicate doc_name {name!r}")
            criteria = row["rubrics"]["criteria"]
            if len({criterion["criterion_id"] for criterion in criteria}) != len(criteria):
                raise ValueError("duplicate rubric criterion_id")
            for criterion in criteria:
                criterion_id = criterion["criterion_id"]
                require_text(criterion["description"], f"{criterion_id}.description")
                require_text(criterion["evidence"], f"{criterion_id}.evidence")
            identity = {
                "doc_name": name, "category": require_text(row["category"], "category"), "input_line": line,
                "sample_sha256": canonical_hash(row), "input_sha256": canonical_hash(model_input),
            }
            samples[name] = Sample(identity, model_input, require_text(row["expected_answer"], "expected_answer"), criteria)
        except (ValueError, UnicodeError) as exc:
            raise ValueError(f"{path}:{line}: {exc}") from None
    return samples, digest


def check_identity(row: dict, samples: dict[str, Sample]) -> Sample:
    name = row.get("doc_name")
    sample = samples.get(name) if isinstance(name, str) else None
    if (sample is None or type(row.get("input_line")) is not int
            or any(row.get(key) != value for key, value in sample.identity.items())):
        raise ValueError(f"Sample identity mismatch for doc_name={name!r}")
    return sample


def check_generations(rows: list[dict], samples: dict[str, Sample]) -> dict[str, dict]:
    indexed = {}
    models = set()
    for row in rows:
        sample = check_identity(row, samples)
        if sample.doc_name in indexed:
            raise ValueError(f"Duplicate generation for {sample.doc_name}")
        content = require_text(row.get("raw_response"), "generation.raw_response")
        if row.get("generation_sha256") != canonical_hash(content):
            raise ValueError(f"Generation hash mismatch for {sample.doc_name}")
        models.add(require_text(row.get("model"), "generation.model"))
        indexed[sample.doc_name] = row
    if len(models) > 1:
        raise ValueError("Generations must come from one evaluated model")
    return indexed
