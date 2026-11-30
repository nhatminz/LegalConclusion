from __future__ import annotations

import re
from functools import lru_cache
from importlib.resources import files

from jsonschema import Draft202012Validator

from .storage import strict_json


@lru_cache
def schema(name: str) -> dict:
    return strict_json(files("legal_conclusion").joinpath("schemas", f"{name}.schema.json").read_text("utf-8"))


@lru_cache
def validator(name: str) -> Draft202012Validator:
    definition = schema(name)
    Draft202012Validator.check_schema(definition)
    return Draft202012Validator(definition)


def validate(name: str, value: dict) -> None:
    error = next(validator(name).iter_errors(value), None)
    if error is not None:
        # Report the path and rule without embedding the invalid value in logs or retry context.
        raise ValueError(f"{name} at {error.json_path}: failed {error.validator} validation")


def require_text(value, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{location}: expected a non-blank string")
    return value


def validate_prepared(record: dict) -> None:
    validate("prepared_dataset", record)
    if "rubrics" in record:
        raise ValueError("Prepared input already contains rubrics")
    for field in ("doc_name", "category", "expected_answer"):
        require_text(record[field], field)
    require_text(record["input"]["facts_clean"], "input.facts_clean")


def check_criteria(value: dict) -> None:
    for index, criterion in enumerate(value["criteria"], 1):
        expected_id = f"C{index}"
        if criterion["criterion_id"] != expected_id:
            raise ValueError(f"criteria[{index - 1}].criterion_id must be {expected_id}")
        require_text(criterion["description"], f"{expected_id}.description")
        require_text(criterion["evidence"], f"{expected_id}.evidence")


def parse_response(content: str, schema_name: str, *, candidate: dict | None = None) -> dict:
    stripped = content.strip().removeprefix("\ufeff").strip()
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", stripped, flags=re.IGNORECASE | re.DOTALL)
    result = strict_json(fenced[1] if fenced else stripped)
    validate(schema_name, result)
    if schema_name == "quality_judge":
        check_review(result, candidate)
    else:
        check_criteria(result)
        for note in result.get("revision_notes", []):
            require_text(note["explanation"], "revision_notes.explanation")
    return result


def check_review(review: dict, candidate: dict) -> None:
    criterion_ids = {criterion["criterion_id"] for criterion in candidate["criteria"]}
    for problem in review["problems"]:
        if "criterion_id" in problem and problem["criterion_id"] not in criterion_ids:
            raise ValueError("Quality Judge referred to a criterion_id absent from the current candidate")
        require_text(problem["description"], "problems.description")
        require_text(problem["suggestion"], "problems.suggestion")
    for missing in review["missing_criteria"]:
        require_text(missing["description"], "missing_criteria.description")
        require_text(missing["evidence"], "missing_criteria.evidence")
    require_text(review["overall_feedback"], "overall_feedback")
    if review["approved"] and (review["missing_criteria"] or any(
        problem["severity"] == "major" for problem in review["problems"]
    )):
        raise ValueError("approved=true cannot coexist with major problems or missing_criteria")
