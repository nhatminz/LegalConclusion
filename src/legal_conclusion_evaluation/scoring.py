from __future__ import annotations

import re
from functools import lru_cache
from importlib.resources import files
from statistics import mean
from unicodedata import normalize

from jsonschema import Draft202012Validator

from legal_conclusion.schema import require_text
from legal_conclusion.storage import strict_json


@lru_cache
def judge_schema() -> dict:
    definition = strict_json(files(__package__).joinpath("schemas", "evaluate_judge.schema.json").read_text("utf-8"))
    Draft202012Validator.check_schema(definition)
    return definition


@lru_cache
def _validator() -> Draft202012Validator:
    return Draft202012Validator(judge_schema())


def _quote(text: str) -> str:
    return " ".join(normalize("NFC", text).split())


def parse_scores(raw: str, criteria: list[dict], answer: str) -> list[dict]:
    content = raw.strip().removeprefix("\ufeff").strip()
    fenced = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", content, flags=re.IGNORECASE | re.DOTALL)
    value = strict_json(fenced[1] if fenced else content)
    err = next(_validator().iter_errors(value), None)
    if err:
        raise ValueError(f"Judge schema at {err.json_path}: failed {err.validator} validation")
    rows = value["criterion_scores"]
    if [row["criterion_id"] for row in rows] != [row["criterion_id"] for row in criteria]:
        raise ValueError("Return exactly one score for each rubric criterion_id in rubric order")

    answer_text = _quote(answer)
    for row in rows:
        criterion_id, score = row["criterion_id"], row["score"]
        require_text(row["explanation"], f"{criterion_id}.explanation")
        problem = row["reference_problem"]
        if score is None:
            require_text(problem, f"{criterion_id}.reference_problem for a null score")
        elif type(score) is not int or problem is not None:
            raise ValueError(f"{criterion_id} requires integer score 0–2 and null reference_problem")
        excerpts = row["evidence_from_model_answer"]
        if score in (1, 2) and not excerpts:
            raise ValueError(f"{criterion_id} requires an excerpt for a score of 1 or 2")
        for excerpt in excerpts:
            normalized = _quote(excerpt)
            if not normalized or normalized not in answer_text:
                raise ValueError(f"{criterion_id}: evidence_from_model_answer must quote the model answer")
    return rows


def score_components(criteria_scores: list[dict]) -> dict:
    count = len(criteria_scores)
    if not count:
        raise ValueError("Scoring requires at least one criterion")
    scores = [row["score"] for row in criteria_scores]
    has_reference_problem = None in scores
    earned = None if has_reference_problem else sum(scores)
    sample_score = None if earned is None else earned / (2 * count)
    return {
        "criterion_count": count, "max_points": 2 * count, "earned_points": earned,
        "sample_score": sample_score, "sample_score_10": None if sample_score is None else sample_score * 10,
    }


def aggregate(sample_scores: list[float], selected: int) -> dict:
    conclusion_score = mean(sample_scores) if sample_scores else None
    return {
        "conclusion_score": conclusion_score,
        "conclusion_score_10": None if conclusion_score is None else conclusion_score * 10,
        "score_denominator": len(sample_scores), "complete_score": bool(selected) and len(sample_scores) == selected,
    }
