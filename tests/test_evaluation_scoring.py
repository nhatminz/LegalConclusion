import json

import pytest

from legal_conclusion_evaluation.config import EvaluationConfig
from legal_conclusion_evaluation.scoring import aggregate, judge_schema, parse_scores, score_components


def rubric(*ids):
    return [{"criterion_id": cid, "description": "Nêu trách nhiệm.", "evidence": "Có nghĩa vụ."} for cid in ids]


def grade(cid="C3", score=2, *, explanation="Model xác định đúng nghĩa vụ của chủ thể.", problem=None):
    return {"criterion_id": cid, "score": score, "explanation": explanation, "reference_problem": problem}


def encode(rows):
    return json.dumps({"criterion_scores": rows}, ensure_ascii=False)


def test_semantic_explanations_for_each_score():
    rows = [grade(explanation="Model xác định đúng bên có nghĩa vụ thanh toán."),
            grade("C7", 1, explanation="Model xác định đúng nghĩa vụ nhưng chưa nêu số tiền."),
            grade("C9", 0, explanation="Model bỏ sót thời hạn thanh toán được yêu cầu.")]
    assert parse_scores(encode(rows), rubric("C3", "C7", "C9")) == rows
    assert score_components(rows) == {
        "criterion_count": 3, "max_points": 6, "earned_points": 3, "sample_score": 0.5, "sample_score_10": 5,
    }


@pytest.mark.parametrize("rows", [
    [grade(score=3)], [grade(score=True)], [grade(score=1.0)],
    [grade("C1")], [grade(), grade()], [],
    [grade(score=None)], [grade(score=None, problem=" ")], [grade(score=0, problem="Không hợp lệ.")],
    [grade(explanation=" ")], [{key: value for key, value in grade().items() if key != "explanation"}],
])
def test_invalid_scores_explanations_and_ids_are_rejected(rows):
    with pytest.raises(ValueError):
        parse_scores(encode(rows), rubric("C3"))


def test_mapping_keeps_rubric_order():
    with pytest.raises(ValueError, match="in rubric order"):
        parse_scores(encode([grade("C7"), grade("C3")]), rubric("C3", "C7"))


def test_null_marks_whole_sample_unscored_and_preserves_full_denominator():
    rows = [grade(), grade("C7", None, problem="Gold và rubric mâu thuẫn về chủ thể.")]
    assert parse_scores(encode(rows), rubric("C3", "C7")) == rows
    assert score_components(rows) == {
        "criterion_count": 2, "max_points": 4, "earned_points": None, "sample_score": None, "sample_score_10": None,
    }
    scores = [score_components([grade()])["sample_score"],
              score_components([grade(score=0)] * 3)["sample_score"]]
    assert aggregate(scores, 3) == {"conclusion_score": 0.5, "conclusion_score_10": 5,
                                    "score_denominator": 2, "complete_score": False}
    assert aggregate(scores, 2)["complete_score"]
    assert aggregate([], 3)["conclusion_score"] is None


def test_judge_uses_pattern_without_incompatible_length_bounds():
    spec = judge_schema()["properties"]["criterion_scores"]["items"]["properties"]["criterion_id"]
    assert "pattern" in spec and {"minLength", "maxLength"}.isdisjoint(spec)


def test_default_endpoints_and_explicit_thinking_controls():
    default = EvaluationConfig.from_env({})
    assert default.input_path.name == "final_570_rule_conclusion_revised.jsonl"
    assert default.output_dir.name == "evaluation" and default.output_dir.parent.name == "outputs"
    assert default.limit is None
    assert default.generator.thinking == {} and default.generator.response_format is None
    assert default.generator.concurrency == default.judge.concurrency == default.batch_size == 100
    assert default.judge.thinking == {"chat_template_kwargs": {"thinking": True, "reasoning_effort": 100}}

    qwen = EvaluationConfig.from_env({"GENERATOR_THINKING_MODE": "qwen3_off", "JUDGE_MODEL": "meta-llama/Llama-3"})
    assert qwen.generator.thinking == {"chat_template_kwargs": {"enable_thinking": False}}
    assert qwen.judge.thinking == {}
    assert EvaluationConfig.from_env({"JUDGE_THINKING_MODE": "default"}).judge.thinking == {}
    assert EvaluationConfig.from_env({"JUDGE_THINKING_MODE": "low"}).judge.thinking["chat_template_kwargs"]["reasoning_effort"] == 25
    assert EvaluationConfig.from_env({"JUDGE_THINKING_MODE": "low", "JUDGE_REASONING_EFFORT": "37"}).judge.thinking == {
        "chat_template_kwargs": {"thinking": True, "reasoning_effort": 37},
    }
    for env in ({"GENERATOR_REASONING_EFFORT": "100"},
                {"GENERATOR_MODEL": "meta-llama/Llama-3", "GENERATOR_THINKING_MODE": "deepseek_vllm_max"},
                {"JUDGE_THINKING_MODE": "default", "JUDGE_REASONING_EFFORT": "100"}):
        with pytest.raises(ValueError, match="THINKING_MODE|REASONING_EFFORT"):
            EvaluationConfig.from_env(env)
