import json

import pytest
from jsonschema import Draft202012Validator

from legal_conclusion.config import Config, thinking_parameters
from legal_conclusion.schema import parse_response, schema, validate
from conftest import candidate, problem, review, source_sample


def encode(value):
    return json.dumps(value, ensure_ascii=False)


def test_schema_accepts_paraphrased_evidence_and_unbounded_criteria():
    rubric = {"criteria": [
        {"criterion_id": f"C{i}", "description": "Tuyên trách nhiệm phù hợp.", "evidence": "Chấp nhận yêu cầu."}
        for i in range(1, 31)
    ]}
    assert parse_response(f"\ufeff```json\n{encode(rubric)}\n```", "generation") == rubric
    validate("final_dataset", {**source_sample("a"), "rubrics": rubric})


@pytest.mark.parametrize("value", [candidate(groups=[]), {"criteria": []}, candidate(" "),
                                  {"criteria": [candidate()["criteria"][0]] * 2}])
def test_rejects_invalid_flat_structure_and_ids(value):
    with pytest.raises(ValueError):
        parse_response(encode(value), "generation")


def test_rejects_duplicate_json_keys():
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        parse_response('{"criteria": [], "criteria": []}', "generation")


@pytest.mark.parametrize(("stage", "array_name"), [
    ("generation", "criteria"), ("revision", "criteria"),
    ("revision", "revision_notes"), ("quality_judge", "problems"),
])
def test_patterned_criterion_id_has_no_xgrammar_incompatible_length_bound(stage, array_name):
    id_schema = schema(stage)["properties"][array_name]["items"]["properties"]["criterion_id"]
    assert "pattern" in id_schema
    assert {"minLength", "maxLength"}.isdisjoint(id_schema)
    validator = Draft202012Validator(id_schema)
    assert validator.is_valid("C12")
    assert all(not validator.is_valid(value) for value in ["", "C", "C0", "C01", "X1"])


def test_revision_schema_keeps_rebuttal_and_requires_notes():
    with pytest.raises(ValueError):
        parse_response(encode(candidate()), "revision")
    value = candidate(revision_notes=[{"action": "disagreed", "explanation": "Mức cụ thể mang tính tùy nghi."}])
    assert parse_response(encode(value), "revision") == value


def test_review_cannot_approve_major_or_point_to_unknown_ids():
    for value in (
        review(problems=[problem()]),
        review(missing=[{"description": "Nội dung thiếu.", "evidence": "Gold."}]),
        review(False, problems=[{**problem(), "criterion_id": "C2"}]),
    ):
        with pytest.raises(ValueError):
            parse_response(encode(value), "quality_judge", candidate=candidate())
    minor = review(problems=[problem("specificity", "minor")])
    assert parse_response(encode(minor), "quality_judge", candidate=candidate()) == minor


def test_b200_defaults_and_concurrency_cap():
    config = Config.from_env({})
    root = "/workspace/storage-shared/nlp/users/minhpn19/LegalConclusion"
    assert str(config.input_path) == f"{root}/input/temp_570_conclusion.jsonl"
    assert str(config.final_path) == f"{root}/input/final/final_570_rule_conclusion.jsonl"
    assert str(config.output_dir) == f"{root}/outputs"
    assert config.batch_size == config.concurrency == 100
    assert config.expected_count == 570
    assert config.generator == config.judge
    assert config.generator.max_output_tokens == 65536
    assert config.generator.base_url == "http://172.29.116.48:8000/v1"
    assert config.generator.model == "DeepSeek-V4.1-Flash-1017"
    assert config.generator.thinking_mode == "deepseek_vllm_max"
    with pytest.raises(ValueError, match="CONCURRENCY must be in 1..100"):
        Config.from_env({"CONCURRENCY": "101"})
    smoke = Config.from_env({"RUN_ID": "smoke10", "LIMIT": "10"})
    assert smoke.final_path.name == "final_rule_conclusion_smoke10.jsonl"


def test_role_settings_inherit_shared_defaults_and_use_role_thinking_mode_first():
    config = Config.from_env({
        "BASE_URL": "http://shared.local:8000/v1/", "MODEL": "shared-model",
        "THINKING_MODE": "low", "REASONING_EFFORT": "high", "API_KEY": "shared-key",
        "GENERATOR_MODEL": "", "GENERATOR_THINKING_MODE": "default",
        "JUDGE_BASE_URL": "https://judge.local/v1/chat/completions", "JUDGE_MODEL": "judge-model",
        "INPUT_JSONL": "", "FINAL_OUTPUT_JSONL": "", "OUTPUT_DIR": "",
    })
    assert config.generator.base_url == "http://shared.local:8000/v1"
    assert config.generator.model == "shared-model" and config.generator.api_key == "shared-key"
    assert thinking_parameters(config.generator.thinking_mode) == {}
    assert config.judge.base_url == "https://judge.local/v1"
    assert config.judge.model == "judge-model"
    assert thinking_parameters(config.judge.thinking_mode) == {
        "chat_template_kwargs": {"thinking": True, "reasoning_effort": 50},
    }
    assert config.input_path.name == "temp_570_conclusion.jsonl"
    assert config.final_path.name == "final_570_rule_conclusion.jsonl"
    assert config.output_dir.name == "outputs"


@pytest.mark.parametrize("variable,value", [
    ("GENERATOR_REASONING_EFFORT", "101"), ("JUDGE_REASONING_EFFORT", "off"),
    ("JUDGE_BASE_URL", "http://"), ("GENERATOR_MAX_OUTPUT_TOKENS", "0"),
])
def test_invalid_model_settings_name_the_variable(variable, value):
    with pytest.raises(ValueError, match=variable):
        Config.from_env({variable: value})
