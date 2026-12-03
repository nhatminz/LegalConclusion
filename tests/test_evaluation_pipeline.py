import asyncio
import json
from collections import Counter
from copy import deepcopy
from dataclasses import replace

import httpx
import pytest

from legal_conclusion.storage import atomic_json, atomic_jsonl, read_jsonl, strict_json
from legal_conclusion_evaluation.config import EvaluationConfig
from legal_conclusion_evaluation.data import canonical_hash
from legal_conclusion_evaluation.journal import ERRORS, EVALUATIONS, GENERATIONS
from legal_conclusion_evaluation.pipeline import run
from legal_conclusion_evaluation.scoring import judge_schema

from conftest import completion, unpack
from test_evaluation_scoring import encode, grade, rubric


def dataset_record(i, *, category="CIVIL", ids=("C3",)):
    return {
        "doc_name": f"CASE-{i}", "category": category,
        "input": {
            "facts_clean": f"Facts {i}: " + "đầy đủ dữ kiện " * 800,
            "issues": ["Một vấn đề?", "Vấn đề thứ hai?"],
            "rules": [
                {"law_str": "Pháp luật A", "citation_str": "Điều 1", "context_text": "Khoản 1. " * 800,
                 "evidence": "PRIVATE_NESTED_EVIDENCE"},
                {"law_str": "Luật B", "citation_str": None, "context_text": "Toàn bộ văn bản B."},
            ],
            "application": f"Đã có căn cứ kết luận {i}. " + "Lập luận đầy đủ. " * 600,
            "expected_answer": "PRIVATE_NESTED_GOLD",
        },
        "expected_answer": "PRIVATE_GOLD: buộc thực hiện nghĩa vụ.",
        "rubrics": {"criteria": rubric(*ids)},
        "model": "PRIVATE_DATASET_MODEL",
    }


@pytest.fixture
def eval_run(tmp_path):
    def make(records=None, **overrides):
        dataset = records if records is not None else [dataset_record(0)]
        source = tmp_path / "data.jsonl"
        atomic_jsonl(source, dataset)
        env = {
            "PROJECT_ROOT": str(tmp_path), "INPUT_JSONL": str(source), "RUN_ID": "unit",
            "API_MAX_RETRIES": "0", "JUDGE_JSON_RETRIES": "0", "RETRY_BACKOFF_SECONDS": "0", **overrides,
        }
        return EvaluationConfig.from_env(env), dataset
    return make


def execute(config, gen, judge):
    return asyncio.run(run(config, generator_transport=httpx.MockTransport(gen), judge_transport=httpx.MockTransport(judge)))


def no_api(request):
    pytest.fail(f"Unexpected API call: {request.url}")


def judge_ok(_request):
    return completion(encode([grade()]))


def gen_ok(_request):
    return completion("Có nghĩa vụ.")


@pytest.mark.parametrize("serialized", [False, True])
def test_full_input_without_leak_and_independent_judge_max(eval_run, serialized):
    sample = dataset_record(0)
    row = {**sample, "input": json.dumps(sample["input"], ensure_ascii=False)} if serialized else sample
    config, _ = eval_run([row], GENERATOR_API_KEY="mock-gen-secret", JUDGE_API_KEY="mock-judge-secret")
    original = config.input_path.read_bytes()
    verbatim = "  Có nghĩa vụ.\nĐây là phần cuối.  \n"
    rule_keys = ("law_str", "citation_str", "context_text")
    expected_input = {
        **{key: sample["input"][key] for key in ("facts_clean", "issues", "application")},
        "rules": [{key: rule[key] for key in rule_keys} for rule in sample["input"]["rules"]],
    }

    def generator(request):
        body, payload = unpack(request)
        assert request.url.host == "127.0.0.1" and request.url.port == 8001
        assert request.headers["Authorization"] == "Bearer mock-gen-secret"
        assert body["model"] == "Qwen/Qwen3-4B" and body["max_tokens"] == 32768
        assert "response_format" not in body and "chat_template_kwargs" not in body
        assert payload == expected_input
        for forbidden in ("PRIVATE_", "expected_answer", "rubrics", "criterion_id", "evidence", "doc_name", "category"):
            assert forbidden not in str(body["messages"])
        return completion(verbatim, finish="length")

    def judge(request):
        body, payload = unpack(request)
        assert request.url.host == "172.29.116.48" and request.headers["Authorization"] == "Bearer mock-judge-secret"
        assert body["model"] == "DeepSeek-V4.1-Flash-1017" and body["max_tokens"] == 65536
        assert body["chat_template_kwargs"] == {"thinking": True, "reasoning_effort": 100}
        response_format = body["response_format"]["json_schema"]
        assert response_format["name"] == "conclusion_evaluation"
        grade_schema = response_format["schema"]["properties"]["criterion_scores"]["items"]
        assert set(grade_schema["properties"]) == {"criterion_id", "score", "explanation", "reference_problem"}
        assert "evidence_from_model_answer" not in body["messages"][0]["content"]
        assert payload == {"input": expected_input, "expected_answer": sample["expected_answer"],
                           "rubrics": sample["rubrics"], "model_answer": verbatim}
        assert "Qwen/Qwen3-4B" not in str(body["messages"]) and "PRIVATE_REASONING_MARKER" not in str(body)
        return judge_ok(request)

    summary = execute(config, generator, judge)
    assert summary["complete_score"] and summary["conclusion_score"] == 1
    [generation] = read_jsonl(config.run_dir / GENERATIONS)
    [grade_record] = read_jsonl(config.run_dir / EVALUATIONS)
    assert generation["raw_response"] == verbatim and generation["metadata"]["finish_reason"] == "length"
    assert grade_record["generation_sha256"] == generation["generation_sha256"]
    assert len(generation["metadata"]["calls"]) == 1
    assert grade_record["raw_judge_response"] == encode([grade()])
    assert not read_jsonl(config.run_dir / ERRORS)
    snapshot = (config.run_dir / "config.json").read_text()
    assert "mock-gen-secret" not in snapshot and "mock-judge-secret" not in snapshot
    assert (config.run_dir / "run.log").exists() and config.input_path.read_bytes() == original


def test_rendered_input_is_sent_verbatim_and_reference_is_judge_only(eval_run):
    text = "  [FACTS]\nTình tiết.\n\n[ISSUES]\nNghĩa vụ?\n[RULES]\nĐiều 1.\n[APPLICATION]\nCó căn cứ.\n"
    config, [sample] = eval_run([{**dataset_record(0), "input": text}])
    source = config.input_path.read_bytes()

    def generator(request):
        body = json.loads(request.content)
        assert body["messages"][1]["content"] == text
        assert "PRIVATE_GOLD" not in str(body["messages"])
        return gen_ok(request)

    def judge(request):
        _, payload = unpack(request)
        assert payload["input"] == text and payload["expected_answer"] == sample["expected_answer"]
        assert payload["rubrics"] == sample["rubrics"]
        return judge_ok(request)

    assert execute(config, generator, judge)["complete_score"]
    assert config.input_path.read_bytes() == source


@pytest.mark.parametrize(("input_value", "message"), [
    (None, "got NoneType"), ([], "got list"), (" \n", "input: expected a non-blank string"),
    ('{"facts_clean":', "input contains an invalid JSON object"),
])
def test_invalid_input_reports_the_file_and_line(eval_run, input_value, message):
    config, _ = eval_run([dataset_record(0), {**dataset_record(1), "input": input_value}], MODE="validate-only")
    with pytest.raises(ValueError, match=rf"data\.jsonl:2: .*{message}"):
        execute(config, no_api, no_api)


def test_macro_average_category_and_reference_problem(eval_run):
    config, _ = eval_run([dataset_record(0), dataset_record(1, ids=("C3", "C4", "C5")),
                          dataset_record(2, category="CRIMINAL", ids=("C3", "C4"))])

    def judge(request):
        _, payload = unpack(request)
        facts = payload["input"]["facts_clean"]
        if facts.startswith("Facts 0"):
            return completion(encode([grade()]))
        if facts.startswith("Facts 1"):
            return completion(encode([grade(cid, 0, explanation="Model bỏ sót nghĩa vụ.") for cid in ("C3", "C4", "C5")]))
        return completion(encode([grade(), grade("C4", None, problem="Sai chủ thể trong evidence.")]))

    summary = execute(config, gen_ok, judge)
    assert summary["status"] == "completed_with_needs_review"
    assert summary["counts"] == {"input": 3, "selected": 3, "generated": 3, "evaluated": 3,
                                  "scored": 2, "failed": 0, "pending": 0, "needs_review": 1}
    assert summary["conclusion_score"] == 0.5 and summary["conclusion_score_10"] == 5
    assert summary["score_denominator"] == 2 and not summary["complete_score"]
    assert summary["by_category"]["CIVIL"]["conclusion_score"] == 0.5
    assert summary["by_category"]["CIVIL"]["complete_score"]
    assert summary["by_category"]["CRIMINAL"]["conclusion_score"] is None
    assert summary["unscored_doc_names"] == summary["needs_review_doc_names"] == ["CASE-2"]
    row = next(row for row in read_jsonl(config.run_dir / EVALUATIONS) if row["needs_review"])
    assert row["score_components"]["max_points"] == 4 and row["score_components"]["sample_score"] is None
    assert len(row["criterion_scores"]) == 2


def test_limit_independent_of_worker_counts_and_last_batch(eval_run, monkeypatch):
    config, _ = eval_run([dataset_record(i) for i in range(7)], LIMIT="5", BATCH_SIZE="3",
                         GENERATOR_CONCURRENCY="2", JUDGE_CONCURRENCY="1")
    active, peak = Counter(), Counter()
    seen = {"generation": [], "evaluation": []}
    bars = []

    class Progress:
        def __init__(self, **kwargs):
            self.total, self.n, self.label = kwargs["total"], kwargs["initial"], kwargs["desc"]
            self.postfix = kwargs["postfix"]
            bars.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def set_postfix(self, *, refresh, **postfix):
            self.postfix = postfix

        def update(self, n):
            self.n += n

    monkeypatch.setattr("legal_conclusion_evaluation.pipeline.tqdm", Progress)

    async def answer(role, request):
        _, payload = unpack(request)
        data = payload if role == "generation" else payload["input"]
        seen[role].append(data["facts_clean"].split(":")[0])
        active[role] += 1
        peak[role] = max(peak[role], active[role])
        await asyncio.sleep(0.002)
        active[role] -= 1
        return gen_ok(request) if role == "generation" else judge_ok(request)

    async def pipeline():
        async def generator(request):
            return await answer("generation", request)

        async def judge(request):
            return await answer("evaluation", request)

        return await run(config, generator_transport=httpx.MockTransport(generator),
                         judge_transport=httpx.MockTransport(judge))

    summary = asyncio.run(pipeline())
    assert peak == {"generation": 2, "evaluation": 1}
    assert summary["complete_score"] and summary["counts"]["selected"] == 5
    assert all(names == [f"Facts {i}" for i in range(5)] for names in seen.values())
    assert [(bar.label, bar.total, bar.n) for bar in bars] == [("Generation", 5, 5), ("Evaluation Judge", 5, 5)]
    assert bars[1].postfix == {"completed": 5, "failed": 0, "skipped": 0, "needs_review": 0}


def test_retries_checkpoint_resume_judge_only_on_failed_stage(eval_run):
    config, _ = eval_run([dataset_record(i) for i in range(2)], API_MAX_RETRIES="1", JUDGE_JSON_RETRIES="1",
                         GENERATOR_CONCURRENCY="1", JUDGE_CONCURRENCY="1")
    calls = Counter()

    def generator(request):
        _, payload = unpack(request)
        first = payload["facts_clean"].startswith("Facts 0")
        calls["generation"] += 1
        if first and calls["generation"] == 1:
            return httpx.Response(429, json={"error": {"message": "Rate limited"}}, headers={"Retry-After": "0"})
        return gen_ok(request)

    def judge(request):
        body, payload = unpack(request)
        calls["evaluation"] += 1
        if payload["input"]["facts_clean"].startswith("Facts 0"):
            if calls["evaluation"] == 2:
                assert "Phản hồi trước chưa hợp lệ" in body["messages"][0]["content"]
            return completion(encode([grade(explanation=" ")]))
        return judge_ok(request)

    first = execute(config, generator, judge)
    assert calls == {"generation": 3, "evaluation": 3}
    assert first["counts"]["generated"] == 2 and first["counts"]["evaluated"] == first["counts"]["failed"] == 1
    assert first["conclusion_score"] == 1 and not first["complete_score"]
    errors = read_jsonl(config.run_dir / ERRORS)
    assert errors[0]["stage"] == "generation" and errors[0]["status"] == "recovered"
    assert errors[0]["calls"][0]["status_code"] == 429
    assert errors[1]["stage"] == "evaluation" and errors[1]["status"] == "failed" and len(errors[1]["calls"]) == 2

    gen_path = config.run_dir / GENERATIONS
    original = gen_path.read_bytes()
    with gen_path.open("ab") as file:
        file.write(b'{"doc_name":"torn"')

    def fixed_judge(request):
        _, payload = unpack(request)
        assert payload["input"]["facts_clean"].startswith("Facts 0")
        return judge_ok(request)

    resumed = replace(config, resume=True, batch_size=1)
    summary = execute(resumed, no_api, fixed_judge)
    assert summary["complete_score"] and summary["counts"]["failed"] == 0
    assert summary["api_calls_by_stage"] == {"generation": 3, "evaluation": 4}
    assert gen_path.read_bytes() == original
    assert len(read_jsonl(config.run_dir / EVALUATIONS)) == 2
    assert execute(resumed, no_api, no_api)["complete_score"]


def test_judge_only_imports_valid_generations_reviews_and_uses_new_run(eval_run):
    config, _ = eval_run([dataset_record(i) for i in range(3)], LIMIT="2")
    assert execute(config, gen_ok, judge_ok)["complete_score"]
    source = config.run_dir / GENERATIONS
    original = source.read_bytes()
    imported = replace(config, mode="judge-only", generation_path=source, run_id="judge", limit=None)
    summary = execute(imported, no_api, judge_ok)
    assert summary["evaluated_model"] == "Qwen/Qwen3-4B"
    assert summary["counts"]["generated"] == summary["counts"]["evaluated"] == 2
    assert summary["api_calls_by_stage"] == {"generation": 0, "evaluation": 2}
    assert summary["counts"]["failed"] == 0 and summary["counts"]["pending"] == 1
    assert summary["missing_generation_doc_names"] == ["CASE-2"] and not summary["complete_score"]
    assert execute(replace(imported, resume=True), no_api, no_api)["counts"]["evaluated"] == 2
    assert source.read_bytes() == original
    with pytest.raises(ValueError, match="Run already exists"):
        execute(imported, no_api, no_api)


def test_legacy_evaluations_are_rejected_but_generations_can_be_rejudged(eval_run):
    config, _ = eval_run()
    execute(config, gen_ok, judge_ok)
    source = config.run_dir / GENERATIONS
    evaluation_path = config.run_dir / EVALUATIONS
    config_path = config.run_dir / "config.json"
    [evaluation] = read_jsonl(evaluation_path)
    legacy_field = "evidence_from_model_answer"
    legacy_scores = [{**grade(score=0, explanation="Model bỏ sót nghĩa vụ."), legacy_field: []}]
    evaluation.update(criterion_scores=legacy_scores, raw_judge_response=encode(legacy_scores))
    atomic_jsonl(evaluation_path, [evaluation])

    # An old evaluation copied into a new run must also fail schema validation on resume.
    resumed = replace(config, resume=True)
    with pytest.raises(ValueError, match="failed additionalProperties validation"):
        execute(resumed, no_api, no_api)

    legacy_schema = deepcopy(judge_schema())
    item = legacy_schema["properties"]["criterion_scores"]["items"]
    item["required"].insert(2, legacy_field)
    item["properties"][legacy_field] = {"type": "array", "items": {"type": "string", "minLength": 1}}
    snapshot = strict_json(config_path.read_text("utf-8"))
    snapshot["identity"]["judge_schema_sha256"] = canonical_hash(legacy_schema)
    atomic_json(config_path, snapshot)
    original = {path: path.read_bytes() for path in (source, evaluation_path, config_path)}

    with pytest.raises(ValueError, match="Resume Judge schema differs.*MODE=judge-only"):
        execute(resumed, no_api, no_api)

    fresh = replace(config, mode="judge-only", generation_path=source, run_id="semantic")
    summary = execute(fresh, no_api, judge_ok)
    assert summary["api_calls_by_stage"] == {"generation": 0, "evaluation": 1}
    assert summary["complete_score"] and summary["conclusion_score"] == 1
    assert read_jsonl(fresh.run_dir / EVALUATIONS)[0]["criterion_scores"] == [grade()]
    assert all(path.read_bytes() == content for path, content in original.items())


@pytest.mark.parametrize(("field", "value", "message"), [
    ("raw_response", "Bài sửa.", "Generation hash mismatch"),
    ("input_sha256", "tampered", "Sample identity mismatch"),
    ("doc_name", "OTHER-CASE", "Sample identity mismatch"),
])
def test_judge_only_rejects_tampered_source_before_api(eval_run, field, value, message):
    config, _ = eval_run()
    execute(config, gen_ok, judge_ok)
    source = config.run_dir / GENERATIONS
    rows = read_jsonl(source)
    rows[0][field] = value
    atomic_jsonl(source, rows)
    with pytest.raises(ValueError, match=message):
        execute(replace(config, mode="judge-only", generation_path=source, run_id="new"), no_api, no_api)


def test_validate_only_no_calls_and_validates_records_beyond_limit(eval_run):
    config, records = eval_run([dataset_record(i) for i in range(3)], LIMIT="1", MODE="validate-only")
    original = config.input_path.read_bytes()
    summary = execute(config, no_api, no_api)
    assert summary["status"] == "input_validated" and summary["counts"]["input"] == 3
    assert summary["counts"]["selected"] == 1 and summary["counts"]["generated"] == 0
    assert not summary["complete_score"] and config.input_path.read_bytes() == original
    records[-1]["rubrics"]["criteria"].append(records[-1]["rubrics"]["criteria"][0])
    atomic_jsonl(config.input_path, records)
    with pytest.raises(ValueError, match="duplicate rubric criterion_id"):
        execute(replace(config, run_id="invalid"), no_api, no_api)


@pytest.mark.parametrize(("count", "limit"), [(544, "all"), (573, "1000")])
def test_count_is_derived_from_file_and_limit_caps_selection(eval_run, count, limit):
    sample = {**dataset_record(0), "input": "Tình tiết, luật và lập luận áp dụng."}
    records = [{**sample, "doc_name": f"CASE-{i}"} for i in range(count)]
    config, _ = eval_run(records, MODE="validate-only", LIMIT=limit, EXPECTED_COUNT="stale")
    summary = execute(config, no_api, no_api)
    assert summary["counts"]["input"] == summary["counts"]["selected"] == count
    assert summary["api_calls_by_stage"] == {"generation": 0, "evaluation": 0}
    snapshot = strict_json((config.run_dir / "config.json").read_text("utf-8"))
    assert snapshot["identity"]["input_count"] == count


def test_empty_dataset_is_reported_in_validate_only(eval_run):
    config, _ = eval_run([], MODE="validate-only")
    with pytest.raises(ValueError, match="dataset is empty"):
        execute(config, no_api, no_api)


def test_resume_rejects_modified_evaluation_and_dataset(eval_run):
    config, records = eval_run()
    execute(config, gen_ok, judge_ok)
    result = config.run_dir / EVALUATIONS
    rows = read_jsonl(result)
    rows[0]["generation_sha256"] = "wrong"
    atomic_jsonl(result, rows)
    resumed = replace(config, resume=True)
    with pytest.raises(ValueError, match="Evaluation generation hash mismatch"):
        execute(resumed, no_api, no_api)
    records[0]["expected_answer"] += " Sửa gold."
    atomic_jsonl(config.input_path, records)
    with pytest.raises(ValueError, match="Resume identity differs"):
        execute(resumed, no_api, no_api)
    assert strict_json((config.run_dir / "summary.json").read_text("utf-8"))["complete_score"]
