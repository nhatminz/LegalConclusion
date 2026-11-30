import asyncio
from collections import Counter
from dataclasses import replace

import httpx
import pytest

from legal_conclusion.api import GENERATOR, JUDGE
from legal_conclusion.journal import ERRORS, RECORDS, REVIEWS, STEPS, WARNINGS
from legal_conclusion.pipeline import run
from legal_conclusion.storage import atomic_jsonl, read_jsonl, strict_json
from conftest import candidate, completion, problem, review, unpack


def execute(config, generator, judge):
    return asyncio.run(run(config, generator_transport=httpx.MockTransport(generator),
                           judge_transport=httpx.MockTransport(judge)))


def assert_never_called(request):
    pytest.fail(f"Unexpected API request to {request.url}")


def test_independent_roles_send_full_source_and_max_reasoning(make_run):
    config, samples = make_run(GENERATOR_API_KEY="generator-secret", JUDGE_API_KEY="judge-secret")
    samples[0]["extra_data"] = {"retain": True}
    atomic_jsonl(config.input_path, samples)
    bodies = []

    def generator(request):
        body, payload = unpack(request)
        bodies.append(body)
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer generator-secret"
        source = {key: value for key, value in samples[0].items() if key != "extra_data"}
        assert payload == {"source": source}
        return completion(candidate())

    def judge(request):
        body, payload = unpack(request)
        bodies.append(body)
        assert request.headers["Authorization"] == "Bearer judge-secret"
        assert payload["source"]["input"] == samples[0]["input"]
        assert payload["source"]["expected_answer"] == samples[0]["expected_answer"]
        assert payload["source"]["doc_name"] == samples[0]["doc_name"]
        assert payload["source"]["category"] == samples[0]["category"]
        assert payload["candidate"] == candidate()
        assert payload["revision_notes"] == []
        return completion(review())

    summary = execute(config, generator, judge)
    assert summary["counts"]["approved"] == 1
    assert summary["counts"]["api_calls_by_role"] == {GENERATOR: 1, JUDGE: 1}
    assert summary["counts"]["revisions"] == 0
    assert read_jsonl(config.final_path) == [{**samples[0], "rubrics": candidate()}]
    assert bodies[0]["response_format"]["json_schema"]["name"] != bodies[1]["response_format"]["json_schema"]["name"]
    assert bodies[0]["messages"][0]["content"] != bodies[1]["messages"][0]["content"]
    for body in bodies:
        assert body["chat_template_kwargs"] == {"thinking": True, "reasoning_effort": 100}
        assert body["max_tokens"] == 65536
        assert body["model"] == "DeepSeek-V4.1-Flash-1017"
        assert "PRIVATE_REASONING_MARKER" not in str(body)
    assert "PRIVATE_REASONING_MARKER" not in (config.run_dir / STEPS).read_text()
    snapshot = (config.run_dir / "config.json").read_text()
    assert "generator-secret" not in snapshot and "judge-secret" not in snapshot
    assert read_jsonl(config.run_dir / WARNINGS) == []


def test_role_overrides_are_used_in_http_requests_and_saved_for_resume(make_run):
    config, _ = make_run(
        BASE_URL="http://shared.local/v1", MODEL="shared-model", REASONING_EFFORT="25",
        GENERATOR_BASE_URL="http://generator.local:8001/v1", GENERATOR_MODEL="generator-model",
        GENERATOR_THINKING_MODE="off", GENERATOR_REASONING_EFFORT="37", GENERATOR_MAX_OUTPUT_TOKENS="8192",
        JUDGE_BASE_URL="http://judge.local:8002/v1/", JUDGE_MODEL="judge-model",
        JUDGE_REASONING_EFFORT="xhigh", JUDGE_RESPONSE_FORMAT="json_object",
    )

    def generator(request):
        body, _ = unpack(request)
        assert str(request.url) == "http://generator.local:8001/v1/chat/completions"
        assert body["model"] == "generator-model" and body["max_tokens"] == 8192
        assert body["chat_template_kwargs"] == {"thinking": True, "reasoning_effort": 37}
        assert body["response_format"]["type"] == "json_schema"
        return completion(candidate())

    def judge(request):
        body, _ = unpack(request)
        assert str(request.url) == "http://judge.local:8002/v1/chat/completions"
        assert body["model"] == "judge-model" and body["max_tokens"] == 65536
        assert body["chat_template_kwargs"] == {"thinking": True, "reasoning_effort": 75}
        assert body["response_format"] == {"type": "json_object"}
        return completion(review())

    execute(config, generator, judge)
    identity = strict_json((config.run_dir / "config.json").read_text())["identity"]
    assert identity["generator"]["chat_template_kwargs"]["reasoning_effort"] == 37
    assert identity["judge"]["base_url"] == "http://judge.local:8002/v1"

    same_effort = replace(config, resume=True, judge=replace(config.judge, thinking_mode="75"))
    assert execute(same_effort, assert_never_called, assert_never_called)["counts"]["skipped_on_resume"] == 1
    changed_effort = replace(config, resume=True, judge=replace(config.judge, thinking_mode="max"))
    with pytest.raises(ValueError, match="differ from config.json"):
        execute(changed_effort, assert_never_called, assert_never_called)


def test_revision_fixes_and_rebuts_feedback_and_judge_receives_notes(make_run):
    config, _ = make_run()
    notes = [
        {"criterion_id": "C1", "action": "disagreed", "explanation": "Application chỉ xác định khung hình phạt."},
        {"criterion_id": "C2", "action": "revised", "explanation": "Bổ sung quyết định về tội danh."},
    ]
    missing = [{"description": "Nêu tội danh.", "evidence": "Tuyên bố phạm tội Trộm cắp tài sản."}]
    feedback = review(False, problems=[problem("numerical_requirements")], missing=missing)
    initial = candidate()
    fixed = {"criteria": [
        *initial["criteria"], {"criterion_id": "C2", "description": "Nêu đúng tội danh.",
                              "evidence": missing[0]["evidence"]},
    ]}

    def generator(request):
        body, payload = unpack(request)
        if "feedback" not in payload:
            return completion(initial)
        assert body["response_format"]["json_schema"]["name"] == "conclusion_revision"
        assert payload["candidate"] == initial and payload["feedback"] == feedback
        assert "phản biện" in body["messages"][0]["content"]
        return completion({**fixed, "revision_notes": notes})

    def judge(request):
        _, payload = unpack(request)
        if payload["candidate"] == initial:
            return completion(feedback)
        assert payload["candidate"] == fixed
        assert payload["revision_notes"] == notes
        assert "feedback" not in payload
        return completion(review())

    summary = execute(config, generator, judge)
    report = read_jsonl(config.run_dir / REVIEWS)
    assert [event["event"] for event in report] == ["round_review", "round_review", "final_selection"]
    assert report[0]["review"] == feedback and report[1]["revision_notes"] == notes
    assert report[2]["selected_round"] == 1
    assert summary["counts"]["revisions"] == summary["counts"]["approved"] == 1
    assert read_jsonl(config.final_path)[0]["rubrics"] == fixed
    assert "revision_notes" not in read_jsonl(config.final_path)[0]["rubrics"]


def test_four_revisions_selects_best_review_and_logs_unresolved(make_run):
    config, _ = make_run()
    gen_count, judge_count = 0, 0
    missing = {"description": "Thiếu quyết định gắn với issue.", "evidence": "Tham chiếu quyết định."}
    reviews = [
        review(False, problems=[problem()]),
        review(False, problems=[problem("specificity"), problem("non_redundancy", "minor")]),
        review(False, missing=[missing]),
        review(False, problems=[problem("relevance"), problem("non_redundancy")]),
        review(False, problems=[problem()]),
    ]

    def generator(request):
        nonlocal gen_count
        _, payload = unpack(request)
        index = gen_count
        gen_count += 1
        if not index:
            return completion(candidate("Bản đầu"))
        assert payload["feedback"] == reviews[index - 1]
        return completion(candidate(f"Bản sửa {index}", revision_notes=[
            {"action": "revised", "explanation": "Đã đối chiếu phản hồi."},
        ]))

    def judge(request):
        nonlocal judge_count
        result = reviews[judge_count]
        judge_count += 1
        return completion(result)

    summary = execute(config, generator, judge)
    assert gen_count == judge_count == 5
    counts = summary["counts"]
    assert counts["completed"] == counts["quality_warnings"] == 1 and counts["approved"] == 0
    assert counts["revisions"] == 4 and counts["api_calls"] == 10
    selected = read_jsonl(config.run_dir / REVIEWS)[-1]
    assert selected["selected_round"] == 1 and selected["quality_warning"]
    assert selected["selected_candidate"] == candidate("Bản sửa 1")
    [warning] = read_jsonl(config.run_dir / WARNINGS)
    assert warning["unresolved"]["problems"] == reviews[1]["problems"]
    assert read_jsonl(config.final_path)[0]["rubrics"] == candidate("Bản sửa 1")


def test_technical_retries_do_not_consume_revisions(make_run):
    config, _ = make_run(API_MAX_RETRIES="1", JSON_RETRIES="1")
    seen = Counter()

    def generator(request):
        seen[GENERATOR] += 1
        body, payload = unpack(request)
        assert "feedback" not in payload
        if seen[GENERATOR] == 1:
            return httpx.Response(503)
        if seen[GENERATOR] == 2:
            return completion("{invalid JSON}")
        assert "Phản hồi trước không hợp lệ" in body["messages"][0]["content"]
        return completion(candidate())

    def judge(request):
        seen[JUDGE] += 1
        return completion(review(), finish="length" if seen[JUDGE] == 1 else "stop")

    summary = execute(config, generator, judge)
    assert summary["counts"]["revisions"] == 0
    assert summary["counts"]["api_calls_by_role"] == dict(seen) == {GENERATOR: 3, JUDGE: 2}
    assert len(read_jsonl(config.run_dir / STEPS)) == 2
    assert read_jsonl(config.run_dir / ERRORS) == []


def test_http_400_logs_provider_error_and_request_settings(make_run):
    config, _ = make_run(GENERATOR_API_KEY="fixture-test-key", API_MAX_RETRIES="3", JSON_RETRIES="2")
    calls = 0

    def generator(request):
        nonlocal calls
        calls += 1
        return httpx.Response(400, json={"error": {
            "message": "json_schema is unavailable.\nAuthorization: Bearer fixture-test-key",
            "param": "response_format", "type": "BadRequestError", "code": 400,
            "input": "PRIVATE_REQUEST_PAYLOAD",
        }})

    summary = execute(config, generator, assert_never_called)
    assert calls == 1 and summary["status"] == "completed_with_errors"
    assert summary["counts"]["failed"] == 1
    [error] = read_jsonl(config.run_dir / ERRORS)
    [call] = error["calls"]
    assert call["server_error"] == {
        "message": "json_schema is unavailable. Authorization: Bearer [redacted]",
        "param": "response_format", "type": "BadRequestError", "code": "400",
    }
    assert call["status_code"] == 400 and call["max_tokens"] == 65536 and call["response_format"] == "json_schema"
    assert "HTTP 400 [response_format]: json_schema is unavailable" in error["error"]
    log = (config.run_dir / "run.log").read_text()
    assert error["error"] in log
    assert "fixture-test-key" not in log + str(error)
    assert "PRIVATE_REQUEST_PAYLOAD" not in log + str(error)


def test_repeated_http_400_stops_new_samples_and_keeps_pending_for_resume(make_run):
    config, _ = make_run(8, CONCURRENCY="1", BATCH_SIZE="2")

    def generator(request):
        return httpx.Response(400, json={"detail": [{
            "loc": ["body", "max_tokens"], "msg": "Requested max_tokens is too large.",
            "type": "value_error", "input": 65536,
        }]})

    summary = execute(config, generator, assert_never_called)
    assert summary["status"] == "stopped_on_repeated_http_400"
    assert summary["counts"]["failed"] == 3 and summary["counts"]["pending"] == 5
    assert "Requested max_tokens is too large" in summary["fatal_error"]
    errors = read_jsonl(config.run_dir / ERRORS)
    assert len(errors) == 3
    assert errors[0]["calls"][0]["server_error"]["param"] == "body.max_tokens"
    assert not config.final_path.exists()

    resumed = execute(replace(config, resume=True), lambda _: completion(candidate()), lambda _: completion(review()))
    assert resumed["counts"]["completed"] == 8 and resumed["counts"]["failed"] == 0


def test_http_400_after_a_successful_stage_does_not_stop_other_samples(make_run):
    config, _ = make_run(5, CONCURRENCY="1")

    def generator(request):
        _, payload = unpack(request)
        if payload["source"]["doc_name"] in {"doc-1", "doc-2", "doc-3"}:
            return httpx.Response(400, text="Prompt exceeds the context limit.")
        return completion(candidate())

    summary = execute(config, generator, lambda _: completion(review()))
    assert summary["status"] == "completed_with_errors"
    assert summary["counts"]["completed"] == 2 and summary["counts"]["failed"] == 3
    assert read_jsonl(config.run_dir / ERRORS)[0]["calls"][0]["server_error"]["message"] == (
        "Prompt exceeds the context limit."
    )


def test_bound_applies_to_full_sample_workflow_across_roles(make_run):
    config, samples = make_run(12, CONCURRENCY="3", BATCH_SIZE="9")
    active, seen = set(), Counter()
    peak = 0

    async def generator(request):
        nonlocal peak
        _, payload = unpack(request)
        name = payload["source"]["doc_name"]
        seen[name] += 1
        if seen[name] == 1:
            active.add(name)
            peak = max(peak, len(active))
            assert len(active) <= config.concurrency
            return completion(candidate())
        assert name in active
        return completion(candidate(revision_notes=[{"action": "disagreed", "explanation": "Đã kiểm nguồn."}]))

    async def judge(request):
        _, payload = unpack(request)
        name = payload["source"]["doc_name"]
        assert name in active
        await asyncio.sleep(0.003 if name.endswith("0") else 0.001)
        if not payload["revision_notes"]:
            return completion(review(False, problems=[problem()]))
        active.remove(name)
        return completion(review())

    summary = execute(config, generator, judge)
    assert peak == 3 and not active
    assert all(count == 2 for count in seen.values())
    assert summary["counts"]["completed"] == 12
    assert [row["doc_name"] for row in read_jsonl(config.final_path)] == [row["doc_name"] for row in samples]


def test_partial_failure_resumes_at_exact_step_skips_completed_and_repairs_reports(make_run):
    config, samples = make_run(2, CONCURRENCY="1")
    notes = [{"action": "revised", "explanation": "Bổ sung nội dung đã tuyên."}]

    def generator(request):
        _, payload = unpack(request)
        if "feedback" in payload:
            return completion(candidate("Bản sửa đã checkpoint", revision_notes=notes))
        return completion(candidate())

    def judge(request):
        _, payload = unpack(request)
        if payload["source"]["doc_name"] == "doc-0":
            return completion(review())
        if not payload["revision_notes"]:
            return completion(review(False, problems=[problem()]))
        return httpx.Response(503)

    first = execute(config, generator, judge)
    assert first["status"] == "completed_with_errors"
    assert first["counts"]["completed"] == first["counts"]["failed"] == 1
    assert not config.final_path.exists()
    assert len(read_jsonl(config.run_dir / RECORDS)) == 1
    assert len(read_jsonl(config.run_dir / REVIEWS)) == 3
    assert read_jsonl(config.run_dir / ERRORS)[0]["doc_name"] == "doc-1"
    (config.run_dir / REVIEWS).unlink()
    with (config.run_dir / STEPS).open("ab") as handle:
        handle.write(b'{"doc_name": "doc-1",')

    def recover_judge(request):
        _, payload = unpack(request)
        assert payload["source"]["doc_name"] == "doc-1"
        assert payload["candidate"] == candidate("Bản sửa đã checkpoint")
        assert payload["revision_notes"] == notes
        return completion(review())

    resumed = replace(config, resume=True, concurrency=2)
    summary = execute(resumed, assert_never_called, recover_judge)
    assert summary["status"] == "completed"
    assert summary["counts"]["skipped_on_resume"] == 1
    assert summary["counts"]["failed"] == 0
    assert summary["counts"]["api_calls_by_role"] == {GENERATOR: 3, JUDGE: 4}
    assert len(read_jsonl(config.run_dir / REVIEWS)) == 5
    assert len(list(config.run_dir.glob("rubric_steps.jsonl.torn-tail.*.bak"))) == 1
    assert [row["doc_name"] for row in read_jsonl(config.final_path)] == [row["doc_name"] for row in samples]

    config.final_path.unlink()
    assert execute(resumed, assert_never_called, assert_never_called)["counts"]["skipped_on_resume"] == 2
    assert config.final_path.exists()


def test_no_rubric_is_fabricated_on_persistent_generation_failure(make_run):
    config, _ = make_run(JSON_RETRIES="1")
    summary = execute(config, lambda _: completion(candidate(groups=[])), assert_never_called)
    assert summary["counts"]["failed"] == 1 and summary["counts"]["criteria"] == 0
    assert summary["counts"]["api_calls_by_role"] == {GENERATOR: 2, JUDGE: 0}
    assert not config.final_path.exists()
    assert read_jsonl(config.run_dir / RECORDS) == []
    assert "Exhausted JSON retries" in read_jsonl(config.run_dir / ERRORS)[0]["error"]


def test_resume_rejects_changed_input_without_api_calls(make_run):
    config, samples = make_run()
    execute(config, lambda _: completion(candidate()), lambda _: completion(review()))
    original = strict_json((config.run_dir / "config.json").read_text())
    samples[0]["expected_answer"] += " Đã chỉnh sửa."
    atomic_jsonl(config.input_path, samples)
    with pytest.raises(ValueError, match="differ from config"):
        execute(replace(config, resume=True), assert_never_called, assert_never_called)
    assert strict_json((config.run_dir / "config.json").read_text()) == original


def test_locks_refuse_second_writer_for_same_final(make_run):
    from legal_conclusion.storage import file_lock

    config, _ = make_run()
    target = config.final_path
    target.parent.mkdir(parents=True)
    with file_lock(target.with_name(target.name + ".publish.lock")):
        with pytest.raises(ValueError, match="Another process holds"):
            execute(config, assert_never_called, assert_never_called)
    assert not config.run_dir.exists()
