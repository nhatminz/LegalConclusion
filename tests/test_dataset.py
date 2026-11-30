from copy import deepcopy
from unicodedata import normalize

import pytest

from legal_conclusion.dataset import map_datasets, prepare_dataset, save_prepared
from legal_conclusion.storage import atomic_jsonl, read_jsonl


def conclusion(facts, reasoning="Lập luận gốc", gold="Quyết định gốc"):
    return {
        "doc_name": "cũ", "category": "cũ",
        "input": {"facts_clean": facts, "application": reasoning,
                  "issues": ["Issue cũ"], "rules": []},
        "expected_answer": gold,
    }


def application(facts, name="a.pdf", reasoning="Lập luận gốc"):
    return {
        "doc_name": name, "category": "Dân sự",
        "input": {
            "facts_clean": facts, "issues": ["Issue mới 1", "Issue mới 2"],
            "rules": [
                {"law_str": "BLDS", "citation_str": "Điều 1", "context_text": "Điều luật có hiệu lực"},
                {"law_str": "Nghị định", "citation_str": None, "context_text": "Toàn văn"},
            ],
        },
        "expected_answer": reasoning, "rubrics": {"ignored": True},
    }


def test_exact_and_unicode_mapping_keeps_source_and_application_order(tmp_path):
    decomposed = normalize("NFD", "Tình tiết số hai")
    original = [conclusion("Tình tiết một", gold="Bác yêu cầu"),
                conclusion(decomposed, reasoning="Lập luận   giữ nguyên", gold="Chấp nhận"),
                conclusion("Vụ án bị loại")]
    revised = [application(" Tình tiết\u00a0 số\n hai ", "two.pdf"),
               application("Tình tiết một", "one.pdf")]
    baseline = deepcopy((original, revised))
    left, right, target = [tmp_path / f"{name}.jsonl" for name in ("left", "right", "out")]
    atomic_jsonl(left, original)
    atomic_jsonl(right, revised)
    rows, report = prepare_dataset(left, right, expected_conclusions=3, expected_applications=2)
    save_prepared(rows, report, target, source_paths=(left, right))

    assert [row["doc_name"] for row in read_jsonl(target)] == ["two.pdf", "one.pdf"]
    assert rows[0] == {
        "doc_name": "two.pdf", "category": "Dân sự",
        "input": {**original[1]["input"], "issues": revised[0]["input"]["issues"], "rules": revised[0]["input"]["rules"]},
        "expected_answer": "Chấp nhận",
    }
    assert report["counts"]["excluded_conclusion"] == 1
    assert report["unmapped_conclusion_records"] == [{"conclusion_line": 3, "doc_name": "cũ"}]
    assert report["matched_by_method"] == {"normalized": 1, "exact": 1}
    assert report["counts"]["issues_changed"] == report["counts"]["rules_changed"] == 2
    assert report["category_distribution"] == {"Dân sự": 2}
    assert (original, revised) == baseline


def test_exact_is_preferred_to_normalized():
    rows, report = map_datasets(
        [conclusion("Có\nnghĩa vụ", gold="Trường hợp NFC"), conclusion("Có nghĩa vụ", gold="Trùng hoàn toàn")],
        [application("Có nghĩa vụ")], expected_conclusions=2, expected_applications=1,
    )
    assert report["ok"]
    assert report["matched_by_method"] == {"exact": 1}
    assert rows[0]["expected_answer"] == "Trùng hoàn toàn"


@pytest.mark.parametrize("app_facts,method", [("Trùng facts", "exact_with_application"),
                                              ("Trùng\n  facts", "normalized_with_application")])
def test_application_text_disambiguates_duplicate_facts(app_facts, method):
    rows, report = map_datasets(
        [conclusion("Trùng facts", "Lập luận khác", "Vụ khác"),
         conclusion("Trùng facts", "Lập luận\n chính xác", "Vụ cần lấy")],
        [application(app_facts, reasoning="Lập luận chính xác")],
        expected_conclusions=2, expected_applications=1,
    )
    assert report["ok"]
    assert report["matched_by_method"] == {method: 1}
    assert report["duplicate_fact_groups_by_line"]["conclusion_exact"] == [[1, 2]]
    assert rows[0]["expected_answer"] == "Vụ cần lấy"


def test_ambiguous_or_unmatched_aborts_without_replacing_previous_file(tmp_path):
    rows, report = map_datasets(
        [conclusion("Trùng facts"), conclusion("Trùng facts"), conclusion("Viết gần giống")],
        [application("Trùng facts"), application("Viết gần gióng", "unmatched")],
        expected_conclusions=3, expected_applications=2,
    )
    assert not report["ok"]
    assert not rows
    assert report["counts"]["ambiguous"] == report["counts"]["unmatched"] == 1
    assert report["unresolved"][0]["conclusion_candidate_lines"] == [1, 2]
    path = tmp_path / "old.jsonl"
    path.write_text("old", encoding="utf-8")
    with pytest.raises(ValueError, match="Mapping validation failed"):
        save_prepared(rows, report, path)
    assert path.read_text(encoding="utf-8") == "old"


def test_competing_application_rows_cannot_share_a_conclusion():
    rows, report = map_datasets(
        [conclusion("facts"), conclusion("irrelevant")], [application("facts"), application("facts", "b.pdf")],
        expected_conclusions=2, expected_applications=2,
    )
    assert not rows
    assert report["counts"]["ambiguous"] == 2
    assert report["unresolved"][0]["competing_application_lines"] == [2]


def test_duplicate_names_or_invalid_synchronized_rules_are_reported():
    invalid = application("Fact 2")
    invalid["input"]["rules"] = [{"law_str": "BLDS", "citation_str": "Điều 1"}]
    _, report = map_datasets(
        [conclusion("Fact 1"), conclusion("Fact 2")], [application("Fact 1"), invalid],
        expected_conclusions=2, expected_applications=2,
    )
    assert not report["ok"]
    assert report["duplicate_application_doc_names"] == {"a.pdf": [1, 2]}
    assert report["invalid_records"][0]["application_line"] == 2


def test_count_mismatch_and_no_source_overwrite(tmp_path):
    source = tmp_path / "left.jsonl"
    atomic_jsonl(source, [conclusion("facts")])
    rows, report = map_datasets([conclusion("facts")], [application("facts")])
    assert not report["ok"]
    assert "Expected 570 Rule Application rows, found 1" in report["problems"]
    assert report["counts"]["matched"] == 1
    _, report = map_datasets([conclusion("facts")], [application("facts")],
                            expected_conclusions=600, expected_applications=1)
    assert report["problems"] == ["Expected 600 Conclusion rows, found 1"]
    rows, report = map_datasets([conclusion("facts")], [application("facts")],
                                expected_conclusions=1, expected_applications=1)
    with pytest.raises(ValueError, match="distinct"):
        save_prepared(rows, report, source, source_paths=(source,))


def test_larger_conclusion_source_exports_570_matches_by_default(tmp_path):
    originals = [conclusion(f"Dữ kiện {index}") for index in range(1207)]
    originals[370]["input"]["facts_clean"] = originals[369]["input"]["facts_clean"]
    revised = [application(f"Dữ kiện {index}", f"doc-{index}") for index in range(1206, 636, -1)]
    revised[0]["input"]["facts_clean"] = "Dữ kiện\n1206"
    original_path, application_path, output = [tmp_path / f"{name}.jsonl" for name in ("original", "application", "out")]
    atomic_jsonl(original_path, originals)
    atomic_jsonl(application_path, revised)

    records, report = prepare_dataset(original_path, application_path)
    assert report["ok"]
    assert report["counts"]["source_conclusion"] == 1207
    assert report["counts"]["excluded_conclusion"] == 637
    assert report["matched_by_method"] == {"normalized": 1, "exact": 569}
    assert report["duplicate_fact_groups_by_line"]["conclusion_exact"] == [[370, 371]]
    save_prepared(records, report, output, source_paths=(original_path, application_path))
    assert [record["doc_name"] for record in read_jsonl(output)] == [record["doc_name"] for record in revised]
