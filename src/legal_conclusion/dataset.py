from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from .schema import require_text, validate_prepared
from .storage import atomic_jsonl, read_jsonl, same_path


def normalize(text: str) -> str:
    """Canonical Unicode composition and whitespace only."""
    return " ".join(unicodedata.normalize("NFC", text).split())


def _facts(rows: list[dict], name: str) -> list[str]:
    facts = []
    for line, row in enumerate(rows, 1):
        data = row.get("input")
        if not isinstance(data, dict):
            raise ValueError(f"{name} line {line}: expected input object")
        facts.append(require_text(data.get("facts_clean"), f"{name} line {line}: input.facts_clean"))
    return facts


def _groups(keys, indices) -> dict:
    groups = defaultdict(list)
    for index in indices:
        key = keys[index]
        if key is not None:
            groups[key].append(index)
    return groups


def _lines(indices) -> list[int]:
    return [index + 1 for index in indices]


def _duplicates(groups) -> list[list[int]]:
    return [_lines(indices) for indices in groups.values() if len(indices) > 1]


def map_datasets(conclusions: list[dict], applications: list[dict], *,
                 expected_conclusions: int | None = None, expected_applications: int = 570) -> tuple[list[dict], dict]:
    conclusion_facts = _facts(conclusions, "Conclusion")
    application_facts = _facts(applications, "Rule Application")
    normalized_conclusions = list(map(normalize, conclusion_facts))
    normalized_applications = list(map(normalize, application_facts))
    left = list(range(len(conclusions)))
    right = list(range(len(applications)))
    matched = {}
    taken = set()

    def match(left_keys, right_keys, method):
        left_groups = _groups(left_keys, [index for index in left if index not in taken])
        right_groups = _groups(right_keys, [index for index in right if index not in matched])
        for key, app_indices in right_groups.items():
            options = left_groups.get(key, [])
            if len(options) == len(app_indices) == 1:
                index = options[0]
                matched[app_indices[0]] = (index, method)
                taken.add(index)

    def corroborated(facts, texts):
        return [(fact, normalize(value)) if isinstance(value, str) and value.strip() else None
                for fact, value in zip(facts, texts)]

    conclusion_texts = [row["input"].get("application") for row in conclusions]
    application_texts = [row.get("expected_answer") for row in applications]

    match(conclusion_facts, application_facts, "exact")
    match(corroborated(conclusion_facts, conclusion_texts),
          corroborated(application_facts, application_texts), "exact_with_application")
    match(conclusion_facts, application_facts, "exact_after_disambiguation")
    match(normalized_conclusions, normalized_applications, "normalized")
    match(corroborated(normalized_conclusions, conclusion_texts),
          corroborated(normalized_applications, application_texts), "normalized_with_application")
    match(normalized_conclusions, normalized_applications, "normalized_after_disambiguation")

    all_left_groups = _groups(normalized_conclusions, left)
    all_right_groups = _groups(normalized_applications, right)
    app_names = [require_text(row.get("doc_name"), f"Rule Application line {index + 1}: doc_name")
                 for index, row in enumerate(applications)]
    duplicate_app_names = {name: _lines(indices) for name, indices in _groups(app_names, right).items()
                           if len(indices) > 1}
    records, unresolved, matched_details = [], [], []
    changes = {"issues": [], "rules": []}
    errors = []
    used_by = {index: app_index for app_index, (index, _) in matched.items()}
    for app_index, app_row in enumerate(applications):
        identity = {"application_line": app_index + 1, "doc_name": app_names[app_index]}
        if app_index not in matched:
            key = normalized_applications[app_index]
            options = all_left_groups.get(key, [])
            unresolved.append({**identity, "status": "ambiguous" if options else "unmatched",
                               "conclusion_candidate_lines": _lines(options),
                               "competing_application_lines": _lines(
                                   index for index in all_right_groups[key] if index != app_index),
                               "already_matched_to_application": {
                                   index + 1: used_by[index] + 1 for index in options if index in used_by}})
            continue

        conclusion_index, method = matched[app_index]
        source = conclusions[conclusion_index]
        source_input = source["input"]
        app_input = app_row["input"]
        detail = {**identity, "conclusion_line": conclusion_index + 1, "method": method}
        matched_details.append(detail)
        record = {
            "doc_name": identity["doc_name"],
            "category": app_row.get("category"),
            "input": {
                "facts_clean": source_input["facts_clean"], "issues": app_input.get("issues"),
                "rules": app_input.get("rules"), "application": source_input.get("application"),
            },
            "expected_answer": source.get("expected_answer"),
        }
        try:
            validate_prepared(record)
        except ValueError as exc:
            errors.append({**detail, "error": str(exc)})
            continue
        records.append(record)
        for field in changes:
            if source_input.get(field) != app_input[field]:
                changes[field].append(detail)

    excluded = [index for index in left if index not in taken]
    duplicates = {
        "conclusion_exact": _duplicates(_groups(conclusion_facts, left)),
        "application_exact": _duplicates(_groups(application_facts, right)),
        "conclusion_normalized": _duplicates(all_left_groups),
        "application_normalized": _duplicates(all_right_groups),
    }
    counts = {
        "source_conclusion": len(conclusions), "source_application": len(applications),
        "matched": len(matched), "unmatched": sum(row["status"] == "unmatched" for row in unresolved),
        "ambiguous": sum(row["status"] == "ambiguous" for row in unresolved),
        "excluded_conclusion": len(excluded), "output": len(records),
        "unique_output_doc_names": len({row["doc_name"] for row in records}),
        "issues_changed": len(changes["issues"]), "rules_changed": len(changes["rules"]),
        "duplicate_facts_excess_rows": {key: sum(len(group) - 1 for group in groups)
                                        for key, groups in duplicates.items()},
        "duplicate_application_doc_names": len(duplicate_app_names),
    }
    troubles = []
    if expected_conclusions is not None and len(conclusions) != expected_conclusions:
        troubles.append(f"Expected {expected_conclusions} Conclusion rows, found {len(conclusions)}")
    if len(applications) != expected_applications:
        troubles.append(f"Expected {expected_applications} Rule Application rows, found {len(applications)}")
    if unresolved:
        troubles.append("Some Rule Application rows could not be mapped one-to-one")
    if errors:
        troubles.append("Some mapped records failed dataset validation")
    if duplicate_app_names or counts["unique_output_doc_names"] != expected_applications:
        troubles.append("Output must have the expected number of unique doc_name values")
    if [record["doc_name"] for record in records] != app_names:
        troubles.append("Output doc_name values must match Rule Application in order")
    report = {
        "ok": not troubles, "problems": troubles, "counts": counts,
        "matched_by_method": dict(Counter(detail["method"] for detail in matched_details)),
        "category_distribution": dict(Counter(row["category"] for row in records)),
        "duplicate_fact_groups_by_line": duplicates, "duplicate_application_doc_names": duplicate_app_names,
        "unresolved": unresolved, "invalid_records": errors, "changed_samples": changes,
        "unmapped_conclusion_records": [{"conclusion_line": index + 1, "doc_name": conclusions[index].get("doc_name")}
                                        for index in excluded],
    }
    return records, report


def prepare_dataset(conclusion_path: Path, application_path: Path, *,
                    expected_conclusions: int | None = None, expected_applications: int = 570):
    return map_datasets(read_jsonl(conclusion_path), read_jsonl(application_path),
                        expected_conclusions=expected_conclusions, expected_applications=expected_applications)


def save_prepared(records: list[dict], report: dict, output_path: Path, *, source_paths=()) -> None:
    if not report["ok"]:
        raise ValueError("Mapping validation failed. See the diagnostic report before exporting.")
    if any(same_path(output_path, source) for source in source_paths):
        raise ValueError("Prepared output path must be distinct from both source paths")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_jsonl(output_path, records)
