from __future__ import annotations

from collections import Counter, defaultdict

from .api import GENERATOR, JUDGE
from .config import MAX_REVISIONS, Config
from .storage import append_jsonl, atomic_json, atomic_jsonl, now, read_jsonl, strict_json
from .workflow import candidate_rank, check_saved_step, final_record, rubric_from

STEPS = "rubric_steps.jsonl"
RECORDS = "rubric_records.jsonl"
REVIEWS = "rubric_quality_reviews.jsonl"
WARNINGS = "rubric_warnings.jsonl"
ERRORS = "errors.jsonl"


class RunJournal:
    def __init__(self, config: Config, selected: list[dict], snapshot: dict):
        self.path = config.run_dir
        self.samples = {row["doc_name"]: row for row in selected}
        self.lines = {row["doc_name"]: line for line, row in enumerate(selected, 1)}
        self.steps = defaultdict(dict)
        self.records = {}

        config_path = self.path / "config.json"
        if config.resume:
            saved = strict_json(config_path.read_text("utf-8"))
            if saved["identity"] != snapshot["identity"]:
                raise ValueError("Resume input, output, model settings or code differ from config.json")
        for filename in (STEPS, RECORDS, ERRORS):
            (self.path / filename).touch(exist_ok=True)
        for step in read_jsonl(self.path / STEPS, repair_tail=config.resume):
            doc_name = self._check_identity(step)
            key = (step["round"], step["stage"])
            if key in self.steps[doc_name]:
                raise ValueError(f"Duplicate step in checkpoint for {doc_name}")
            check_saved_step(step, self.steps[doc_name])
            self.steps[doc_name][key] = step
        for record in read_jsonl(self.path / RECORDS, repair_tail=config.resume):
            doc_name = self._check_identity(record)
            if doc_name in self.records:
                raise ValueError(f"Duplicate completed record for {doc_name}")
            self._check_completed(record, doc_name)
            self.records[doc_name] = record
        self.errors = read_jsonl(self.path / ERRORS, repair_tail=config.resume)
        for error in self.errors:
            self._check_identity(error)
        self._recover_reports()
        atomic_json(config_path, snapshot)

    def _check_identity(self, row):
        doc_name = row.get("doc_name")
        if doc_name not in self.lines or row.get("input_line") != self.lines[doc_name]:
            raise ValueError(f"Checkpoint identity mismatch for {doc_name}")
        return doc_name

    def _check_completed(self, record, doc_name):
        reviews = [self._round_event(row) for (_, stage), row in self.steps[doc_name].items()
                   if stage == "quality_judge"]
        if not reviews or (not reviews[-1]["review"]["approved"] and len(reviews) != MAX_REVISIONS + 1):
            raise ValueError(f"Completed record has an incomplete QA checkpoint for {doc_name}")
        best = reviews[-1] if reviews[-1]["review"]["approved"] else max(reviews, key=candidate_rank)
        expected = final_record(self.samples[doc_name], best, reviews[-1]["round"])
        keys = ("dataset", "selected_round", "revisions", "approved", "unresolved")
        if any(record.get(key) != expected[key] for key in keys):
            raise ValueError(f"Completed rubric does not match its checkpoint for {doc_name}")

    def get_step(self, doc_name, index, stage):
        return self.steps[doc_name].get((index, stage))

    def _round_event(self, step):
        doc_name, index = step["doc_name"], step["round"]
        gen = self.get_step(doc_name, index, "revision" if index else "generation")
        return {
            "event": "round_review", "doc_name": doc_name, "input_line": step["input_line"], "round": index,
            "candidate": rubric_from(gen["result"]), "revision_notes": gen["result"].get("revision_notes", []),
            "review": step["result"], "completed_at": step["completed_at"],
        }

    def _selection_event(self, record):
        return {
            "event": "final_selection", "doc_name": record["doc_name"], "input_line": record["input_line"],
            "selected_round": record["selected_round"], "revisions": record["revisions"],
            "approved": record["approved"], "quality_warning": not record["approved"],
            "selected_candidate": record["dataset"]["rubrics"],
            "unresolved": None if record["approved"] else record["unresolved"],
            "completed_at": record["completed_at"],
        }

    def _warning(self, record):
        event = self._selection_event(record)
        return {key: value for key, value in event.items() if key not in {"event", "selected_candidate"}}

    def _quality_events(self):
        for doc_name in self.samples:
            for (_, stage), step in self.steps.get(doc_name, {}).items():
                if stage == "quality_judge":
                    yield self._round_event(step)
            if doc_name in self.records:
                yield self._selection_event(self.records[doc_name])

    def _recover_reports(self):
        atomic_jsonl(self.path / REVIEWS, self._quality_events())
        atomic_jsonl(self.path / WARNINGS, (self._warning(row) for row in self.records.values() if not row["approved"]))

    def save_step(self, row):
        append_jsonl(self.path / STEPS, row)
        self.steps[row["doc_name"]][row["round"], row["stage"]] = row
        if row["stage"] == "quality_judge":
            append_jsonl(self.path / REVIEWS, self._round_event(row))

    def save_completed(self, row, input_line):
        row = {**row, "input_line": input_line}
        append_jsonl(self.path / RECORDS, row)
        self.records[row["doc_name"]] = row
        append_jsonl(self.path / REVIEWS, self._selection_event(row))
        if not row["approved"]:
            append_jsonl(self.path / WARNINGS, self._warning(row))

    def save_error(self, doc_name, input_line, error):
        calls = error.calls
        row = {"doc_name": doc_name, "input_line": input_line, "stage": calls[-1]["stage"], "error": str(error),
               "calls": calls, "failed_at": now()}
        append_jsonl(self.path / ERRORS, row)
        self.errors.append(row)

    def summary(self, config, *, status, skipped, fatal_error=None):
        completed, failed = len(self.records), len({error["doc_name"] for error in self.errors} - self.records.keys())
        criteria = [len(row["dataset"]["rubrics"]["criteria"]) for row in self.records.values()]
        rev_counts = Counter(sum(stage == "revision" for (_, stage) in self.steps.get(name, {}))
                             for name in self.samples)
        steps = [step for stages in self.steps.values() for step in stages.values()]
        calls = Counter(call["role"] for event in [*steps, *self.errors] for call in event["calls"])
        logical = Counter(step["stage"] for step in steps)
        approved = sum(row["approved"] for row in self.records.values())
        result = {
            "run_id": config.run_id, "status": status, "updated_at": now(),
            "counts": {
                "input": config.expected_count, "selected": len(self.samples), "completed": completed, "failed": failed,
                "pending": len(self.samples) - completed - failed, "skipped_on_resume": skipped,
                "approved": approved, "quality_warnings": completed - approved,
                "criteria": sum(criteria), "criteria_per_completed_sample": dict(sorted(Counter(criteria).items())),
                "revisions": logical["revision"], "samples_by_completed_revision_count": dict(sorted(rev_counts.items())),
                "api_calls": calls.total(), "api_calls_by_role": {role: calls[role] for role in (GENERATOR, JUDGE)},
                "completed_logical_stages": {stage: logical[stage] for stage in ("generation", "revision", "quality_judge")},
            },
            "missing_doc_names": [name for name in self.samples if name not in self.records],
            "final_output_jsonl": str(config.final_path),
        }
        if fatal_error is not None:
            result["fatal_error"] = str(fatal_error) or type(fatal_error).__name__
        atomic_json(self.path / "rubric_generation_summary.json", result)
        return result
