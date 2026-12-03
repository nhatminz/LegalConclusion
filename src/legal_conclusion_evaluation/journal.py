from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

from legal_conclusion.storage import append_jsonl, atomic_json, now, read_jsonl, same_path, strict_json

from .config import EvaluationConfig
from .data import Sample, canonical_hash, check_generations, check_identity
from .scoring import aggregate, parse_scores, score_components

GENERATIONS = "generations.jsonl"
EVALUATIONS = "evaluations.jsonl"
ERRORS = "errors.jsonl"


class RunJournal:
    def __init__(self, config: EvaluationConfig, samples: dict[str, Sample], snapshot: dict,
                 source: dict[str, dict]):
        self.path = config.run_dir
        self.samples = samples
        self.config = config
        self.input_count = snapshot["identity"]["input_count"]
        self.source = source
        self._check_paths(config.input_path, config.generation_path)

        config_path = self.path / "config.json"
        if config.resume:
            saved = strict_json(config_path.read_text("utf-8"))
            previous = saved.get("identity") if isinstance(saved, dict) else None
            current = snapshot["identity"]
            if isinstance(previous, dict) and previous.get("judge_schema_sha256") != current["judge_schema_sha256"]:
                raise ValueError("Resume Judge schema differs from config.json. Start a new RUN_ID with MODE=judge-only "
                                 "and GENERATION_JSONL pointing to the old run's generations.jsonl.")
            if previous != current:
                raise ValueError("Resume identity differs from config.json (input, source, selection, model or code)")
        else:
            atomic_json(config_path, snapshot)
        for filename in (GENERATIONS, EVALUATIONS, ERRORS):
            (self.path / filename).touch(exist_ok=True)

        self.generations = check_generations(self._load(GENERATIONS), samples)
        for name, row in self.generations.items():
            if config.mode == "judge-only" and row != source.get(name):
                raise ValueError(f"Imported generation checkpoint differs from GENERATION_JSONL for {name}")
            if config.mode == "full" and row["model"] != config.generator.model:
                raise ValueError(f"Generation model mismatch for {name}")

        self.evaluations = {}
        for row in self._load(EVALUATIONS):
            sample = check_identity(row, samples)
            if sample.doc_name in self.evaluations:
                raise ValueError(f"Duplicate evaluation for {sample.doc_name}")
            self._check_evaluation(sample, row)
            self.evaluations[sample.doc_name] = row

        self.errors = self._load(ERRORS)
        for row in self.errors:
            check_identity(row, samples)
            if row.get("stage") not in {"generation", "evaluation"} or row.get("status") not in {"failed", "recovered"}:
                raise ValueError("Invalid error journal stage or status")
        atomic_json(config_path, snapshot)

    def _check_paths(self, dataset_path: Path, generation_path: Path | None) -> None:
        sources = [source for source in (dataset_path, generation_path) if source is not None]
        for name in ("config.json", "summary.json", "run.log", GENERATIONS, EVALUATIONS, ERRORS):
            path = self.path / name
            if path.is_symlink() or any(same_path(path, source) for source in sources):
                raise ValueError(f"Run artifact must be writable and distinct from input/source: {path}")

    def _load(self, name: str) -> list[dict]:
        return read_jsonl(self.path / name, repair_tail=self.config.resume)

    def _check_evaluation(self, sample: Sample, row: dict) -> None:
        name = sample.doc_name
        generation = self.generations.get(name)
        if generation is None or row.get("generation_sha256") != generation["generation_sha256"]:
            raise ValueError(f"Evaluation generation hash mismatch for {name}")
        raw = row.get("raw_judge_response")
        if not isinstance(raw, str) or row.get("judge_model") != self.config.judge.model:
            raise ValueError(f"Invalid Judge response or model in checkpoint for {name}")
        scores = parse_scores(raw, sample.criteria)
        components = score_components(scores)
        if (row.get("criterion_scores") != scores or row.get("score_components") != components
                or row.get("needs_review") is not (components["sample_score"] is None)):
            raise ValueError(f"Evaluation score data mismatch for {name}")

    def save_generation(self, record: dict) -> None:
        append_jsonl(self.path / GENERATIONS, record)
        self.generations[record["doc_name"]] = record

    def save_evaluation(self, record: dict) -> None:
        append_jsonl(self.path / EVALUATIONS, record)
        self.evaluations[record["doc_name"]] = record

    def record_errors(self, sample: Sample, stage: str, calls: list[dict], error: str | None = None) -> None:
        rejected = [call for call in calls if "error" in call]
        if error is None and not rejected:
            return
        row = {**sample.identity, "stage": stage, "status": "failed" if error is not None else "recovered",
               "error": error, "calls": rejected, "recorded_at": now()}
        append_jsonl(self.path / ERRORS, row)
        self.errors.append(row)

    def summarize(self, status: str, *, fatal_error: str | None = None) -> dict:
        failed_errors = {}
        api_calls = Counter()
        if self.config.mode == "full":
            api_calls["generation"] = sum(len(row["metadata"]["calls"]) for row in self.generations.values())
        api_calls["evaluation"] = sum(len(row["metadata"]["calls"]) for row in self.evaluations.values())
        for row in self.errors:
            name = row["doc_name"]
            completed_stage = self.generations if row["stage"] == "generation" else self.evaluations
            if row["status"] == "failed":
                api_calls[row["stage"]] += len(row["calls"])
                if name not in completed_stage:
                    failed_errors[name] = row
        scores = {name: row["score_components"]["sample_score"] for name, row in self.evaluations.items()
                  if not row["needs_review"]}

        def breakdown(names: list[str]) -> tuple[dict, dict]:
            selected = len(names)
            evaluated = sum(name in self.evaluations for name in names)
            generated = sum(name in self.generations for name in names)
            failed = sum(name in failed_errors for name in names)
            sample_scores = [scores[name] for name in names if name in scores]
            scored = len(sample_scores)
            counts = {"selected": selected, "generated": generated, "evaluated": evaluated, "scored": scored,
                      "failed": failed, "pending": selected - evaluated - failed, "needs_review": evaluated - scored}
            return counts, aggregate(sample_scores, selected)

        names = list(self.samples)
        counts, metrics = breakdown(names)
        categories = defaultdict(list)
        for name, sample in self.samples.items():
            categories[sample.identity["category"]].append(name)
        by_category = {}
        for category, category_names in categories.items():
            category_counts, category_metrics = breakdown(category_names)
            by_category[category] = {"counts": category_counts, **category_metrics}

        result = {
            "run_id": self.config.run_id, "mode": self.config.mode, "status": status, "updated_at": now(),
            "counts": {"input": self.input_count, **counts}, **metrics, "by_category": by_category,
            "api_calls_by_stage": {stage: api_calls[stage] for stage in ("generation", "evaluation")},
            "evaluated_model": (next(iter(self.source.values()))["model"] if self.source else None)
                if self.config.mode == "judge-only" else self.config.generator.model,
            "judge_model": self.config.judge.model,
            "selected_set_sha256": canonical_hash(sorted(sample.identity["sample_sha256"] for sample in self.samples.values())),
            "scored_set_sha256": canonical_hash(sorted(self.samples[name].identity["sample_sha256"] for name in scores)),
            "unscored_doc_names": [name for name in names if name not in scores],
            "needs_review_doc_names": [name for name in names if name in self.evaluations and name not in scores],
            "failures": [{key: failed_errors[name][key] for key in ("doc_name", "stage", "error")}
                         for name in names if name in failed_errors],
            "missing_generation_doc_names": [name for name in names if name not in self.generations]
                if self.config.mode == "judge-only" else [],
        }
        if fatal_error is not None:
            result["fatal_error"] = fatal_error
        atomic_json(self.path / "summary.json", result)
        return result
