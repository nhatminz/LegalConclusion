from __future__ import annotations

import asyncio
import hashlib
import logging
from contextlib import AsyncExitStack, contextmanager
from pathlib import Path

from tqdm import tqdm

from legal_conclusion.api import TechnicalError
from legal_conclusion.storage import file_hash, file_lock, implementation_hash, now, read_hashed_jsonl, same_path
from legal_conclusion.workflow import bounded_map

from .api import EvaluationClient, prompt_text
from .config import EvaluationConfig
from .data import Sample, canonical_hash, check_generations, read_dataset
from .journal import RunJournal
from .scoring import judge_schema, parse_scores, score_components

log = logging.getLogger(__name__)


def _snapshot(config: EvaluationConfig, digest: str, input_count: int, source_digest: str | None) -> dict:
    root = Path(__file__).parent
    code = {p.relative_to(root).as_posix(): file_hash(p) for p in root.rglob("*.py")}
    return {
        "identity": {
            "run_id": config.run_id, "mode": config.mode, "input_jsonl": str(config.input_path), "input_sha256": digest,
            "limit": config.limit, "input_count": input_count,
            "generator": config.generator.request_settings() if config.mode != "judge-only" else None,
            "judge": config.judge.request_settings(),
            "generation_jsonl": str(config.generation_path) if config.generation_path is not None else None,
            "generation_jsonl_sha256": source_digest,
            "implementation_sha256": canonical_hash({"evaluation": code, "shared": implementation_hash()}),
            "prompt_sha256": {name: hashlib.sha256(prompt_text(name).encode("utf-8")).hexdigest()
                              for name in ("model", "judge")},
            "judge_schema_sha256": canonical_hash(judge_schema()),
        },
        "runtime": {
            "output_dir": str(config.output_dir), "batch_size": config.batch_size,
            "generator_concurrency": config.generator.concurrency,
            "judge_concurrency": config.judge.concurrency, "api_timeout_seconds": config.api_timeout,
            "api_max_retries": config.api_max_retries, "judge_json_retries": config.judge_json_retries,
            "retry_backoff_seconds": config.retry_backoff,
        },
    }


@contextmanager
def _run_log(path: Path):
    logger = logging.getLogger(__package__)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    previous_level, previous_propagate = logger.level, logger.propagate
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate
        handler.close()


async def run(config: EvaluationConfig, *, generator_transport=None, judge_transport=None) -> dict:
    all_samples, digest = read_dataset(config.input_path)
    selected = {name: all_samples[name] for name in list(all_samples)[:config.limit]}
    source, source_digest = {}, None
    if config.generation_path is not None:
        if same_path(config.input_path, config.generation_path) or config.generation_path.is_relative_to(config.run_dir.resolve()):
            raise ValueError("GENERATION_JSONL must be a separate source file outside this run directory")
        rows, source_digest = read_hashed_jsonl(config.generation_path)
        source = check_generations(rows, all_samples)
    snapshot = _snapshot(config, digest, len(all_samples), source_digest)
    path = config.run_dir
    if config.resume:
        if not path.is_dir() or path.is_symlink():
            raise ValueError(f"Resume requires an existing run directory: {path}")
    else:
        try:
            path.mkdir(parents=True)
        except FileExistsError:
            raise ValueError(f"Run already exists: {path}. Use RESUME=1 or a new RUN_ID") from None
    with file_lock(path / ".run.lock"):
        journal = RunJournal(config, selected, snapshot, source)
        with _run_log(path / "run.log"):
            log.info("Start run_id=%s mode=%s input=%d selected=%d generator=%s judge=%s", config.run_id, config.mode,
                     len(all_samples), len(selected), snapshot["identity"]["generator"], snapshot["identity"]["judge"])
            log.info("Runtime: %s", snapshot["runtime"])
            try:
                if config.mode == "validate-only":
                    return journal.summarize("input_validated")
                for name in selected:
                    if name in source and name not in journal.generations:
                        journal.save_generation(source[name])
                journal.summarize("running")
                await _execute(config, journal, generator_transport, judge_transport)
                if file_hash(config.input_path) != digest:
                    raise ValueError("Input dataset changed during evaluation")
                if config.generation_path is not None and file_hash(config.generation_path) != source_digest:
                    raise ValueError("Generation source changed during evaluation")
                status = "completed" if len(journal.evaluations) == len(selected) else "completed_with_unfinished_samples"
                if status == "completed" and any(row["needs_review"] for row in journal.evaluations.values()):
                    status = "completed_with_needs_review"
                result = journal.summarize(status)
                log.info("Finish status=%s counts=%s", status, result["counts"])
                return result
            except BaseException as exc:
                status = "interrupted" if isinstance(exc, (asyncio.CancelledError, KeyboardInterrupt)) else "failed"
                journal.summarize(status, fatal_error=str(exc) or type(exc).__name__)
                log.exception("Run stopped run_id=%s", config.run_id)
                raise


async def _execute(config: EvaluationConfig, journal: RunJournal, generator_transport, judge_transport) -> None:
    targets = list(journal.samples.values())
    gen_skipped, judge_skipped = len(journal.generations), len(journal.evaluations)
    gen_failed = judge_failed = 0
    needs_review = sum(row["needs_review"] for row in journal.evaluations.values())

    async with AsyncExitStack() as stack:
        generator = None
        if config.mode == "full":
            generator = await stack.enter_async_context(EvaluationClient(config, config.generator, "generation", generator_transport))
        judge = await stack.enter_async_context(EvaluationClient(config, config.judge, "evaluation", judge_transport))
        gen_bar = stack.enter_context(tqdm(
            total=len(targets), initial=gen_skipped, position=0, unit="sample",
            desc="Generation" if generator else "Generation (imported)", dynamic_ncols=True, disable=None,
            postfix={"completed": gen_skipped, "failed": 0, "skipped": gen_skipped},
        ))
        judge_bar = stack.enter_context(tqdm(
            total=len(targets), initial=judge_skipped, position=1, unit="sample", desc="Evaluation Judge",
            dynamic_ncols=True, disable=None,
            postfix={"completed": judge_skipped, "failed": 0, "skipped": judge_skipped, "needs_review": needs_review},
        ))

        async def generate(sample: Sample):
            nonlocal gen_failed
            try:
                text, _, calls = await generator.request(sample.doc_name, sample.model_input)
            except TechnicalError as exc:
                gen_failed += 1
                journal.record_errors(sample, "generation", exc.calls, str(exc))
                log.error("Generation failed doc_name=%s: %s", sample.doc_name, exc)
            else:
                generation = {**sample.identity, "run_id": config.run_id, "model": config.generator.model,
                              "raw_response": text, "generation_sha256": canonical_hash(text),
                              "metadata": {"completed_at": now(), "finish_reason": calls[-1]["finish_reason"], "calls": calls}}
                journal.save_generation(generation)
                journal.record_errors(sample, "generation", calls)
                log.info("Generation saved doc_name=%s", sample.doc_name)
            gen_bar.set_postfix(completed=len(journal.generations), failed=gen_failed, skipped=gen_skipped, refresh=False)
            gen_bar.update(1)

        async def evaluate(sample: Sample):
            nonlocal judge_failed, needs_review
            generation = journal.generations[sample.doc_name]
            answer = generation["raw_response"]
            try:
                raw, scores, calls = await judge.request(
                    sample.doc_name, sample.judge_input(answer),
                    parse=lambda content: parse_scores(content, sample.criteria, answer),
                )
            except TechnicalError as exc:
                judge_failed += 1
                journal.record_errors(sample, "evaluation", exc.calls, str(exc))
                log.error("Evaluation failed doc_name=%s: %s", sample.doc_name, exc)
            else:
                components = score_components(scores)
                needs_sample_review = components["sample_score"] is None
                evaluation = {**sample.identity, "run_id": config.run_id, "judge_model": config.judge.model,
                              "generation_sha256": generation["generation_sha256"], "criterion_scores": scores,
                              "raw_judge_response": raw, "score_components": components,
                              "needs_review": needs_sample_review, "metadata": {"completed_at": now(), "calls": calls}}
                journal.save_evaluation(evaluation)
                journal.record_errors(sample, "evaluation", calls)
                needs_review += needs_sample_review
                log.info("Evaluation saved doc_name=%s needs_review=%s", sample.doc_name, needs_sample_review)
            judge_bar.set_postfix(completed=len(journal.evaluations), failed=judge_failed, skipped=judge_skipped,
                                  needs_review=needs_review, refresh=False)
            judge_bar.update(1)

        for start in range(0, len(targets), config.batch_size):
            batch = targets[start:start + config.batch_size]
            if generator is not None:
                await bounded_map([sample for sample in batch if sample.doc_name not in journal.generations],
                                  config.generator.concurrency, generate)
            await bounded_map([sample for sample in batch
                               if sample.doc_name in journal.generations and sample.doc_name not in journal.evaluations],
                              config.judge.concurrency, evaluate)
            journal.summarize("running")
