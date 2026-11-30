from __future__ import annotations

import asyncio
import logging
from collections import Counter

from tqdm import tqdm

from .api import APIClient, GENERATOR, JUDGE, TechnicalError
from .config import Config
from .journal import RunJournal
from .schema import validate_prepared
from .storage import atomic_jsonl, file_hash, file_lock, implementation_hash, read_hashed_jsonl, read_jsonl, same_path
from .workflow import bounded_map, build_sample

log = logging.getLogger(__name__)
REPEATED_HTTP_400_LIMIT = 3


async def run(config: Config, *, generator_transport=None, judge_transport=None) -> dict:
    rows, digest = read_hashed_jsonl(config.input_path)
    if len(rows) != config.expected_count:
        raise ValueError(f"EXPECTED_COUNT={config.expected_count}, found {len(rows)} records")
    seen = set()
    for number, row in enumerate(rows, 1):
        try:
            validate_prepared(row)
            if row["doc_name"] in seen:
                raise ValueError(f"Duplicate doc_name {row['doc_name']!r}")
            seen.add(row["doc_name"])
        except ValueError as exc:
            raise ValueError(f"{config.input_path}:{number}: {exc}") from None
    selected = rows[:config.limit]
    target = config.final_path
    if same_path(config.input_path, target) or target.is_relative_to(config.run_dir.resolve()):
        raise ValueError("Final output path must be distinct from input and from files in the run directory")

    target.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(target.with_name(target.name + ".publish.lock")):
        if config.resume:
            if not config.run_dir.is_dir():
                raise ValueError(f"Run directory for resume does not exist: {config.run_dir}")
        else:
            if target.exists():
                raise ValueError("Final output already exists. Resume its run or choose a new FINAL_OUTPUT_JSONL")
            try:
                config.run_dir.mkdir(parents=True)
            except FileExistsError:
                raise ValueError(f"Run already exists: {config.run_dir}. Use RESUME=1 or a new RUN_ID") from None
        with file_lock(config.run_dir / ".run.lock"):
            handler = logging.FileHandler(config.run_dir / "run.log", encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
            logger = logging.getLogger("legal_conclusion")
            previous_level = logger.level
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)
            try:
                snapshot = config.snapshot(digest, implementation_hash())
                journal = RunJournal(config, selected, snapshot)
                for role in ("generator", "judge"):
                    log.info("Model settings role=%s %s", role, snapshot["identity"][role])
                return await _generate(config, selected, digest, journal, generator_transport, judge_transport)
            except BaseException:
                log.exception("Run stopped run_id=%s", config.run_id)
                raise
            finally:
                logger.removeHandler(handler)
                logger.setLevel(previous_level)
                handler.close()


async def _generate(config, selected, digest, journal, generator_transport, judge_transport) -> dict:
    skipped = len(journal.records)
    pending = [(line, sample) for line, sample in enumerate(selected, 1) if sample["doc_name"] not in journal.records]
    log.info("Start run_id=%s selected=%d checkpoint_completed=%d concurrency=%d batch_size=%d",
             config.run_id, len(selected), skipped, config.concurrency, config.batch_size)
    try:
        if pending and config.final_path.exists():
            raise ValueError("Final output exists but the run checkpoint is incomplete")
        journal.summary(config, status="running", skipped=skipped)
        if pending:
            stop_reason = await _process_pending(config, pending, journal, skipped, generator_transport, judge_transport)
            if stop_reason is not None:
                return journal.summary(config, status="stopped_on_repeated_http_400", skipped=skipped,
                                       fatal_error=stop_reason)
        if len(journal.records) != len(selected):
            return journal.summary(config, status="completed_with_errors", skipped=skipped)
        if file_hash(config.input_path) != digest:
            raise ValueError("Prepared input changed during this run")
        dataset = [journal.records[sample["doc_name"]]["dataset"] for sample in selected]
        if config.final_path.exists():
            if read_jsonl(config.final_path) != dataset:
                raise ValueError("Existing final output differs from the completed run checkpoint")
        else:
            atomic_jsonl(config.final_path, dataset)
        log.info("Published %d samples to %s", len(dataset), config.final_path)
        return journal.summary(config, status="completed", skipped=skipped)
    except BaseException as exc:
        status = "interrupted" if isinstance(exc, (KeyboardInterrupt, asyncio.CancelledError)) else "failed"
        journal.summary(config, status=status, skipped=skipped, fatal_error=exc)
        raise


async def _process_pending(config, pending, journal, skipped, generator_transport, judge_transport):
    generator = APIClient(config, GENERATOR, generator_transport)
    judge = APIClient(config, JUDGE, judge_transport)
    rejections = Counter()
    stop_reason = None
    failed = 0

    async def process(item):
        nonlocal stop_reason, failed
        if stop_reason is not None:
            return
        line, sample = item
        doc_name = sample["doc_name"]
        try:
            result = await build_sample(sample, line, generator, judge, journal)
        except TechnicalError as exc:
            journal.save_error(doc_name, line, exc)
            failed += 1
            log.error("Sample failed doc_name=%s error=%s", doc_name, exc)
            call = exc.calls[-1]
            if call.get("status_code") == 400 and stop_reason is None:
                stage = call["stage"]
                signature = (stage, str(exc))
                rejections[signature] += 1
                if rejections[signature] == REPEATED_HTTP_400_LIMIT and not any(
                    saved_stage == stage for steps in journal.steps.values() for _, saved_stage in steps
                ):
                    stop_reason = f"Stopped scheduling new samples after {REPEATED_HTTP_400_LIMIT} identical errors: {exc}"
                    log.error("%s", stop_reason)
        else:
            journal.save_completed(result, line)
            if not result["approved"]:
                log.warning("Finalized with quality warning doc_name=%s selected_round=%d", doc_name, result["selected_round"])
            log.info("Sample completed doc_name=%s completed=%d/%d", doc_name, len(journal.records), len(journal.samples))
        progress.set_postfix(completed=len(journal.records), failed=failed, refresh=False)
        progress.update()

    try:
        with tqdm(total=len(journal.samples), initial=skipped, desc="Generating rubrics", unit="sample",
                  dynamic_ncols=True, disable=None, postfix={"completed": skipped, "failed": 0}) as progress:
            for start in range(0, len(pending), config.batch_size):
                await bounded_map(pending[start:start + config.batch_size], config.concurrency, process)
                if stop_reason is not None:
                    break
                journal.summary(config, status="running", skipped=skipped)
        return stop_reason
    finally:
        await asyncio.gather(generator.close(), judge.close())
