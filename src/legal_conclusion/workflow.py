from __future__ import annotations

import asyncio
from collections import Counter

from .config import MAX_REVISIONS
from .schema import check_criteria, check_review, validate
from .storage import now


def candidate_rank(round_info: dict) -> tuple:
    review = round_info["review"]
    major = Counter(p["dimension"] for p in review["problems"] if p["severity"] == "major")
    minor = sum(p["severity"] == "minor" for p in review["problems"])
    return (-major["correctness"], -len(review["missing_criteria"]), -major["coverage"],
            -major.total(), -minor, round_info["round"])


def rubric_from(result: dict) -> dict:
    return {"criteria": result["criteria"]}


def final_record(sample: dict, best: dict, revisions: int) -> dict:
    review = best["review"]
    dataset = {**sample, "rubrics": best["candidate"]}
    validate("final_dataset", dataset)
    return {
        "doc_name": sample["doc_name"], "dataset": dataset,
        "selected_round": best["round"], "revisions": revisions, "approved": review["approved"],
        "unresolved": {"problems": review["problems"], "missing_criteria": review["missing_criteria"],
                       "overall_feedback": review["overall_feedback"]},
        "completed_at": now(),
    }


async def build_sample(sample: dict, input_line: int, generator, judge, journal) -> dict:
    doc_name = sample["doc_name"]
    source = {
        "doc_name": doc_name, "category": sample["category"],
        "input": {key: sample["input"][key] for key in ("facts_clean", "issues", "rules", "application")},
        "expected_answer": sample["expected_answer"],
    }
    rounds = []

    async def step(index, stage, client, payload):
        saved = journal.get_step(doc_name, index, stage)
        if saved is not None:
            return saved["result"]
        result, calls = await client.request(doc_name, stage, payload)
        journal.save_step({"doc_name": doc_name, "input_line": input_line, "round": index, "stage": stage,
                           "result": result, "calls": calls, "completed_at": now()})
        return result

    for index in range(MAX_REVISIONS + 1):
        gen_payload = {"source": source}
        if rounds:
            gen_payload.update(candidate=rounds[-1]["candidate"], feedback=rounds[-1]["review"])
        generated = await step(index, "revision" if index else "generation", generator, gen_payload)
        candidate = rubric_from(generated)
        notes = generated.get("revision_notes", [])
        review = await step(index, "quality_judge", judge,
                            {"source": source, "candidate": candidate, "revision_notes": notes})
        round_info = {"round": index, "candidate": candidate, "review": review}
        if review["approved"]:
            return final_record(sample, round_info, index)
        rounds.append(round_info)

    return final_record(sample, max(rounds, key=candidate_rank), MAX_REVISIONS)


def check_saved_step(row: dict, earlier: dict) -> None:
    index, stage, result = row["round"], row["stage"], row["result"]
    if type(index) is not int or not 0 <= index <= MAX_REVISIONS:
        raise ValueError("Invalid round in step journal")
    generator_stage = "revision" if index else "generation"
    if index:
        previous = earlier.get((index - 1, "quality_judge"))
        if previous is None or previous["result"]["approved"]:
            raise ValueError("Revision checkpoint requires a previous unapproved review")
    if stage not in {generator_stage, "quality_judge"}:
        raise ValueError("Invalid stage in step journal")
    validate(stage, result)
    if stage == "quality_judge":
        generation = earlier.get((index, generator_stage))
        if generation is None:
            raise ValueError("Quality Judge checkpoint has no candidate")
        check_review(result, rubric_from(generation["result"]))
    else:
        check_criteria(result)


async def bounded_map(items: list, concurrency: int, process) -> None:
    """Keep one worker per in-flight sample across generation and all QA rounds."""
    iterator = iter(items)

    async def worker():
        for item in iterator:
            await process(item)

    tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, len(items)))]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
