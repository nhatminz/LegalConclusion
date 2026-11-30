from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
from uuid import uuid4

log = logging.getLogger(__name__)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def strict_json(text: str):
    def object_pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r}")
            result[key] = value
        return result

    def invalid_constant(value):
        raise ValueError(f"Invalid JSON constant {value}")

    def finite_float(value):
        result = float(value)
        if not isfinite(result):
            raise ValueError("JSON number is outside the supported finite range")
        return result

    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=invalid_constant, parse_float=finite_float)


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def implementation_hash() -> str:
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.suffix in {".py", ".txt", ".json"}:
            digest.update(str(path.relative_to(root)).encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def json_line(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n"


def append_jsonl(path: Path, value: dict) -> None:
    # Each append completes synchronously before the event loop schedules another worker.
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json_line(value))
        handle.flush()
        os.fsync(handle.fileno())


def _read_rows(handle, path, *, repair_tail=False, digest=None):
    offset = 0
    for number, line in enumerate(handle, 1):
        if digest is not None:
            digest.update(line)
        unterminated = not line.endswith(b"\n")
        try:
            row = strict_json(line.decode("utf-8"))
            if not isinstance(row, dict):
                raise ValueError("expected a JSON object")
        except ValueError as exc:
            if repair_tail and unterminated:
                backup = path.with_name(f"{path.name}.torn-tail.{uuid4().hex}.bak")
                backup.write_bytes(line)
                with path.open("r+b") as output:
                    output.truncate(offset)
                    output.flush()
                    os.fsync(output.fileno())
                log.warning("Recovered torn journal tail at %s:%d, backup %s", path, number, backup)
                break
            raise ValueError(f"{path}:{number}: {exc}") from None
        if repair_tail and unterminated:
            with path.open("ab") as output:
                output.write(b"\n")
                output.flush()
                os.fsync(output.fileno())
        yield row
        offset += len(line)
        if unterminated:
            break


def read_jsonl(path: Path, *, repair_tail=False) -> list[dict]:
    with path.open("rb") as handle:
        return list(_read_rows(handle, path, repair_tail=repair_tail))


def read_hashed_jsonl(path: Path) -> tuple[list[dict], str]:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        rows = list(_read_rows(handle, path, digest=digest))
    return rows, digest.hexdigest()


@contextmanager
def _atomic_writer(path: Path):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: Path, value: dict) -> None:
    with _atomic_writer(path) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def atomic_jsonl(path: Path, rows) -> None:
    with _atomic_writer(path) as handle:
        for row in rows:
            handle.write(json_line(row))


@contextmanager
def file_lock(path: Path):
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError(f"Another process holds {path}") from None
        yield


def same_path(left: Path, right: Path) -> bool:
    return left.resolve() == right.resolve() or (left.exists() and right.exists() and left.samefile(right))
