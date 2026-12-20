"""Blind grading of QA answers (PLAN.md Phase 1, task 7).

Answers from all conditions are shuffled together and shown without their condition. Grades go to
eval/grades.jsonl, keyed by run and tied to a hash of the answer: if a run is redone and its answer
changes, the old grade no longer applies and the answer shows up again.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GRADES_PATH = Path("eval/grades.jsonl")
SCORES = (0.0, 0.5, 1.0)


def run_key(record: dict[str, Any]) -> str:
    return f"{record['condition']}/{record['task']}/r{record['repeat']}"


def answer_hash(record: dict[str, Any]) -> str:
    return hashlib.sha256((record.get("answer") or "").encode("utf-8")).hexdigest()


def blind_id(record: dict[str, Any], seed: str = "") -> str:
    return hashlib.sha256(f"{seed}:{run_key(record)}".encode()).hexdigest()[:8]


def load_grades(path: Path = GRADES_PATH) -> dict[str, dict[str, Any]]:
    grades: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return grades
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            entry = json.loads(line)
            grades[entry["run"]] = entry  # last entry wins
    return grades


def grade_for(record: dict[str, Any], grades: dict[str, dict[str, Any]]) -> float | None:
    entry = grades.get(run_key(record))
    if entry is None or entry.get("answer_sha256") != answer_hash(record):
        return None
    return float(entry["score"])


def qa_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r.get("type") == "qa"]


def to_grade(
    records: list[dict[str, Any]],
    grades: dict[str, dict[str, Any]],
    seed: str = "",
    regrade: bool = False,
) -> list[dict[str, Any]]:
    """QA records still needing a grade, in a stable shuffled order that hides the condition."""
    todo = [r for r in qa_records(records) if regrade or grade_for(r, grades) is None]
    return sorted(todo, key=lambda r: blind_id(r, seed))


def save_grade(record: dict[str, Any], score: float, path: Path = GRADES_PATH) -> None:
    if score not in SCORES:
        raise ValueError(f"score must be one of {SCORES}")
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "run": run_key(record),
        "task": record["task"],
        "condition": record["condition"],
        "repeat": record["repeat"],
        "score": score,
        "answer_sha256": answer_hash(record),
        "graded_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")


def parse_score(text: str) -> float | str | None:
    """'0', '.5', '0.5', '1' -> score; 's' / 'q' -> command; anything else -> None."""
    t = text.strip().lower()
    if t in ("s", "q"):
        return t
    try:
        value = float(t)
    except ValueError:
        return None
    return value if value in SCORES else None
