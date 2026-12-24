"""Check that tasks can tell a fix from no fix, before any agent run is spent on them.

For a task with a fix commit (every bugfix task, and convention tasks with apply_tests_from):
  before: checkout commit + the fix's test files -> check.cmd should FAIL
  after:  the fix commit itself                  -> check.cmd should PASS
A task that passes "before" can't detect the bug; one that fails "after" has a broken check
command or environment. Convention tasks without a fix get one informational run at C.
No Claude Code involved: this costs local CPU time only.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from repoctx.config import EvalConfig
from repoctx.evals import mining, runner
from repoctx.evals.tasks import ResolvedTask

PREFLIGHT_DIR = Path("eval/preflight")

OK = "ok"
PASSES_WITHOUT_FIX = "passes_without_fix"
FAILS_WITH_FIX = "fails_with_fix"
SETUP_FAILED = "setup_failed"
TIMEOUT = "timeout"
ERROR = "error"
INFO = "info"  # convention task without a fix: one run at C, nothing to compare


def task_hash(rt: ResolvedTask) -> str:
    """Changes whenever anything that affects the preflight result changes."""
    setup = rt.repo.setup_cmd
    check = rt.task.check.model_dump()
    if not check["must_pass"]:
        del check["must_pass"]  # so results from before it existed stay valid
    parts = {
        "checkout": rt.checkout,
        "fix": rt.fix,
        "check": check,
        "hidden_tests": [(c.path, c.status) for c in rt.hidden_tests],
        "setup": setup if setup is None or isinstance(setup, str) else
                 [s.model_dump() for s in setup],
    }  # fmt: skip
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def result_path(out_dir: Path, task_id: str) -> Path:
    return out_dir / f"{task_id}.json"


def load_result(out_dir: Path, task_id: str) -> dict[str, Any] | None:
    path = result_path(out_dir, task_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _side(
    ec: EvalConfig, rt: ResolvedTask, commit: str, *, hidden: bool, name: str, keep: bool
) -> dict[str, Any]:
    root = runner.work_dir(ec)
    run_dir = runner.checkout_dir(ec, rt.repo, "preflight", rt.id, name)
    side: dict[str, Any] = {"commit": commit}
    try:
        snapshot = runner.ensure_snapshot(rt.repo.path, commit, root, base=rt.cutoff)
        runner.prepare_run_dir(snapshot, run_dir)
        forbidden = [rt.fix] if rt.fix and commit != rt.fix else []
        runner.verify_history(run_dir, rt.repo.path, commit, forbidden)
        setup = runner.setup_checkout(ec, rt.repo, run_dir)
        if setup is not None:
            side["setup"] = setup
            if not setup["passed"]:
                return side
        if hidden:
            side["hidden_tests"] = runner.apply_hidden_tests(rt, run_dir)
        side["check"] = runner.run_check(rt, run_dir, ec.env())
    except (runner.RunSetupError, mining.GitError, OSError) as e:
        side["error"] = f"{type(e).__name__}: {e}"
    finally:
        if not keep:
            runner._rmtree(run_dir)
    return side


def _side_problem(side: dict[str, Any]) -> str | None:
    if "error" in side:
        return ERROR
    if "setup" in side and not side["setup"]["passed"]:
        return SETUP_FAILED
    if side["check"]["timed_out"]:
        return TIMEOUT
    return None


def preflight_task(ec: EvalConfig, rt: ResolvedTask, *, keep: bool = False) -> dict[str, Any]:
    result: dict[str, Any] = {
        "task": rt.id,
        "type": rt.task.type,
        "repo": rt.repo.name,
        "task_hash": task_hash(rt),
        "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "check_cmd": rt.task.check.cmd,
    }
    if rt.fix:
        before = _side(ec, rt, rt.checkout, hidden=True, name="before", keep=keep)
        result["before"] = before
        if problem := _side_problem(before):
            result["verdict"], result["failed_side"] = problem, "before"
            return result
        after = _side(ec, rt, rt.fix, hidden=False, name="after", keep=keep)
        result["after"] = after
        if problem := _side_problem(after):
            result["verdict"], result["failed_side"] = problem, "after"
        elif before["check"]["passed"]:
            result["verdict"] = PASSES_WITHOUT_FIX
        elif not after["check"]["passed"]:
            result["verdict"] = FAILS_WITH_FIX
        else:
            result["verdict"] = OK
    else:
        at_c = _side(ec, rt, rt.checkout, hidden=False, name="at_cutoff", keep=keep)
        result["at_cutoff"] = at_c
        result["verdict"] = _side_problem(at_c) or INFO
    return result


def save_result(out_dir: Path, result: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = result_path(out_dir, result["task"])
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return path


def summary_line(result: dict[str, Any]) -> str:
    verdict = result["verdict"]
    parts = [verdict.upper() if verdict == OK else verdict]
    for name in ("before", "after", "at_cutoff"):
        side = result.get(name)
        if not side:
            continue
        if "check" in side:
            c = side["check"]
            state = "timeout" if c["timed_out"] else ("pass" if c["passed"] else "fail")
            parts.append(f"{name}: {state} {c['seconds']:.0f}s")
        elif "setup" in side:
            parts.append(f"{name}: setup failed")
        elif "error" in side:
            parts.append(f"{name}: {side['error']}")
    return ", ".join(parts)
