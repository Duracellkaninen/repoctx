"""Run headless Claude Code on eval tasks.

One run = one task x one condition x one repeat:
  1. A per-checkout "snapshot" clone is made once: history cut at the checkout commit, every other
     ref deleted, then garbage-collected, so later commits (the fix!) are not in it at all.
  2. Each run gets a fresh clone of that snapshot (and the repo's setup_cmd, if any).
     The runner checks the history really stops at the checkout before starting the agent.
  3. `claude -p` runs with the condition's MCP config and the shared eval settings. The full
     stream-json transcript is saved.
  4. The agent's changes are saved as a patch. Then, per type:
     - bugfix: the fix commit's test files are copied in, then check.cmd runs (exit 0 = pass);
     - qa: the answer is saved for grading, and file_hit is scored automatically;
     - convention: the feature commit's test files are copied in, if the task has one, then
       check.cmd runs, and the added lines are searched for the helper.
  5. eval/runs/<cond>/<task>.r<n>.json gets everything, including Claude Code version and model.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from repoctx.config import EvalConfig, RepoConfig
from repoctx.evals import mining
from repoctx.evals.tasks import ResolvedTask

MCP_DIR = Path("eval/mcp")
RUNS_DIR = Path("eval/runs")
OUTPUT_TAIL_CHARS = 4000
SNAPSHOT_BRANCH = "main"
_SNAPSHOT_MARKER = "repoctx-snapshot"


class RunSetupError(RuntimeError):
    pass


def work_dir(ec: EvalConfig) -> Path:
    return ec.work_dir or Path(tempfile.gettempdir()) / "repoctx-eval"


def mcp_config_path(cond: str, mcp_dir: Path = MCP_DIR) -> Path:
    path = mcp_dir / f"{cond}.json"
    if not path.exists():
        raise FileNotFoundError(f"no MCP config for condition {cond!r}: {path}")
    json.loads(path.read_text(encoding="utf-8"))  # must be valid JSON
    return path


def run_stem(task_id: str, repeat: int) -> str:
    return f"{task_id}.r{repeat}"


def record_path(runs_dir: Path, cond: str, task_id: str, repeat: int) -> Path:
    return runs_dir / cond / f"{run_stem(task_id, repeat)}.json"


# ---------------------------------------------------------------- filesystem / git helpers


def _rmtree(path: Path) -> None:
    def onexc(func: Any, p: str, _exc: BaseException) -> None:
        os.chmod(p, stat.S_IWRITE)  # git object files are read-only on Windows
        func(p)

    if path.exists():
        shutil.rmtree(path, onexc=onexc)


def _git_bytes(repo: Path, *args: str) -> bytes:
    proc = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if proc.returncode != 0:
        raise mining.GitError(
            f"git {' '.join(args)} failed: {proc.stderr.decode(errors='replace')}"
        )
    return proc.stdout


def _has_object(repo: Path, sha: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-e", f"{sha}^{{commit}}"], capture_output=True
    )
    return proc.returncode == 0


_CLONE_OPTS = ("-c", "core.autocrlf=false", "-c", "core.longpaths=true")


def ensure_snapshot(src: Path, sha: str, root: Path) -> Path:
    """A clone of `src` whose only history is `sha` and its ancestors. Built once, then reused."""
    dest = root / "snapshots" / f"{src.name}-{sha[:12]}"
    marker = dest / ".git" / _SNAPSHOT_MARKER
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == sha:
        return dest
    _rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    g = mining._git
    g(
        dest.parent,
        "clone",
        "-q",
        "--no-local",
        "--no-tags",
        "--no-checkout",
        *_CLONE_OPTS,
        str(src),
        dest.name,
    )
    g(dest, "checkout", "-q", "-B", SNAPSHOT_BRANCH, sha)
    g(dest, "remote", "remove", "origin")
    for ref in g(dest, "for-each-ref", "--format=%(refname)").split():
        if ref != f"refs/heads/{SNAPSHOT_BRANCH}":
            g(dest, "update-ref", "-d", ref)
    g(dest, "reflog", "expire", "--expire=now", "--expire-unreachable=now", "--all")
    g(dest, "gc", "-q", "--prune=now")
    marker.write_text(sha, encoding="utf-8")
    return dest


def prepare_run_dir(snapshot: Path, run_dir: Path) -> None:
    _rmtree(run_dir)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    mining._git(run_dir.parent, "clone", "-q", *_CLONE_OPTS, str(snapshot), run_dir.name)
    mining._git(run_dir, "remote", "remove", "origin")


def verify_history(run_dir: Path, src: Path, checkout: str, forbidden: list[str]) -> None:
    """Refuse to start an agent that could see commits after its checkout."""
    head = mining._git(run_dir, "rev-parse", "HEAD").strip()
    if head != checkout:
        raise RunSetupError(f"checkout is at {head[:10]}, expected {checkout[:10]}")
    for sha in forbidden:
        if _has_object(run_dir, sha):
            raise RunSetupError(f"commit {sha[:10]} is visible in the run checkout")
    have = int(mining._git(run_dir, "rev-list", "--all", "--count").strip())
    want = int(mining._git(src, "rev-list", "--count", checkout).strip())
    if have != want:
        raise RunSetupError(f"run checkout has {have} commits, expected {want} (history leak?)")


def _tree_of_worktree(run_dir: Path) -> str:
    """Tree id of the working tree (tracked + untracked, minus ignored). Leaves the index clean."""
    mining._git(run_dir, "add", "-A")
    tree = mining._git(run_dir, "write-tree").strip()
    mining._git(run_dir, "reset", "-q")
    return tree


# ---------------------------------------------------------------- processes


def _kill_tree(proc: subprocess.Popen[Any]) -> None:
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    proc.wait()


def _tail(data: bytes | str, n: int = OUTPUT_TAIL_CHARS) -> str:
    text = data.decode("utf-8", errors="replace") if isinstance(data, bytes) else data
    return text[-n:]


def run_shell(
    cmd: str, cwd: Path, timeout_s: int, env: dict[str, str] | None = None
) -> dict[str, Any]:
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
    )
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        out = b""
    rc = None if timed_out else proc.returncode
    return {
        "cmd": cmd,
        "exit_code": rc,
        "passed": rc == 0,
        "timed_out": timed_out,
        "seconds": round(time.monotonic() - t0, 2),
        "output_tail": _tail(out or b""),
    }


def claude_argv(ec: EvalConfig, prompt: str, mcp_config: Path) -> list[str]:
    argv = [
        *ec.claude_cmd,
        "-p",
        prompt,
        "--output-format",
        "stream-json",
        "--verbose",  # stream-json needs it in print mode
        "--max-turns",
        str(ec.max_turns),
        "--mcp-config",
        str(mcp_config.resolve()),
        "--strict-mcp-config",
        "--permission-mode",
        ec.permission_mode,
    ]
    if ec.model:
        argv += ["--model", ec.model]
    if ec.setting_sources:
        argv += ["--setting-sources", ec.setting_sources]
    if ec.allowed_tools:
        argv += ["--allowedTools", ",".join(ec.allowed_tools)]
    if ec.disallowed_tools:
        argv += ["--disallowedTools", ",".join(ec.disallowed_tools)]
    return argv


def claude_version(ec: EvalConfig) -> str:
    try:
        proc = subprocess.run([*ec.claude_cmd, "--version"], capture_output=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:
        return f"unknown ({type(e).__name__})"
    return proc.stdout.decode(errors="replace").strip() or "unknown"


def run_claude(
    argv: list[str],
    cwd: Path,
    timeout_s: int,
    transcript: Path,
    env: dict[str, str] | None = None,
) -> tuple[int | None, bool, str, float]:
    """Returns (exit code or None on timeout, timed_out, stderr tail, wall seconds)."""
    transcript.parent.mkdir(parents=True, exist_ok=True)
    with (
        transcript.open("wb") as out,
        tempfile.TemporaryFile() as err,
    ):
        t0 = time.monotonic()
        proc = subprocess.Popen(
            argv, cwd=cwd, env=env, stdout=out, stderr=err, stdin=subprocess.DEVNULL
        )
        timed_out = False
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
        seconds = time.monotonic() - t0
        err.seek(0)
        stderr = _tail(err.read())
    return (None if timed_out else proc.returncode), timed_out, stderr, seconds


def parse_transcript(path: Path) -> tuple[int, dict[str, Any] | None, int]:
    """Returns (event count, the final `result` event, number of tool calls)."""
    events, result, tool_calls = 0, None, 0
    if not path.exists():
        return 0, None, 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        events += 1
        if obj.get("type") == "result":
            result = obj
        elif obj.get("type") == "assistant":
            content = (obj.get("message") or {}).get("content") or []
            tool_calls += sum(
                1 for c in content if isinstance(c, dict) and c.get("type") == "tool_use"
            )
    return events, result, tool_calls


def token_summary(result: dict[str, Any] | None) -> dict[str, int]:
    keys = ("input", "output", "cache_read", "cache_creation")
    totals = dict.fromkeys(keys, 0)
    if result:
        model_usage = result.get("modelUsage") or {}
        if model_usage:
            for mu in model_usage.values():
                totals["input"] += int(mu.get("inputTokens") or 0)
                totals["output"] += int(mu.get("outputTokens") or 0)
                totals["cache_read"] += int(mu.get("cacheReadInputTokens") or 0)
                totals["cache_creation"] += int(mu.get("cacheCreationInputTokens") or 0)
        else:
            u = result.get("usage") or {}
            totals["input"] = int(u.get("input_tokens") or 0)
            totals["output"] = int(u.get("output_tokens") or 0)
            totals["cache_read"] = int(u.get("cache_read_input_tokens") or 0)
            totals["cache_creation"] = int(u.get("cache_creation_input_tokens") or 0)
    totals["total"] = sum(totals[k] for k in keys)
    return totals


def setup_checkout(ec: EvalConfig, repo: RepoConfig, run_dir: Path) -> dict[str, Any] | None:
    """Run the repo's setup command for this checkout; None when the repo has none."""
    try:
        cmd = repo.setup_for(run_dir)
    except ValueError as e:
        return {"cmd": None, "exit_code": None, "passed": False, "timed_out": False,
                "seconds": 0.0, "output_tail": str(e)}  # fmt: skip
    return run_shell(cmd, run_dir, ec.timeout_s, ec.env()) if cmd else None


# ---------------------------------------------------------------- scoring


def _norm_path(p: str) -> str:
    return p.replace("\\", "/").removeprefix("./").lower()


def qa_scores(rt: ResolvedTask, answer: str) -> dict[str, Any]:
    norm = answer.replace("\\", "/").lower()
    files = [f for f in rt.task.key.files if _norm_path(f) in norm]
    symbols = [s for s in rt.task.key.symbols if re.search(rf"(?<!\w){re.escape(s)}(?!\w)", answer)]
    return {"file_hit": bool(files), "files_mentioned": files, "symbols_mentioned": symbols}


def added_lines(patch: str) -> str:
    return "\n".join(
        ln[1:] for ln in patch.splitlines() if ln.startswith("+") and not ln.startswith("+++")
    )


def apply_hidden_tests(rt: ResolvedTask, run_dir: Path) -> list[str]:
    assert rt.fix
    applied = []
    for c in rt.hidden_tests:
        dest = run_dir / c.path
        if c.status == "D":
            dest.unlink(missing_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(_git_bytes(rt.repo.path, "show", f"{rt.fix}:{c.path}"))
        applied.append(c.path)
    return applied


# ---------------------------------------------------------------- one run


def run_task(
    ec: EvalConfig,
    rt: ResolvedTask,
    cond: str,
    repeat: int,
    *,
    runs_dir: Path = RUNS_DIR,
    mcp_dir: Path = MCP_DIR,
    version: str | None = None,
    keep: bool = False,
) -> dict[str, Any]:
    task = rt.task
    stem = run_stem(task.id, repeat)
    out_dir = runs_dir / cond
    out_dir.mkdir(parents=True, exist_ok=True)
    transcript = out_dir / f"{stem}.transcript.jsonl"
    patch_file = out_dir / f"{stem}.patch"
    mcp_config = mcp_config_path(cond, mcp_dir)
    argv = claude_argv(ec, task.prompt, mcp_config)
    record: dict[str, Any] = {
        "task": task.id,
        "type": task.type,
        "repo": rt.repo.name,
        "condition": cond,
        "repeat": repeat,
        "cutoff": rt.cutoff,
        "checkout": rt.checkout,
        "fix": rt.fix,
        "prompt_sha256": hashlib.sha256(task.prompt.encode()).hexdigest(),
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "claude_version": version or claude_version(ec),
        "settings": {
            "model": ec.model,
            "max_turns": ec.max_turns,
            "timeout_s": ec.timeout_s,
            "argv": ["<prompt>" if a == task.prompt else a for a in argv],
        },
        "status": "error",
        "transcript_file": transcript.name,
        "patch_file": patch_file.name,
    }
    root = work_dir(ec)
    run_dir = root / "runs" / cond / stem
    try:
        snapshot = ensure_snapshot(rt.repo.path, rt.checkout, root)
        prepare_run_dir(snapshot, run_dir)
        verify_history(run_dir, rt.repo.path, rt.checkout, [rt.fix] if rt.fix else [])
        setup = setup_checkout(ec, rt.repo, run_dir)
        if setup is not None:
            record["setup"] = setup
            if not setup["passed"]:
                record["status"] = "setup_failed"
                return _save(record, out_dir / f"{stem}.json")
        base_tree = _tree_of_worktree(run_dir)

        env = ec.env()
        rc, timed_out, stderr, seconds = run_claude(argv, run_dir, ec.timeout_s, transcript, env)
        events, result, tool_calls = parse_transcript(transcript)
        record["wall_seconds"] = round(seconds, 2)
        answer = (result or {}).get("result") or ""
        record["answer"] = answer
        record["claude"] = {
            "exit_code": rc,
            "timed_out": timed_out,
            "stderr_tail": stderr,
            "events": events,
            "tool_calls": tool_calls,
            "subtype": (result or {}).get("subtype"),
            "is_error": (result or {}).get("is_error"),
            "num_turns": (result or {}).get("num_turns"),
            "duration_ms": (result or {}).get("duration_ms"),
            "duration_api_ms": (result or {}).get("duration_api_ms"),
            "total_cost_usd": (result or {}).get("total_cost_usd"),
            "models": sorted(((result or {}).get("modelUsage") or {}).keys()),
            "permission_denials": len((result or {}).get("permission_denials") or []),
            "tokens": token_summary(result),
        }
        if timed_out:
            record["status"] = "timeout"
        elif result is None or result.get("is_error"):
            record["status"] = "agent_error"
        else:
            record["status"] = "ok"

        final_tree = _tree_of_worktree(run_dir)
        patch = _git_bytes(run_dir, "diff", "--binary", base_tree, final_tree)
        patch_file.write_bytes(patch)
        record["patch_bytes"] = len(patch)

        # Scoring always runs, whatever the status: a timed-out fix still counts as an attempt.
        if task.type == "bugfix":
            record["hidden_tests"] = apply_hidden_tests(rt, run_dir)
            assert task.check.cmd
            record["check"] = run_shell(task.check.cmd, run_dir, task.check.timeout_s, env)
            record["passed"] = record["check"]["passed"]
        elif task.type == "qa":
            record["qa"] = qa_scores(rt, answer)
        else:
            if rt.fix:
                record["hidden_tests"] = apply_hidden_tests(rt, run_dir)
            assert task.check.cmd
            record["check"] = run_shell(task.check.cmd, run_dir, task.check.timeout_s, env)
            regex = task.helper_regex()
            used = bool(regex and regex.search(added_lines(patch.decode("utf-8", "replace"))))
            record["convention"] = {"tests_passed": record["check"]["passed"], "helper_used": used}
            record["passed"] = record["check"]["passed"] and used
    except (RunSetupError, mining.GitError, OSError) as e:
        record["status"] = "error"
        record["error"] = f"{type(e).__name__}: {e}"
    finally:
        if not keep:
            _rmtree(run_dir)
    return _save(record, out_dir / f"{stem}.json")


def _save(record: dict[str, Any], path: Path) -> dict[str, Any]:
    record["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return record


def load_records(runs_dir: Path = RUNS_DIR) -> list[dict[str, Any]]:
    records = []
    if not runs_dir.exists():
        return records
    for path in sorted(runs_dir.glob("*/*.json")):
        try:
            records.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return records
