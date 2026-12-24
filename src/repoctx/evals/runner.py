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
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from repoctx.config import EvalConfig, RepoConfig
from repoctx.evals import agent_hook, mining
from repoctx.evals.tasks import ResolvedTask

MCP_DIR = Path("eval/mcp")
RUNS_DIR = Path("eval/runs")
OUTPUT_TAIL_CHARS = 4000
INTERRUPTED = "interrupted"  # not a real attempt: never saved, so the run is retried
_MCP_OK = {"connected", "pending"}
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
    mcp_servers(path)  # must be valid JSON
    return path


def mcp_servers(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))["mcpServers"]


def prompt_note(cond: str, mcp_dir: Path = MCP_DIR) -> str:
    """What a condition adds to every task's prompt (`<cond>.prompt.txt`), or nothing."""
    path = mcp_dir / f"{cond}.prompt.txt"
    return path.read_text(encoding="utf-8").strip() if path.exists() else ""


def fill_mcp_config(template: Path, out: Path, values: dict[str, str]) -> Path:
    """Replaces `{name}` in the strings of a config; returns `template` if there is none."""

    def fill(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: fill(v) for k, v in x.items()}
        if isinstance(x, list):
            return [fill(v) for v in x]
        return x.format(**values) if isinstance(x, str) else x

    raw = json.loads(template.read_text(encoding="utf-8"))
    try:
        filled = fill(raw)
    except KeyError as e:
        raise RunSetupError(f"{template}: unknown placeholder {e}") from None
    if filled == raw:
        return template
    out.write_text(json.dumps(filled, indent=2) + "\n", encoding="utf-8")
    return out


def checkout_dir(ec: EvalConfig, repo: RepoConfig, *parts: str) -> Path:
    """Where a checkout goes: its own folder, or with `one_run_dir` the repo's only one."""
    return work_dir(ec).joinpath(*(("one", repo.name) if ec.one_run_dir else parts))


def run_stem(task_id: str, repeat: int) -> str:
    return f"{task_id}.r{repeat}"


def record_path(runs_dir: Path, cond: str, task_id: str, repeat: int) -> Path:
    return runs_dir / cond / f"{run_stem(task_id, repeat)}.json"


# ---------------------------------------------------------------- filesystem / git helpers


def _rmtree(path: Path, wait_s: float = 10) -> None:
    deadline = time.monotonic() + wait_s

    def onexc(func: Any, p: str, _exc: BaseException) -> None:
        os.chmod(p, stat.S_IWRITE)  # git object files are read-only on Windows
        while True:
            try:
                return func(p)
            except PermissionError:  # a process that is just ending may still hold the file
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.25)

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


def ensure_snapshot(src: Path, sha: str, root: Path, base: str | None = None) -> Path:
    """A clone of `src` whose only history is `sha` and its ancestors. Built once, then reused.

    With `base`, an ancestor of `sha`, it borrows the objects of that commit's snapshot instead of
    copying them, so many snapshots of a big repo fit on the disk. Later commits stay invisible.
    """
    dest = root / "snapshots" / f"{src.name}-{sha[:12]}"
    marker = dest / ".git" / _SNAPSHOT_MARKER
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == sha:
        return dest
    _rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    borrow = (
        ["--reference", str(ensure_snapshot(src, base, root))] if base not in (None, sha) else []
    )
    g = mining._git
    g(
        dest.parent,
        "clone",
        "-q",
        "--no-local",
        "--no-tags",
        "--no-checkout",
        *borrow,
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
    """Tree id of the working tree (tracked + untracked, minus ignored). Leaves the index clean.
    Serena's own folder is left out, because it isn't the agent's work."""
    mining._git(run_dir, "add", "-A", "--", ".", ":(exclude).serena")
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
    cmd: str, cwd: Path, timeout_s: int, env: dict[str, str] | None = None, tail: bool = True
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
        "output_tail": _tail(out or b"") if tail else (out or b"").decode("utf-8", "replace"),
    }


def write_agent_settings(ec: EvalConfig, cond: str, path: Path, state: Path) -> Path | None:
    """Claude Code settings that run `agent_hook.py` for this run; None if nothing needs it."""
    if not ec.countdown and cond not in ec.no_search:
        return None
    args = ["-I", str(Path(agent_hook.__file__).resolve()), "--limit", str(ec.max_turns)]
    args += ["--state", str(state)]
    args += ["--countdown"] if ec.countdown else []
    args += ["--no-search"] if cond in ec.no_search else []
    hook = {"type": "command", "command": sys.executable, "args": args, "timeout": 30}
    hooks: dict[str, Any] = {"PreToolUse": [{"matcher": "*", "hooks": [hook]}]}
    if ec.countdown:
        hooks["PostToolBatch"] = [{"hooks": [hook]}]
    state.unlink(missing_ok=True)
    path.write_text(json.dumps({"hooks": hooks}, indent=2), encoding="utf-8")
    return path


def claude_argv(
    ec: EvalConfig, prompt: str, mcp_config: Path, cond: str = "", settings: Path | None = None
) -> list[str]:
    # Without a permission prompt to answer, every tool that may be used has to be allowed here.
    allowed = [*ec.allowed_tools, *(f"mcp__{name}" for name in mcp_servers(mcp_config))]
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
    if ec.effort:
        argv += ["--effort", ec.effort]
    if ec.setting_sources:
        argv += ["--setting-sources", ec.setting_sources]
    if allowed:
        argv += ["--allowedTools", ",".join(allowed)]
    if settings:
        argv += ["--settings", str(settings.resolve())]
    disallowed = [*ec.disallowed_tools]
    if ec.countdown:
        disallowed += ["Agent", "Task"]
    if cond in ec.no_search:
        disallowed += agent_hook.SEARCH_TOOLS
    if disallowed:
        argv += ["--disallowedTools", ",".join(disallowed)]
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
    """Returns (event count, the final `result` event, number of tool calls).

    If a command was still running in the background when the agent stopped, Claude Code continues
    when it ends and reports a second result. Its tokens, cost and API time include the first one,
    but its turns and total time don't, so those are added up here.
    """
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
            for key in ("num_turns", "duration_ms"):
                if result is not None and result.get(key) is not None:
                    obj[key] = (obj.get(key) or 0) + result[key]
            result = obj
        elif obj.get("type") == "assistant":
            content = (obj.get("message") or {}).get("content") or []
            tool_calls += sum(
                1 for c in content if isinstance(c, dict) and c.get("type") == "tool_use"
            )
    return events, result, tool_calls


def interruption(path: Path, result: dict[str, Any] | None, timed_out: bool) -> str | None:
    """Why the agent never got a fair attempt (usage limit, sign-in, API or network error, crash),
    or None. Hitting the turn limit or the timeout is the agent's own result, not an interruption.
    """
    if timed_out or (result is not None and not result.get("is_error")):
        return None
    if result is not None and result.get("subtype") == "error_max_turns":
        return None
    reason = "Claude Code ended without a result"
    if result is not None:
        reason = str(result.get("result") or result.get("errors") or result.get("subtype"))[:300]
        if result.get("api_error_status"):
            reason += f" (API status {result['api_error_status']})"
    for info in rate_limits(path):
        if info.get("status") == "rejected" and info.get("resetsAt"):
            resets = datetime.fromtimestamp(info["resetsAt"]).astimezone()
            return f"{reason} [limit resets {resets:%Y-%m-%d %H:%M}]"
    return reason


def mcp_status(path: Path) -> dict[str, str]:
    """How each MCP server was doing when the session started, such as `connected` or `failed`."""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if '"init"' in line:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "system" and obj.get("subtype") == "init":
                return {s["name"]: s["status"] for s in obj.get("mcp_servers") or []}
    return {}


def mcp_waits(path: Path) -> list[dict[str, Any]]:
    """Each finished call of an MCP tool: when it began, in seconds after the agent's first
    message, and how long the agent waited for the answer."""
    first: datetime | None = None
    begun: dict[str, tuple[str, datetime]] = {}
    waits = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            obj = json.loads(line)
            at = datetime.fromisoformat(obj["timestamp"])
            content = obj["message"]["content"]
        except (ValueError, KeyError, TypeError):  # not a message, or cut off
            continue
        first = first or at
        for c in content if isinstance(content, list) else []:
            if c.get("type") == "tool_use" and c["name"].startswith("mcp__"):
                begun[c["id"]] = (c["name"], at)
            elif c.get("type") == "tool_result" and c.get("tool_use_id") in begun:
                name, start = begun.pop(c["tool_use_id"])
                waits.append(
                    {
                        "tool": name,
                        "at": round((start - first).total_seconds(), 2),
                        "seconds": round((at - start).total_seconds(), 2),
                    }
                )
    return waits


def rate_limits(path: Path) -> list[dict[str, Any]]:
    """The `rate_limit_event` infos in a transcript, latest first."""
    infos = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if '"rate_limit_event"' in line:
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if obj.get("type") == "rate_limit_event":
                infos.append(obj.get("rate_limit_info") or {})
    return infos[::-1]


def is_done(path: Path) -> bool:
    """Whether a run has a record of a real attempt. Broken setups and runner errors are retried."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return record.get("status") not in ("error", "setup_failed", INTERRUPTED)


def other_settings(path: Path, ec: EvalConfig, note: str = "") -> str | None:
    """How a saved run's model, effort or prompt note differs from the current ones, if it does."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    s = record.get("settings") or {}
    if (s.get("model"), s.get("effort")) != (ec.model, ec.effort):
        return f"{s.get('model')} at {s.get('effort')} effort, not {ec.model} at {ec.effort} effort"
    limits = (ec.max_turns, ec.countdown, record.get("condition") in ec.no_search)
    if (s.get("max_turns"), s.get("countdown", False), s.get("no_search", False)) != limits:
        return "other limits (`max_turns`, `countdown` or `no_search`)"
    if (record.get("prompt_note") or "") != note:
        return "another prompt note"
    return None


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


_GO_RESULT_RE = re.compile(r"^\s*--- (PASS|FAIL|SKIP): (\S+)", re.M)


def run_check(rt: ResolvedTask, run_dir: Path, env: dict[str, str]) -> dict[str, Any]:
    """The task's check command; with `must_pass`, the named tests decide whether it passed."""
    check = rt.task.check
    assert check.cmd
    result = run_shell(check.cmd, run_dir, check.timeout_s, env, tail=not check.must_pass)
    if check.must_pass:
        output = result["output_tail"]
        states: dict[str, set[str]] = {}
        for state, name in _GO_RESULT_RE.findall(output):
            states.setdefault(name, set()).add(state)
        result["not_passed"] = [t for t in check.must_pass if states.get(t) != {"PASS"}]
        result["passed"] = not result["not_passed"]
        result["output_tail"] = _tail(output)
    return result


def setup_checkout(ec: EvalConfig, repo: RepoConfig, run_dir: Path) -> dict[str, Any] | None:
    """Run the repo's setup command for this checkout; None when the repo has none."""
    try:
        cmd = repo.setup_for(run_dir)
    except ValueError as e:
        return {"cmd": None, "exit_code": None, "passed": False, "timed_out": False,
                "seconds": 0.0, "output_tail": str(e)}  # fmt: skip
    return run_shell(cmd, run_dir, ec.timeout_s, ec.env()) if cmd else None


# ---------------------------------------------------------------- scoring


def _git_bash(path: str | None = None) -> Path | None:
    """The bash of Git for Windows on this PATH (a plain `which bash` can find WSL's)."""
    git = shutil.which("git", path=path)
    for parent in Path(git).parents if git else ():
        if (bash := parent / "bin" / "bash.exe").exists():
            return bash
    return None


def agent_env(ec: EvalConfig, run_dir: Path) -> dict[str, str]:
    """The agent's environment: `ec.env()`, set up so the project's own test tools work."""
    env = ec.env()
    venv = run_dir / ".venv"
    scripts = venv / ("Scripts" if os.name == "nt" else "bin")
    if scripts.is_dir():  # as if activated: `python -m pytest` finds the project's packages
        env["VIRTUAL_ENV"] = str(venv)
        env["PATH"] = os.pathsep.join([str(scripts), env.get("PATH", "")])
    # npx may only run what the project installed: no downloads, also not from earlier ones.
    env["NPM_CONFIG_YES"] = "false"
    env["NPM_CONFIG_CACHE"] = str(work_dir(ec) / "npm-cache")
    if os.name == "nt" and (bash := _git_bash(env.get("PATH"))):
        env["NPM_CONFIG_SCRIPT_SHELL"] = str(bash)  # with cmd.exe, npx can't start pnpm's binaries
        # Bash puts its own Git first, so a newer Git in `path_prepend` needs its bash as well.
        env["CLAUDE_CODE_GIT_BASH_PATH"] = str(bash)
    return env


def _norm_path(p: str) -> str:
    return p.replace("\\", "/").removeprefix("./").lower()


def _names_file(answer: str, path: str) -> bool:
    """Whether a normalized answer names this repo-relative path as a whole path.

    A file in the repo root must not be preceded by a directory: `cmd/task/task.go` and
    `errors_task.go` are not `task.go`.
    """
    p = _norm_path(path)
    before = r"(?<![\w.-])" if "/" in p else r"(?<![\w./-])(?:\./)?"
    return re.search(rf"{before}{re.escape(p)}(?!\w)", answer) is not None


def qa_scores(rt: ResolvedTask, answer: str, run_dir: Path) -> dict[str, Any]:
    norm = answer.replace("\\", "/").lower()
    # Absolute paths into the checkout count as repo-relative ones, also as Git Bash writes them.
    root = run_dir.as_posix().lower().rstrip("/") + "/"
    for prefix in (root, re.sub(r"^([a-z]):/", r"/\1/", root)):
        norm = norm.replace(prefix, "")
    files = [f for f in rt.task.key.files if _names_file(norm, f)]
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
    mcp_values: dict[str, str] | None = None,
    version: str | None = None,
    keep: bool = False,
) -> dict[str, Any]:
    task = rt.task
    stem = run_stem(task.id, repeat)
    out_dir = runs_dir / cond
    out_dir.mkdir(parents=True, exist_ok=True)
    transcript = out_dir / f"{stem}.transcript.jsonl"
    patch_file = out_dir / f"{stem}.patch"
    root = work_dir(ec)
    run_dir = checkout_dir(ec, rt.repo, "runs", cond, stem)
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    # The filled-in config is next to the checkout, so the agent's own files are the same for all.
    mcp_config = fill_mcp_config(
        mcp_config_path(cond, mcp_dir),
        run_dir.with_name(f"{stem}.mcp.json"),
        {
            "repo": rt.repo.name,
            "cutoff": rt.cutoff,
            "checkout": rt.checkout,
            **(mcp_values or {}),
        },
    )
    note = prompt_note(cond, mcp_dir)
    prompt = f"{task.prompt.rstrip()}\n\n{note}" if note else task.prompt
    state = run_dir.with_name(f"{stem}.rounds.txt")
    settings = write_agent_settings(ec, cond, run_dir.with_name(f"{stem}.settings.json"), state)
    argv = claude_argv(ec, prompt, mcp_config, cond, settings)
    record: dict[str, Any] = {
        "task": task.id,
        "type": task.type,
        "repo": rt.repo.name,
        "condition": cond,
        "repeat": repeat,
        "cutoff": rt.cutoff,
        "checkout": rt.checkout,
        "fix": rt.fix,
        "prompt_sha256": hashlib.sha256(task.prompt.encode()).hexdigest(),  # without the note
        "prompt_note": note,
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "claude_version": version or claude_version(ec),
        "settings": {
            "model": ec.model,
            "effort": ec.effort,
            "max_turns": ec.max_turns,
            "countdown": ec.countdown,
            "no_search": cond in ec.no_search,
            "timeout_s": ec.timeout_s,
            "argv": ["<prompt>" if a == prompt else a for a in argv],
        },
        "status": "error",
        "transcript_file": transcript.name,
        "patch_file": patch_file.name,
    }
    try:
        snapshot = ensure_snapshot(rt.repo.path, rt.checkout, root, base=rt.cutoff)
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
        rc, timed_out, stderr, seconds = run_claude(
            argv, run_dir, ec.timeout_s, transcript, agent_env(ec, run_dir)
        )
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
            "mcp_servers": (servers := mcp_status(transcript)),
            "mcp_waits": mcp_waits(transcript),
        }
        if settings:
            record["claude"]["hook"] = agent_hook.load_state(state)
        reason = interruption(transcript, result, timed_out)
        # A run without the condition's tools would count as that condition, but measure another.
        # "pending" is fine: the tools arrive once a slow server is ready.
        missing = [s for s in mcp_servers(mcp_config) if servers.get(s) not in _MCP_OK]
        if reason or missing:
            reason = reason or f"MCP server not available: {', '.join(missing)}"
            record["status"] = INTERRUPTED
            record["error"] = reason
            return record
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
            record["check"] = run_check(rt, run_dir, env)
            record["passed"] = record["check"]["passed"]
        elif task.type == "qa":
            record["qa"] = qa_scores(rt, answer, run_dir)
        else:
            if rt.fix:
                record["hidden_tests"] = apply_hidden_tests(rt, run_dir)
            record["check"] = run_check(rt, run_dir, env)
            regex = task.helper_regex()
            used = bool(regex and regex.search(added_lines(patch.decode("utf-8", "replace"))))
            record["convention"] = {"tests_passed": record["check"]["passed"], "helper_used": used}
            record["passed"] = record["check"]["passed"] and used
    except (RunSetupError, mining.GitError, OSError) as e:
        record["status"] = "error"
        record["error"] = f"{type(e).__name__}: {e}"
    finally:
        if not keep:
            try:
                _rmtree(run_dir)
            except OSError as e:  # never lose a finished run over a leftover folder
                record["cleanup_error"] = f"{type(e).__name__}: {e}"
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
