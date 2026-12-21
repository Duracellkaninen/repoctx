import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from typer.testing import CliRunner

from repoctx.cli import app
from repoctx.config import load_repos
from repoctx.evals import grading, report, runner
from repoctx.evals.tasks import Task, TaskFileError, load_tasks, resolve_task, validate_all
from repoctx.privacy import AGENTS, PrivacyError, RepoRegistry

from .conftest import PROJECT_ROOT
from .gitrepo import Repo

FAKE_CLAUDE = Path(__file__).with_name("fake_claude.py")
PY = sys.executable
TEST_ADD = 'import sys\nsys.path.insert(0, ".")\nfrom calc import add\nassert add(2, 3) == 5\n'
cli = CliRunner()


def write_tasks(tasks: list[dict], name: str = "tasks.yaml") -> None:
    d = Path("eval/tasks")
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text(yaml.safe_dump({"tasks": tasks}, sort_keys=False), encoding="utf-8")


def write_config(tmp_path: Path, **overrides) -> None:
    ev = {"claude_cmd": [PY, str(FAKE_CLAUDE)], "work_dir": str(tmp_path / "work"), **overrides}
    Path("config.yaml").write_text(yaml.safe_dump({"eval": ev}), encoding="utf-8")


@pytest.fixture
def proj(tmp_path):
    repo = Repo(tmp_path / "calcrepo")
    c0 = repo.commit(
        "initial",
        {
            "calc.py": "def add(a, b):\n    return a - b\n",
            "helpers.py": "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n",
            "README.md": "calc\n",
        },
    )
    c1 = repo.commit("docs: more", {"README.md": "calc\nmore\n"})
    fix = repo.commit(
        "fix: add adds (#7)",
        {"calc.py": "def add(a, b):\n    return a + b\n", "tests/test_add.py": TEST_ADD},
    )
    later = repo.commit("feat: later work", {"later.py": "x = 1\n"})
    Path("repos.yaml").write_text(
        yaml.safe_dump(
            {
                "repos": [
                    {
                        "name": "calc",
                        "path": repo.path.as_posix(),
                        "privacy": "shareable",
                        "eval_cutoff": c0,
                    },
                    {"name": "hidden", "path": "/nowhere", "privacy": "private", "eval_cutoff": c0},
                ]
            }
        ),
        encoding="utf-8",
    )
    write_config(tmp_path)
    Path("eval/mcp").mkdir(parents=True)
    Path("eval/mcp/A.json").write_text('{"mcpServers": {}}', encoding="utf-8")
    tasks = [
        {
            "id": "calc-bf-01",
            "type": "bugfix",
            "repo": "calc",
            "prompt": "BUG: add(2, 3) returns -1.",
            "setup": {"apply_tests_from": fix},
            "check": {"cmd": f'"{PY}" tests/test_add.py'},
        },
        {
            "id": "calc-qa-01",
            "type": "qa",
            "repo": "calc",
            "prompt": "QUESTION: where is addition implemented?",
            "key": {"files": ["calc.py"], "symbols": ["add"], "answer": "In calc.add."},
        },
        {
            "id": "calc-conv-01",
            "type": "convention",
            "repo": "calc",
            "prompt": "FEATURE: add bounded(x) that limits x to 0..10.",
            "key": {"helper": "clamp"},
            "check": {"cmd": f'"{PY}" -c "import calc; assert calc.bounded(50) == 10"'},
        },
    ]
    write_tasks(tasks)
    return SimpleNamespace(repo=repo, c0=c0, c1=c1, fix=fix, later=later, tasks=tasks, tmp=tmp_path)


def registry() -> RepoRegistry:
    return RepoRegistry(load_repos().repos, AGENTS)


def task(**kw) -> Task:
    return Task.model_validate(kw)


# ---------------------------------------------------------------- task files


def test_task_type_rules():
    base = {"id": "t1", "repo": "calc", "prompt": "p"}
    with pytest.raises(ValueError, match="apply_tests_from"):
        task(**base, type="bugfix", check={"cmd": "x"})
    with pytest.raises(ValueError, match="check.cmd"):
        task(**base, type="bugfix", setup={"apply_tests_from": "abc"})
    with pytest.raises(ValueError, match="key.answer"):
        task(**base, type="qa", key={"files": ["a"]})
    with pytest.raises(ValueError, match="files and/or"):
        task(**base, type="qa", key={"answer": "x"})
    with pytest.raises(ValueError, match="key.helper"):
        task(**base, type="convention", check={"cmd": "x"})
    with pytest.raises(ValueError, match="regex"):
        task(
            **base,
            type="convention",
            check={"cmd": "x"},
            key={"helper": "h", "helper_pattern": "("},
        )
    with pytest.raises(ValueError):
        task(**{**base, "id": "Bad ID"}, type="qa", key={"files": ["a"], "answer": "x"})


def test_templates_are_valid_and_skipped():
    templates = sorted((PROJECT_ROOT / "eval/tasks/_templates").glob("*.yaml"))
    assert {p.stem for p in templates} == {"bugfix", "qa", "convention"}
    for p in templates:
        Task.model_validate(yaml.safe_load(p.read_text(encoding="utf-8")))
    loaded = load_tasks(PROJECT_ROOT / "eval/tasks")
    assert all("_templates" not in str(t.source) for t in loaded)


def test_load_tasks_single_and_multi_files_and_duplicates(proj):
    one = {"id": "calc-qa-02", "type": "qa", "repo": "calc", "prompt": "q",
           "key": {"files": ["calc.py"], "answer": "a"}}  # fmt: skip
    Path("eval/tasks/single.yaml").write_text(yaml.safe_dump(one), encoding="utf-8")
    assert {t.id for t in load_tasks(Path("eval/tasks"))} == {
        "calc-bf-01", "calc-qa-01", "calc-conv-01", "calc-qa-02"
    }  # fmt: skip
    Path("eval/tasks/dup.yaml").write_text(yaml.safe_dump(one), encoding="utf-8")
    Path("eval/tasks/broken.yaml").write_text("tasks: [{id: x, type: qa}]", encoding="utf-8")
    with pytest.raises(TaskFileError) as e:
        load_tasks(Path("eval/tasks"))
    text = str(e.value)
    assert "duplicate task id 'calc-qa-02'" in text
    assert "broken.yaml" in text


def test_resolve_valid_tasks(proj):
    rep = validate_all(load_tasks(Path("eval/tasks")), registry())
    assert rep.problems == []
    bf = next(r for r in rep.resolved if r.id == "calc-bf-01")
    assert (bf.cutoff, bf.checkout, bf.fix) == (proj.c0, proj.c1, proj.fix)
    assert [c.path for c in bf.hidden_tests] == ["tests/test_add.py"]
    qa = next(r for r in rep.resolved if r.id == "calc-qa-01")
    assert qa.checkout == proj.c0 and qa.fix is None


def test_resolve_leakage_rules(proj):
    reg = registry()
    base = {"repo": "calc", "prompt": "p", "check": {"cmd": "x"}}
    with pytest.raises(ValueError, match="not after the cutoff"):
        resolve_task(task(id="a", type="bugfix", setup={"apply_tests_from": proj.c0}, **base), reg)
    with pytest.raises(ValueError, match="changes no test files"):
        resolve_task(task(id="b", type="bugfix", setup={"apply_tests_from": proj.c1}, **base), reg)
    qa = {"repo": "calc", "prompt": "p", "key": {"files": ["calc.py"], "answer": "a"}}
    with pytest.raises(ValueError, match="code at the cutoff"):
        resolve_task(task(id="c", type="qa", setup={"checkout": proj.c1}, **qa), reg)
    with pytest.raises(ValueError, match="differs from"):
        resolve_task(task(id="d", type="qa", cutoff=proj.c1, **qa), reg)
    with pytest.raises(PrivacyError):
        resolve_task(task(id="e", type="qa", **{**qa, "repo": "hidden"}), reg)
    with pytest.raises(ValueError, match="not a commit"):
        resolve_task(task(id="f", type="bugfix", setup={"apply_tests_from": "nope"}, **base), reg)
    hinted = task(id="g", type="bugfix", setup={"apply_tests_from": proj.fix},
                  **{**base, "prompt": f"see calc.py, fixed in {proj.fix[:8]}"})  # fmt: skip
    warnings = resolve_task(hinted, reg).warnings
    assert any("calc.py" in w for w in warnings)
    assert any("SHA" in w for w in warnings)


def test_cli_validate(proj):
    result = cli.invoke(app, ["eval", "validate"])
    assert result.exit_code == 0, result.output
    assert "3 tasks OK" in result.output
    assert "1/15" in result.output and "1/25" in result.output and "1/10" in result.output
    write_tasks([{**proj.tasks[1], "id": "calc-qa-09", "repo": "hidden"}], "extra.yaml")
    bad = cli.invoke(app, ["eval", "validate"])
    assert bad.exit_code == 1
    assert "not available" in bad.output


# ---------------------------------------------------------------- snapshots and runs


def test_snapshot_cuts_history(proj):
    snap = runner.ensure_snapshot(proj.repo.path, proj.c1, proj.tmp / "work")
    assert not runner._has_object(snap, proj.fix)
    assert not runner._has_object(snap, proj.later)
    assert runner._has_object(snap, proj.c0)
    runner.verify_history(snap, proj.repo.path, proj.c1, [proj.fix])
    assert runner.ensure_snapshot(proj.repo.path, proj.c1, proj.tmp / "work") == snap  # reused
    with pytest.raises(runner.RunSetupError):
        runner.verify_history(proj.repo.path, proj.repo.path, proj.later, [proj.fix])


def test_eval_run_end_to_end(proj, monkeypatch):
    log = proj.tmp / "claude.log"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    result = cli.invoke(app, ["eval", "run", "--cond", "A"])
    assert result.exit_code == 0, result.output
    assert "Claude Code 9.9.9 (Fake Code)" in result.output
    recs = {r["task"]: r for r in runner.load_records()}

    bf = recs["calc-bf-01"]
    assert bf["status"] == "ok", bf
    assert bf["passed"] is True
    assert bf["hidden_tests"] == ["tests/test_add.py"]
    assert (bf["checkout"], bf["fix"], bf["cutoff"]) == (proj.c1, proj.fix, proj.c0)
    assert bf["claude"]["tokens"]["total"] == 1350
    assert bf["claude"]["models"] == ["claude-opus-5-5"]
    assert bf["claude"]["tool_calls"] == 1
    assert bf["claude"]["num_turns"] == 3
    argv = bf["settings"]["argv"]
    assert "<prompt>" in argv
    assert "--strict-mcp-config" in argv
    assert argv[argv.index("--max-turns") + 1] == "50"
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5"
    assert "WebFetch" in argv[argv.index("--disallowedTools") + 1]
    assert "a + b" in Path("eval/runs/A/calc-bf-01.r1.patch").read_text(encoding="utf-8")
    assert Path("eval/runs/A/calc-bf-01.r1.transcript.jsonl").exists()

    qa = recs["calc-qa-01"]
    assert qa["qa"] == {
        "file_hit": True,
        "files_mentioned": ["calc.py"],
        "symbols_mentioned": ["add"],
    }
    conv = recs["calc-conv-01"]
    assert conv["convention"] == {"tests_passed": True, "helper_used": True}
    assert conv["passed"] is True

    # The agent ran in a throwaway checkout, which is gone now.
    cwd = Path(json.loads(log.read_text(encoding="utf-8"))["cwd"])
    assert (proj.tmp / "work") in cwd.parents
    assert not cwd.exists()

    again = cli.invoke(app, ["eval", "run", "--cond", "A"])
    assert "3 already done, 0 to run" in again.output


def test_eval_run_failing_fix_and_kept_checkout(proj, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "noop")
    result = cli.invoke(app, ["eval", "run", "--cond", "A", "--task", "calc-bf-01", "--keep"])
    assert result.exit_code == 0, result.output
    assert "FAIL" in result.output
    [rec] = runner.load_records()
    assert rec["passed"] is False
    assert rec["check"]["exit_code"] != 0
    run_dir = proj.tmp / "work" / "runs" / "A" / "calc-bf-01.r1"
    assert run_dir.exists()
    assert not runner._has_object(run_dir, proj.fix)
    log = subprocess.run(
        ["git", "-C", str(run_dir), "log", "--all", "--format=%s"], capture_output=True, text=True
    ).stdout
    assert "fix: add adds" not in log and "later work" not in log
    runner._rmtree(run_dir)


def test_eval_run_timeout(proj, monkeypatch):
    write_config(proj.tmp, timeout_s=3)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "sleep")
    result = cli.invoke(app, ["eval", "run", "--cond", "A", "--task", "calc-qa-01"])
    assert result.exit_code == 0, result.output
    [rec] = runner.load_records()
    assert rec["status"] == "timeout"
    assert rec["claude"]["timed_out"] is True


def test_eval_run_dry_run_and_errors(proj):
    dry = cli.invoke(app, ["eval", "run", "--cond", "A", "--dry-run", "--type", "qa"])
    assert dry.exit_code == 0, dry.output
    assert "calc-qa-01 r1" in dry.output
    assert "--strict-mcp-config" in dry.output
    assert not Path("eval/runs").exists()
    assert cli.invoke(app, ["eval", "run", "--cond", "Z"]).exit_code == 1
    assert cli.invoke(app, ["eval", "run", "--cond", "A", "--task", "nope"]).exit_code == 1


# ---------------------------------------------------------------- grading and report


def _qa_record(cond: str, answer: str, task_id: str = "calc-qa-01") -> dict:
    return {"task": task_id, "type": "qa", "repo": "calc", "condition": cond, "repeat": 1,
            "answer": answer, "status": "ok", "qa": {"file_hit": True}}  # fmt: skip


def test_grading_store_and_blind_order(tmp_path):
    recs = [_qa_record(c, f"answer {c}") for c in "ABCD"]
    path = tmp_path / "grades.jsonl"
    order = grading.to_grade(recs, {}, seed="s1")
    assert len(order) == 4
    assert order == grading.to_grade(recs, {}, seed="s1")  # stable for a seed
    grading.save_grade(recs[0], 1.0, path)
    grades = grading.load_grades(path)
    assert grading.grade_for(recs[0], grades) == 1.0
    assert len(grading.to_grade(recs, grades)) == 3
    changed = {**recs[0], "answer": "a redone run"}
    assert grading.grade_for(changed, grades) is None  # grade tied to the answer text
    with pytest.raises(ValueError):
        grading.save_grade(recs[1], 0.7, path)
    assert [grading.parse_score(s) for s in ("0", ".5", "1", "s", "q", "2", "x")] == [
        0.0, 0.5, 1.0, "s", "q", None, None
    ]  # fmt: skip


def test_cli_grade_and_report(proj):
    assert cli.invoke(app, ["eval", "run", "--cond", "A"]).exit_code == 0
    graded = cli.invoke(app, ["eval", "grade"], input="maybe\n0.5\n")
    assert graded.exit_code == 0, graded.output
    assert "QUESTION (calc)" in graded.output
    assert "Please type" in graded.output
    assert "Graded 1; 0 left." in graded.output
    assert " A " not in graded.output.split("QUESTION")[1]  # condition not shown

    out = cli.invoke(app, ["eval", "report"])
    assert out.exit_code == 0, out.output
    text = Path("eval/REPORT.md").read_text(encoding="utf-8")
    assert "| A | 3 | 100% (1/1) | 50% (0.5/1 graded) | 100% (1/1) | 100% (1/1) |" in text
    assert "9.9.9 (Fake Code)" in text and "claude-opus-5-5" in text

    Path("eval/REPORT.md").write_text(
        text.replace(report.NOTES_END, "My note.\n" + report.NOTES_END), encoding="utf-8"
    )
    cli.invoke(app, ["eval", "report"])
    assert "My note." in Path("eval/REPORT.md").read_text(encoding="utf-8")


def test_report_without_runs(tmp_path):
    text = report.render([], {}, "")
    assert "No runs yet" in text
    assert report.NOTES_START in text


# ---------------------------------------------------------------- setup steps, PATH, preflight


def test_setup_steps_pick_by_file(tmp_path):
    from repoctx.config import RepoConfig

    steps = [{"when": "pnpm-lock.yaml", "cmd": "pnpm i"}, {"when": "bun.lock", "cmd": "bun i"}]
    repo = RepoConfig.model_validate(
        {"name": "r", "path": str(tmp_path), "privacy": "shareable", "setup_cmd": steps}
    )
    with pytest.raises(ValueError, match="pnpm-lock.yaml, bun.lock"):
        repo.setup_for(tmp_path)
    (tmp_path / "bun.lock").write_text("", encoding="utf-8")
    assert repo.setup_for(tmp_path) == "bun i"
    (tmp_path / "pnpm-lock.yaml").write_text("", encoding="utf-8")
    assert repo.setup_for(tmp_path) == "pnpm i"
    plain = RepoConfig.model_validate({"name": "p", "path": "x", "privacy": "shareable"})
    assert plain.setup_for(tmp_path) is None


def test_eval_env_prepends_path(monkeypatch, tmp_path):
    import os

    from repoctx.config import EvalConfig

    monkeypatch.setenv("PATH", "orig")
    monkeypatch.setenv("TOOLS", str(tmp_path))
    env = EvalConfig(path_prepend=["$TOOLS/node", "~/bin"]).env()
    first, second, rest = env["PATH"].split(os.pathsep)
    assert Path(first) == tmp_path / "node"
    assert Path(second) == Path.home() / "bin"
    assert rest == "orig"
    assert EvalConfig().env()["PATH"] == "orig"


def _set_setup(proj, setup):
    data = yaml.safe_load(Path("repos.yaml").read_text(encoding="utf-8"))
    data["repos"][0]["setup_cmd"] = setup
    Path("repos.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")


def test_preflight_verdicts(proj):
    from repoctx.evals import preflight

    never = f'"{PY}" -c "pass"'
    always_fail = f'"{PY}" -c "import sys; sys.exit(1)"'
    extra = [
        {"id": "calc-bf-weak", "type": "bugfix", "repo": "calc", "prompt": "BUG: x",
         "setup": {"apply_tests_from": proj.fix}, "check": {"cmd": never}},
        {"id": "calc-bf-broken", "type": "bugfix", "repo": "calc", "prompt": "BUG: y",
         "setup": {"apply_tests_from": proj.fix}, "check": {"cmd": always_fail}},
    ]  # fmt: skip
    write_tasks(proj.tasks + extra)
    result = cli.invoke(app, ["eval", "preflight"])
    assert result.exit_code == 1, result.output  # two tasks need attention
    ids = ["calc-bf-01", "calc-bf-weak", "calc-bf-broken", "calc-conv-01"]
    verdicts = {t: preflight.load_result(preflight.PREFLIGHT_DIR, t)["verdict"] for t in ids}
    assert verdicts == {
        "calc-bf-01": "ok",
        "calc-bf-weak": "passes_without_fix",
        "calc-bf-broken": "fails_with_fix",
        "calc-conv-01": "info",
    }
    ok = preflight.load_result(preflight.PREFLIGHT_DIR, "calc-bf-01")
    assert ok["before"]["hidden_tests"] == ["tests/test_add.py"]
    assert ok["before"]["commit"] == proj.c1 and ok["after"]["commit"] == proj.fix
    assert not list((proj.tmp / "work" / "preflight").rglob("calc.py"))  # checkouts removed

    again = cli.invoke(app, ["eval", "preflight", "--task", "calc-bf-01"])
    assert again.exit_code == 0, again.output
    assert "(cached)" in again.output
    _set_setup(proj, f'"{PY}" -c "pass"')  # changing setup invalidates the cache
    redo = cli.invoke(app, ["eval", "preflight", "--task", "calc-bf-01"])
    assert "(cached)" not in redo.output and "OK" in redo.output


def test_convention_task_from_feature_commit(proj, monkeypatch):
    from repoctx.evals import preflight

    conv = {"id": "calc-conv-feat", "type": "convention", "repo": "calc",
            "prompt": "FEATURE: make add work.", "key": {"helper": "clamp"},
            "setup": {"apply_tests_from": proj.fix},
            "check": {"cmd": f'"{PY}" tests/test_add.py'}}  # fmt: skip
    rt = resolve_task(task(**conv), registry())
    assert (rt.checkout, rt.fix) == (proj.c1, proj.fix)
    assert [c.path for c in rt.hidden_tests] == ["tests/test_add.py"]

    write_tasks([conv])
    result = cli.invoke(app, ["eval", "preflight"])
    assert result.exit_code == 0, result.output
    assert preflight.load_result(preflight.PREFLIGHT_DIR, "calc-conv-feat")["verdict"] == "ok"

    monkeypatch.setenv("FAKE_CLAUDE_MODE", "noop")
    run = cli.invoke(app, ["eval", "run", "--cond", "A"])
    assert run.exit_code == 0, run.output
    [rec] = runner.load_records()
    assert (rec["checkout"], rec["hidden_tests"]) == (proj.c1, ["tests/test_add.py"])
    assert rec["convention"] == {"tests_passed": False, "helper_used": True}  # add still broken
    assert rec["passed"] is False


def test_preflight_and_run_use_setup_steps(proj, monkeypatch):
    from repoctx.evals import preflight

    marker = f"\"{PY}\" -c \"open('setup_ran', 'w').close()\""
    _set_setup(
        proj, [{"when": "no-such.lock", "cmd": "exit 1"}, {"when": "calc.py", "cmd": marker}]
    )
    write_config(proj.tmp, path_prepend=[str(proj.tmp / "tools")])
    tasks = [
        dict(
            proj.tasks[2],
            check={"cmd": f'"{PY}" -c "import os; assert os.path.exists(\'setup_ran\')"'},
        )
    ]
    write_tasks(tasks)
    result = cli.invoke(app, ["eval", "preflight"])
    assert result.exit_code == 0, result.output
    side = preflight.load_result(preflight.PREFLIGHT_DIR, "calc-conv-01")["at_cutoff"]
    assert side["setup"]["cmd"] == marker and side["check"]["passed"]

    _set_setup(proj, [{"when": "no-such.lock", "cmd": "exit 1"}])
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "noop")
    cli.invoke(app, ["eval", "run", "--cond", "A"])
    [rec] = runner.load_records()
    assert rec["status"] == "setup_failed"
    assert "looked for no-such.lock" in rec["setup"]["output_tail"]
