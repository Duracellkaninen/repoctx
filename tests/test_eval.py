import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest
import yaml
from typer.testing import CliRunner

from repoctx.cli import app
from repoctx.config import EvalConfig, load_config, load_repos
from repoctx.evals import grading, judge, report, retrieval, reword, runner
from repoctx.evals.tasks import (
    Task,
    TaskCheck,
    TaskFileError,
    load_tasks,
    resolve_task,
    validate_all,
)
from repoctx.index import store
from repoctx.privacy import AGENTS, PrivacyError, RepoRegistry
from repoctx.wiki import render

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
            "prompt": "QUESTION: where do we add two numbers?",
            "key": {
                "files": ["calc.py"],
                "symbols": ["add"],
                "answer": "In calc.add.",
                "must_mention": ["the add function"],
            },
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
    assert "1/15" in result.output and "1/25" in result.output and "1/7" in result.output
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


def test_snapshot_borrows_from_the_cutoff(proj):
    work = proj.tmp / "work"
    snap = runner.ensure_snapshot(proj.repo.path, proj.c1, work, base=proj.c0)
    assert (snap / ".git/objects/info/alternates").exists()
    run_dir = proj.tmp / "run"
    runner.prepare_run_dir(snap, run_dir)
    runner.verify_history(run_dir, proj.repo.path, proj.c1, [proj.fix, proj.later])
    assert "more" in (run_dir / "README.md").read_text(encoding="utf-8")
    same = runner.ensure_snapshot(proj.repo.path, proj.c0, work, base=proj.c0)
    assert not (same / ".git/objects/info/alternates").exists()


GO_OUTPUT = """
=== RUN   TestA
    --- PASS: TestA/one_(x) (0.00s)
    --- FAIL: TestA/two (0.00s)
--- FAIL: TestA (0.01s)
--- PASS: TestB (0.00s)
panic: could not delete the database
"""


@pytest.mark.parametrize(
    ("must_pass", "not_passed"),
    [
        (["TestA/one_(x)", "TestB"], []),
        (["TestA/two", "TestB"], ["TestA/two"]),
        (["TestB", "TestC"], ["TestC"]),
        (["TestA/one"], ["TestA/one"]),
        ([], None),
    ],
)
def test_named_tests_decide(tmp_path, must_pass, not_passed):
    script = tmp_path / "out.py"
    script.write_text(f"print({GO_OUTPUT!r} + 'x' * 9000)\nraise SystemExit(1)\n", encoding="utf-8")
    check = {"cmd": f'"{PY}" "{script}"', "must_pass": must_pass}
    rt = SimpleNamespace(task=SimpleNamespace(check=TaskCheck.model_validate(check)))
    result = runner.run_check(rt, tmp_path, dict(os.environ))
    assert result["exit_code"] == 1
    assert result["passed"] is (not_passed == [])
    assert result.get("not_passed") == not_passed
    assert len(result["output_tail"]) <= runner.OUTPUT_TAIL_CHARS


def test_one_run_dir(proj):
    write_config(proj.tmp, one_run_dir=True)
    result = cli.invoke(app, ["eval", "run", "--cond", "A", "--keep"])
    assert result.exit_code == 0, result.output
    recs = runner.load_records()
    assert len(recs) == 3 and all(r["status"] == "ok" for r in recs)
    assert [d.name for d in (proj.tmp / "work" / "one").iterdir()] == ["calc"]
    assert not (proj.tmp / "work" / "runs").exists()


def test_index_at_the_checkout(proj):
    mcp = Path("eval/mcp")
    server = {"command": PY, "args": ["serve", "--at", "{checkout}"]}
    mcp.mkdir(parents=True, exist_ok=True)
    (mcp / "Z.json").write_text(json.dumps({"mcpServers": {"r": server}}), encoding="utf-8")
    result = cli.invoke(app, ["eval", "run", "--cond", "Z", "--type", "bugfix"])
    assert result.exit_code == 1
    assert f"repoctx index calc --at {proj.c1[:12]}" in result.output
    assert "wiki build" not in result.output  # this server doesn't read the wiki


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
    assert bf["claude"]["models"] == ["claude-sonnet-5"]
    assert bf["claude"]["tool_calls"] == 1
    assert bf["claude"]["num_turns"] == 3
    argv = bf["settings"]["argv"]
    assert "<prompt>" in argv
    assert "--strict-mcp-config" in argv
    assert argv[argv.index("--max-turns") + 1] == "50"
    assert argv[argv.index("--model") + 1] == "claude-sonnet-5"
    assert argv[argv.index("--effort") + 1] == "medium"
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


@pytest.mark.parametrize(
    ("mode", "reason"),
    [("limit", "hit your session limit [limit resets 20"), ("crash", "ended without a result")],
)
def test_eval_run_stops_when_interrupted_and_resumes(proj, monkeypatch, mode, reason):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", mode)
    result = cli.invoke(app, ["eval", "run", "--cond", "A"])
    assert result.exit_code == 2, result.output
    assert reason in result.output and "3 left" in result.output
    assert "[2/3]" not in result.output  # the other tasks weren't started
    assert runner.load_records() == []

    monkeypatch.setenv("FAKE_CLAUDE_MODE", "auto")
    again = cli.invoke(app, ["eval", "run", "--cond", "A"])
    assert "0 already done, 3 to run" in again.output
    assert [r["status"] for r in runner.load_records()] == ["ok"] * 3


def test_eval_run_keeps_the_record_when_cleanup_fails(proj, monkeypatch):
    real = runner._rmtree

    def locked(path, *args):
        if path.exists():
            raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(runner, "_rmtree", locked)
    result = cli.invoke(app, ["eval", "run", "--cond", "A", "--task", "calc-qa-01"])
    assert result.exit_code == 0, result.output
    assert "checkout not deleted" in result.output
    [rec] = runner.load_records()
    assert rec["status"] == "ok" and "Access is denied" in rec["cleanup_error"]
    real(proj.tmp / "work" / "runs")


def test_retrieval_measures_search_at_the_cutoff(proj):
    out = cli.invoke(app, ["eval", "retrieval"])
    assert out.exit_code == 0, out.output
    assert "calc-qa-01: calc.py #1" in out.output
    saved = json.loads(Path("eval/retrieval.json").read_text(encoding="utf-8"))["bm25"]
    assert saved["summary"]["all"] == {"recall@5": 1.0, "recall@10": 1.0, "mrr": 1.0, "tasks": 1}
    assert cli.invoke(app, ["eval", "report"]).exit_code == 0
    text = Path("eval/REPORT.md").read_text(encoding="utf-8")
    assert "| bm25 | calc | 1 | 100% | 100% | 1.00 |" in text


def test_retrieval_scores():
    s = retrieval.TaskScore("t", "r", ["a.py", "b.py", "c.py"], [4, 7, None])
    assert (s.recall(5), s.recall(10), s.reciprocal_rank) == (1 / 3, 2 / 3, 1 / 4)
    assert retrieval.TaskScore("t", "r", ["a.py"], [None]).reciprocal_rank == 0
    assert retrieval.query_for("Why?\n\nAnswer from the code in this repository.\n") == "Why?"


def test_reworded_scores_average_per_question():
    scores = [retrieval.TaskScore("one", "r", ["a.py"], [r]) for r in (1, 7, None)]
    scores += [retrieval.TaskScore("two", "r", ["b.py"], [2])]
    m = retrieval.summarize(scores)
    assert m["tasks"] == 2
    assert m["recall@5"] == pytest.approx((1 / 3 + 1) / 2)  # not 2 of 4
    assert m["recall@10"] == pytest.approx((2 / 3 + 1) / 2)


@pytest.fixture
def reworded(proj, monkeypatch):
    """Returns a function that runs `eval reword` with the given versions, one list per call."""
    log = proj.tmp / "reword.log"
    monkeypatch.setenv("FAKE_JUDGE_LOG", str(log))

    def run(*answers: list[str]):
        monkeypatch.setenv("FAKE_REWORD", json.dumps(answers))
        return cli.invoke(app, ["eval", "reword", "--workers", "1"])

    run.log = log
    return run


def test_reworded_questions_are_searched_and_reported(reworded):
    missing = cli.invoke(app, ["eval", "retrieval", "--reworded"])
    assert missing.exit_code == 1 and "calc-qa-01" in missing.output

    leaky = ["What sums numbers?", "Which `add` is it?", "Where are they totalled?"]
    good = ["What can add numbers?", "Unrelated words entirely", "Where do numbers add up?"]
    out = reworded(leaky, good)
    assert out.exit_code == 0 and "Reworded 1 of 1" in out.output, out.output
    assert reword.load_wordings() == {"calc-qa-01": good}
    calls = [json.loads(ln) for ln in reworded.log.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2  # asked again because of the backticks
    assert calls[0]["argv"][calls[0]["argv"].index("--tools") + 1] == ""
    assert calls[0]["prompt"] == "QUESTION: where do we add two numbers?"  # no key, no files
    assert "Reworded 0 of 0" in reworded(good).output  # kept, not asked again

    assert cli.invoke(app, ["eval", "retrieval"]).exit_code == 0
    assert cli.invoke(app, ["eval", "retrieval", "--reworded"]).exit_code == 0
    saved = json.loads(Path("eval/retrieval.json").read_text(encoding="utf-8"))
    assert set(saved) == {"bm25", "bm25 (reworded)"}
    assert saved["bm25"]["summary"]["all"]["recall@5"] == 1
    assert saved["bm25 (reworded)"]["summary"]["all"]["recall@5"] == pytest.approx(2 / 3)
    assert cli.invoke(app, ["eval", "report"]).exit_code == 0
    text = Path("eval/REPORT.md").read_text(encoding="utf-8")
    assert "| bm25 (reworded) | calc | 1 | 67% |" in text


def test_reword_gives_up_when_names_stay(reworded):
    out = reworded(["Uses calc_add?", "Two", "Three"])
    assert out.exit_code == 2 and "calc-qa-01" in out.output
    assert reword.load_wordings() == {}
    assert len(reworded.log.read_text(encoding="utf-8").splitlines()) == reword.ATTEMPTS


@pytest.mark.parametrize(
    ("wording", "leaky"),
    [
        ("Does an as-is import on CloudFront work - e.g. twice?", False),
        ("Which content type is sent from my sources?", False),
        ("Which Content-Type is sent?", True),
        ("Is duplicate_action used?", True),
        ("Does parseBody run?", True),
        ("What does --force do?", True),
        ("Is it `sources`?", True),
    ],
)
def test_reword_finds_code_names(wording, leaky):
    question = "With `duplicate_action: upgrade`, is `Content-Type` read from `sources`?"
    assert bool(reword.leaks(question, wording)) is leaky


@pytest.fixture
def judged(proj, monkeypatch):
    """Runs the QA task, then returns a function that runs the judge with the given scores."""
    assert cli.invoke(app, ["eval", "run", "--cond", "A", "--type", "qa"]).exit_code == 0
    log = proj.tmp / "judge.log"
    monkeypatch.setenv("FAKE_JUDGE_LOG", str(log))

    def run(scores: str):
        monkeypatch.setenv("FAKE_JUDGE", scores)
        return cli.invoke(app, ["eval", "judge", "--workers", "1"])

    run.log = log
    return run


def test_judge_grades_when_both_verdicts_agree(judged):
    out = judged("1,1")
    assert out.exit_code == 0, out.output
    [grade] = grading.load_grades().values()
    assert (grade["score"], grade["grader"]) == (1.0, "claude-opus-5-6 (medium)")
    calls = [json.loads(ln) for ln in judged.log.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 2
    argv = calls[0]["argv"]
    assert argv[argv.index("--tools") + 1] == "" and "--strict-mcp-config" in argv
    assert "the add function" in calls[0]["prompt"] and "It is the `add`" in calls[0]["prompt"]
    assert "Nothing to judge." in judged("1,1").output

    assert cli.invoke(app, ["eval", "report"]).exit_code == 0
    assert "No person has checked" in Path("eval/REPORT.md").read_text(encoding="utf-8")

    # A person's check doesn't see or change the judge's grade.
    check = cli.invoke(app, ["eval", "grade", "--check", "5"], input="0.5\n")
    assert "claude-opus" not in check.output and "Graded 1; 0 left." in check.output
    assert grading.load_grades() == {"A/calc-qa-01/r1": grade}
    assert "Nothing to grade." in cli.invoke(app, ["eval", "grade", "--check", "5"]).output
    assert cli.invoke(app, ["eval", "report"]).exit_code == 0
    text = Path("eval/REPORT.md").read_text(encoding="utf-8")
    assert "graded by: claude-opus-5-6 (medium) 1. A person checked 1" in text
    assert "same score on 0 (the judge scored +0.50 on average)" in text
    assert "No person has checked" not in text


@pytest.mark.parametrize("scores", ["1,0", "0.5,0.5"])  # they differ / no fact met, but not 0
def test_judge_leaves_unclear_answers_to_a_person(judged, scores):
    out = judged(scores)
    assert out.exit_code == 0, out.output
    assert "-> you" in out.output and grading.load_grades() == {}
    assert "Nothing to judge." in judged("1,1").output  # not asked again until they agree
    assert "Graded 1; 0 left." in cli.invoke(app, ["eval", "grade"], input="1\n").output
    [grade] = grading.load_grades().values()
    assert grade["grader"] == "human"


def test_judge_stops_at_a_usage_limit_and_resumes(judged):
    out = judged("1,limit")
    assert out.exit_code == 2 and "session limit" in out.output
    assert grading.load_grades() == {}
    assert judged("1").exit_code == 0
    assert len(grading.load_grades()) == 1


def test_blind_answer_hides_the_condition():
    a = r"See C:\t\repoctx-eval\runs\C\calc-qa-01.r1\src\a.py and `/c/runs/D/x.r1/b.py:3`, runs/A."
    assert judge.blind_answer({"answer": a}) == r"See src\a.py and `b.py:3`, runs/A."


def test_agent_env_uses_the_projects_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "system")
    ec = EvalConfig(work_dir=tmp_path / "work", path_prepend=["tools"])
    plain = runner.agent_env(ec, tmp_path)
    assert "VIRTUAL_ENV" not in plain or plain["VIRTUAL_ENV"] != str(tmp_path / ".venv")
    assert plain["NPM_CONFIG_YES"] == "false"
    assert Path(plain["NPM_CONFIG_CACHE"]) == tmp_path / "work" / "npm-cache"

    scripts = tmp_path / ".venv" / ("Scripts" if os.name == "nt" else "bin")
    scripts.mkdir(parents=True)
    env = runner.agent_env(ec, tmp_path)
    assert env["PATH"].split(os.pathsep) == [str(scripts), "tools", "system"]
    assert env["VIRTUAL_ENV"] == str(tmp_path / ".venv")
    assert str(scripts) not in ec.env()["PATH"]  # setup and checks are unchanged


@pytest.mark.skipif(os.name != "nt", reason="Git Bash is only on Windows")
def test_agent_gets_the_bash_of_the_git_it_should_use(tmp_path, monkeypatch):
    for name in ("old", "new"):
        for file in ("cmd/git.exe", "bin/bash.exe"):
            (tmp_path / name / file).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / name / file).touch()
    monkeypatch.setenv("PATH", str(tmp_path / "old/cmd"))
    monkeypatch.setenv("CLAUDE_CODE_GIT_BASH_PATH", "from the parent session")
    ec = EvalConfig(work_dir=tmp_path / "work")
    bash = runner.agent_env(ec, tmp_path)["CLAUDE_CODE_GIT_BASH_PATH"]
    assert Path(bash) == tmp_path / "old/bin/bash.exe"
    ec = EvalConfig(work_dir=tmp_path / "work", path_prepend=[tmp_path / "new/cmd"])
    bash = runner.agent_env(ec, tmp_path)["CLAUDE_CODE_GIT_BASH_PATH"]
    assert Path(bash) == tmp_path / "new/bin/bash.exe"


def test_eval_run_refuses_to_mix_models(proj):
    run = ["eval", "run", "--cond", "A", "--task", "calc-qa-01"]
    assert cli.invoke(app, run).exit_code == 0
    write_config(proj.tmp, model="claude-opus-5-6")
    mixed = cli.invoke(app, run)
    assert mixed.exit_code == 1
    assert "claude-sonnet-5 at medium effort" in mixed.output
    assert cli.invoke(app, [*run, "--force"]).exit_code == 0
    [rec] = runner.load_records()
    assert rec["settings"]["model"] == "claude-opus-5-6"


def test_eval_run_out_of_turns_is_an_attempt(proj, monkeypatch):
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "max_turns")
    result = cli.invoke(app, ["eval", "run", "--cond", "A", "--task", "calc-bf-01"])
    assert result.exit_code == 0, result.output
    [rec] = runner.load_records()
    assert (rec["status"], rec["passed"]) == ("agent_error", False)


def test_countdown_and_no_search(proj, monkeypatch):
    log = proj.tmp / "claude.log"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    mcp = Path("eval/mcp")
    (mcp / "Z.json").write_text((mcp / "A.json").read_text(encoding="utf-8"), encoding="utf-8")
    run = ["eval", "run", "--task", "calc-bf-01", "--cond"]
    assert cli.invoke(app, [*run, "A"]).exit_code == 0
    assert "settings" not in json.loads(log.read_text(encoding="utf-8"))
    write_config(proj.tmp, countdown=True, max_turns=40, no_search=["Z"])
    mixed = cli.invoke(app, [*run, "A"])
    assert mixed.exit_code == 1 and "other limits" in mixed.output

    for cond in "AZ":
        result = cli.invoke(app, [*run, cond, "--force"])
        assert result.exit_code == 0, result.output
        started = json.loads(log.read_text(encoding="utf-8"))
        argv, hooks = started["argv"], started["settings"]["hooks"]
        off = argv[argv.index("--disallowedTools") + 1].split(",")
        args = hooks["PreToolUse"][0]["hooks"][0]["args"]
        assert args[args.index("--limit") + 1] == "40" and "--countdown" in args
        assert "Agent" in off and "PostToolBatch" in hooks
        assert ("--no-search" in args, "Grep" in off, "Glob" in off) == (cond == "Z",) * 3
        rec = json.loads(Path(f"eval/runs/{cond}/calc-bf-01.r1.json").read_text(encoding="utf-8"))
        assert rec["claude"]["hook"] == {"rounds": 0, "refused": 0}
        assert (rec["settings"]["countdown"], rec["settings"]["no_search"]) == (True, cond == "Z")


def test_eval_run_dry_run_and_errors(proj):
    dry = cli.invoke(app, ["eval", "run", "--cond", "A", "--dry-run", "--type", "qa"])
    assert dry.exit_code == 0, dry.output
    assert "calc-qa-01 r1" in dry.output
    assert "--strict-mcp-config" in dry.output
    assert not Path("eval/runs").exists()
    assert cli.invoke(app, ["eval", "run", "--cond", "Z"]).exit_code == 1
    assert cli.invoke(app, ["eval", "run", "--cond", "A", "--task", "nope"]).exit_code == 1


# ---------------------------------------------------------------- conditions with MCP servers


def test_mcp_configs_of_the_conditions():
    a, b, c, d = (runner.mcp_servers(PROJECT_ROOT / "eval" / "mcp" / f"{x}.json") for x in "ABCD")
    assert a == {} and list(b) == ["serena"] and list(c) == ["repoctx"] and d == {**b, **c}
    args = " ".join(c["repoctx"]["args"])
    assert "--profile agents" in args and "--repo {repo} --at {cutoff}" in args


@pytest.fixture
def cond_c(proj, monkeypatch):
    folder = Path("eval/mcp")
    folder.mkdir(parents=True, exist_ok=True)
    text = (PROJECT_ROOT / "eval" / "mcp" / "C.json").read_text(encoding="utf-8")
    (folder / "C.json").write_text(text, encoding="utf-8")
    log = proj.tmp / "claude.log"
    monkeypatch.setenv("FAKE_CLAUDE_LOG", str(log))
    return log


def add_eval_data(cutoff: str) -> None:
    repo = registry().get("calc")
    data = load_config(None).data_dir
    store.build_index(repo, store.index_path(repo, data, cutoff), commit=cutoff, full=True)
    wiki = render.wiki_dir(repo, data, cutoff)
    wiki.mkdir()
    (wiki / "overview.md").write_text("# calc\n", encoding="utf-8")


def test_condition_c_serves_the_repo_at_its_cutoff(proj, cond_c):
    add_eval_data(proj.c0)
    result = cli.invoke(app, ["eval", "run", "--cond", "C", "--task", "calc-bf-01"])
    assert result.exit_code == 0, result.output
    [rec] = runner.load_records()
    assert rec["passed"] is True and rec["claude"]["mcp_servers"] == {"repoctx": "connected"}
    assert rec["claude"]["mcp_waits"] == []
    seen = json.loads(cond_c.read_text(encoding="utf-8"))
    server = seen["servers"]["repoctx"]
    assert server["command"] == sys.executable
    args = server["args"]
    assert (args[args.index("--repo") + 1], args[args.index("--at") + 1]) == ("calc", proj.c0)
    assert Path(args[args.index("--repos") + 1]) == Path("repos.yaml").resolve()
    assert Path(server["env"]["REPOCTX_CONFIG"]) == Path("config.yaml").resolve()
    allowed = seen["argv"][seen["argv"].index("--allowedTools") + 1].split(",")
    assert allowed == [*load_config(None).eval.allowed_tools, "mcp__repoctx"]
    # The agent can't see the config in its checkout, and Serena's files aren't its work.
    config = Path(seen["argv"][seen["argv"].index("--mcp-config") + 1])
    assert Path(seen["cwd"]) not in config.parents
    patch = Path("eval/runs/C/calc-bf-01.r1.patch").read_text(encoding="utf-8")
    assert "a + b" in patch and ".serena" not in patch


def test_a_condition_can_add_a_sentence_to_the_prompt(proj, cond_c):
    add_eval_data(proj.c0)
    note = Path("eval/mcp/C.prompt.txt")
    note.write_text("Use the tools first.\n", encoding="utf-8")
    args = ["eval", "run", "--cond", "C", "--task", "calc-bf-01"]
    result = cli.invoke(app, args)
    assert result.exit_code == 0, result.output
    assert "Added to every prompt: Use the tools first." in result.output
    argv = json.loads(cond_c.read_text(encoding="utf-8"))["argv"]
    prompt = argv[argv.index("-p") + 1]
    task = prompt.removesuffix("\n\nUse the tools first.")
    assert task and task != prompt
    [rec] = runner.load_records()
    assert rec["prompt_note"] == "Use the tools first."
    assert "<prompt>" in rec["settings"]["argv"]
    assert "Use the tools first." not in " ".join(rec["settings"]["argv"])
    # Runs with and without the sentence don't get mixed.
    assert cli.invoke(app, args).exit_code == 0
    note.unlink()
    mixed = cli.invoke(app, args)
    assert mixed.exit_code == 1 and "another prompt note" in mixed.output


def test_condition_c_needs_an_index_and_a_wiki(proj, cond_c):
    result = cli.invoke(app, ["eval", "run", "--cond", "C"])
    assert result.exit_code == 1 and not cond_c.exists()
    assert f"repoctx index calc --at {proj.c0[:12]}" in result.output
    assert f"repoctx wiki build calc --at {proj.c0[:12]}" in result.output


def test_a_run_without_its_mcp_server_does_not_count(proj, cond_c, monkeypatch):
    add_eval_data(proj.c0)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "mcp_failed")
    result = cli.invoke(app, ["eval", "run", "--cond", "C", "--task", "calc-qa-01"])
    assert result.exit_code == 2 and "MCP server not available: repoctx" in result.output
    assert runner.load_records() == []


def test_waits_for_mcp_calls_are_read_from_the_transcript(tmp_path):
    def event(kind: str, second: float, *content: dict) -> str:
        at = f"2026-01-02T03:04:{second:06.3f}Z"
        return json.dumps({"type": kind, "timestamp": at, "message": {"content": list(content)}})

    def call(name: str, id_: str) -> dict:
        return {"type": "tool_use", "name": name, "id": id_, "input": {}}

    def answer(id_: str) -> dict:
        return {"type": "tool_result", "tool_use_id": id_, "content": "x"}

    path = tmp_path / "t.jsonl"
    lines = [
        '{"type": "system", "subtype": "init"}',
        event("assistant", 5, {"type": "text", "text": "hm"}),
        event("assistant", 7, call("mcp__repoctx__search_code", "a"), call("Read", "b")),
        event("assistant", 8, call("mcp__serena__find_symbol", "c")),
        event("user", 9.5, answer("b"), answer("c")),
        event("user", 20.25, answer("a")),
        json.dumps({"type": "user", "timestamp": "2026-01-02T03:05:00Z", "message": "text"}),
        event("assistant", 30, call("mcp__repoctx__read_chunk", "never answered")),
        '{"type": "assist',
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    assert runner.mcp_waits(path) == [
        {"tool": "mcp__serena__find_symbol", "at": 3.0, "seconds": 1.5},
        {"tool": "mcp__repoctx__search_code", "at": 2.0, "seconds": 13.25},
    ]


def test_condition_a_is_unchanged_by_the_mcp_support(proj, monkeypatch):
    template = runner.mcp_config_path("A")
    assert runner.fill_mcp_config(template, proj.tmp / "x.json", {}) == template
    argv = runner.claude_argv(load_config(None).eval, "p", template)
    assert "mcp__" not in " ".join(argv)
    template.write_text('{"mcpServers": {"x": {"command": "{nope}"}}}', encoding="utf-8")
    with pytest.raises(runner.RunSetupError, match="nope"):
        runner.fill_mcp_config(template, proj.tmp / "x.json", {})


# ---------------------------------------------------------------- grading and report


def _qa_record(cond: str, answer: str, task_id: str = "calc-qa-01") -> dict:
    return {"task": task_id, "type": "qa", "repo": "calc", "condition": cond, "repeat": 1,
            "answer": answer, "status": "ok", "qa": {"file_hit": True}}  # fmt: skip


def _timed(wall: float, duration_ms: int | None, *waits: tuple[float, float]) -> dict:
    calls = [{"tool": "mcp__x__y", "at": at, "seconds": s} for at, s in waits]
    return {**_qa_record("C", "x"), "wall_seconds": wall,
            "claude": {"duration_ms": duration_ms, "mcp_waits": calls}}  # fmt: skip


@pytest.mark.parametrize(
    ("record", "seconds"),
    [
        (_timed(10, 9000), 1),  # only the start
        (_timed(10, 9000, (1, 2.9), (5, 3)), 1),  # a loaded server's own work isn't loading
        (_timed(50, 48000, (1, 23)), 2 + 20),
        (_timed(50, 48000, (1, 23), (30, 5)), 2 + 20 + 2),
        (_timed(50, 48000, (1, 23), (2, 10), (3, 22)), 2 + 21),  # calls at the same time
        (_timed(50, None, (1, 23)), 20),  # timed out: no result from Claude Code
        ({**_timed(10, 9500), "claude": {"duration_ms": 9500}}, 0.5),  # an older record
    ],
)
def test_loading_time(record, seconds):
    assert report.loading_seconds(record) == pytest.approx(seconds)


def test_report_shows_loading_separately():
    text = report.render([_timed(50, 48000, (1, 23)), _timed(30, 29000), _timed(90, 88500)], {}, "")
    header, _, row = [line for line in text.splitlines() if line.startswith("|")][:3]
    cells = dict(zip(header.split(" | "), row.split(" | "), strict=True))
    assert cells["Median wall (s)"] == "50" and cells["Loading (s)"] == "1.5 (max 22)"
    assert cells["Median wall without loading (s)"] == "29"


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


@pytest.mark.parametrize(
    ("answer", "hit"),
    [
        ("See `task.go:265`.", True),
        ("See ./task.go", True),
        ("[task.go](C:\\work\\run\\task.go)", True),
        ("In /c/work/run/task.go.", True),
        ("In cmd/task/task.go and errors_task.go", False),
        ("In task.gohtml", False),
        ("In internal/hash/hash.go", True),
        ("In C:/work/run/internal/hash/hash.go:18", True),
        ("In other_internal/hash/hash.go", False),
    ],
)
def test_file_hit_needs_the_whole_path(answer, hit):
    key = SimpleNamespace(files=["task.go", "internal/hash/hash.go"], symbols=[])
    rt = SimpleNamespace(task=SimpleNamespace(key=key))
    assert runner.qa_scores(rt, answer, PurePosixPath("C:/work/run"))["file_hit"] is hit


def test_cli_grade_and_report(proj):
    assert cli.invoke(app, ["eval", "run", "--cond", "A"]).exit_code == 0
    graded = cli.invoke(app, ["eval", "grade"], input="maybe\n0.5\n")
    assert graded.exit_code == 0, graded.output
    assert "QUESTION (calc)" in graded.output
    assert "Please type" in graded.output
    assert "FULL MARKS NEED:\n- the add function" in graded.output
    assert "Graded 1; 0 left." in graded.output
    assert " A " not in graded.output.split("QUESTION")[1]  # condition not shown

    out = cli.invoke(app, ["eval", "report"])
    assert out.exit_code == 0, out.output
    text = Path("eval/REPORT.md").read_text(encoding="utf-8")
    assert "| A | 3 | 100% (1/1) | 50% (0.5/1 graded) | 100% (1/1) | 100% (1/1) |" in text
    assert "9.9.9 (Fake Code)" in text and "claude-sonnet-5" in text and "effort: medium" in text

    Path("eval/REPORT.md").write_text(
        text.replace(report.NOTES_END, "My note.\n" + report.NOTES_END), encoding="utf-8"
    )
    cli.invoke(app, ["eval", "report"])
    assert "My note." in Path("eval/REPORT.md").read_text(encoding="utf-8")


def test_report_says_who_was_told_to_use_the_tools():
    told = {**_qa_record("C", "x"), "prompt_note": "Use the tools first."}
    plain = [_qa_record("A", "x"), _qa_record("B", "x")]
    assert report.prompt_notes(plain, ["A", "B"]) == []
    lines = report.prompt_notes([*plain, told], ["A", "B", "C"])
    assert lines[0] == "- Added to the prompt in C: “Use the tools first.”"
    assert lines[1].startswith("- A and B got only the task.")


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


def test_eval_env_drops_inherited_effort(monkeypatch):
    from repoctx.config import EvalConfig

    monkeypatch.setenv("CLAUDE_EFFORT", "xhigh")
    monkeypatch.setenv("CLAUDE_CODE_EFFORT_LEVEL", "max")
    env = EvalConfig().env()
    assert "CLAUDE_EFFORT" not in env and "CLAUDE_CODE_EFFORT_LEVEL" not in env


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


def test_turns_of_a_run_that_continued_are_added_up(tmp_path):
    path = tmp_path / "t.jsonl"
    results = [
        {"type": "result", "num_turns": 48, "duration_ms": 431_000, "total_cost_usd": 1.07},
        {"type": "result", "num_turns": 2, "duration_ms": 10_000, "total_cost_usd": 1.12},
    ]
    path.write_text("\n".join(json.dumps(r) for r in results), encoding="utf-8")
    _, result, _ = runner.parse_transcript(path)
    assert (result["num_turns"], result["duration_ms"]) == (50, 441_000)
    assert result["total_cost_usd"] == 1.12  # this one already includes the first
