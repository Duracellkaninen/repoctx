import pytest
import yaml
from typer.testing import CliRunner

from repoctx.cli import app
from repoctx.evals import mining
from repoctx.evals.mining import Limits, classify_path

from .gitrepo import Repo


@pytest.fixture
def repo(tmp_path) -> Repo:
    r = Repo(tmp_path / "proj")
    r.commit("initial", {"src/app.py": 10, "test/test_app.py": 5, "README.md": 3})
    return r


def test_classify_path():
    assert classify_path("taskfile/ast/task_test.go") == "test"
    assert classify_path("testdata/foo/Taskfile.yml") == "test"
    assert classify_path("testdata/list_json_dir/sub/in.txt") == "test"
    assert classify_path("testdata/includes/README.md") == "test"
    assert classify_path("docs/tests/in.txt") == "ignored"
    assert classify_path("notes.txt") == "ignored"
    assert classify_path("internal/fingerprint/sources.go") == "source"
    assert classify_path("test/plugins/test_lastgenre.py") == "test"
    assert classify_path("beetsplug/lastgenre/__init__.py") == "source"
    assert classify_path("test/conftest.py") == "test"
    assert classify_path("src/helper/cookie/index.test.ts") == "test"
    assert classify_path("src/middleware/cors/index.ts") == "source"
    assert classify_path("runtime-tests/bun/index.test.tsx") == "test"
    assert classify_path("src/jsx/__snapshots__/x.snap") == "test"
    assert classify_path("docs/changelog.rst") == "ignored"
    assert classify_path("CHANGELOG.md") == "ignored"
    assert classify_path("pnpm-lock.yaml") == "ignored"
    assert classify_path(".github/workflows/ci.yml") == "ignored"
    assert classify_path("website/src/index.vue") == "ignored"
    assert classify_path("go.mod") == "source"


def test_mine_filters(repo):
    cutoff = repo.git("rev-parse", "HEAD")
    good = repo.commit(
        "fix(app): handle empty input (#42)",
        {"src/app.py": 13, "test/test_app.py": 9, "docs/changelog.rst": 2},
    )
    repo.commit("fix: typo in readme", {"README.md": 4})
    repo.commit("feat: add widget", {"src/widget.py": 20, "test/test_widget.py": 5})
    repo.commit(
        "fix: refactor everything", {f"src/m{i}.py": 3 for i in range(6)} | {"test/t.py": 1}
    )
    repo.commit("fix: big change", {"src/big.py": 200, "test/test_big.py": 3})
    repo.commit("fix: no test", {"src/app.py": 14})
    repo.commit("chore(deps): fix bump", {"src/app.py": 15, "test/test_app.py": 10})
    repo.commit("fix: bot fix", {"src/app.py": 16, "test/test_app.py": 11}, author="renovate[bot]")
    repo.commit('Revert "fix: something"', {"src/app.py": 17, "test/test_app.py": 12})

    result = mining.mine("proj", repo.path, cutoff)
    assert result.commits_scanned == 9
    assert [c.sha for c in result.candidates] == [good]
    c = result.candidates[0]
    assert c.pr == 42
    assert c.title == "fix(app): handle empty input (#42)"
    assert c.source_files == ["src/app.py"]
    assert c.tests_modified == ["test/test_app.py"]
    assert c.tests_added == []
    assert c.ignored_files == ["docs/changelog.rst"]
    assert c.source_lines == 3
    assert result.reasons == {
        "candidate": 1,
        "no source change": 1,
        "no fix keyword": 1,
        "too many source files": 1,
        "too many source lines": 1,
        "no test added or changed": 1,
        "dependency bump": 1,
        "bot author": 1,
        "revert": 1,
    }


def test_limits_are_configurable(repo):
    cutoff = repo.git("rev-parse", "HEAD")
    repo.commit("fix: big change", {"src/big.py": 200, "test/test_big.py": 3})
    assert mining.mine("p", repo.path, cutoff).candidates == []
    loose = mining.mine("p", repo.path, cutoff, limits=Limits(max_source_lines=500))
    assert len(loose.candidates) == 1
    assert loose.candidates[0].tests_added == ["test/test_big.py"]


def test_merge_commit_judged_as_whole_pr(repo):
    cutoff = repo.git("rev-parse", "HEAD")
    repo.git("checkout", "-q", "-b", "feature")
    repo.commit("Correct crash on start", {"src/app.py": 12})
    repo.commit("Add regression test", {"test/test_app.py": 8})
    repo.git("checkout", "-q", "main")
    repo.commit("docs: tweak", {"README.md": 5})
    repo.git(
        "merge",
        "-q",
        "--no-ff",
        "feature",
        "-m",
        "Merge pull request #12 from a/b\n\nStartup crash",
    )
    merge = repo.git("rev-parse", "HEAD")

    result = mining.mine("proj", repo.path, cutoff)
    # First-parent history only: the docs commit and the merge, not the branch commits.
    assert result.commits_scanned == 2
    [c] = result.candidates
    assert c.sha == merge
    assert c.pr == 12
    assert c.title == "Startup crash"  # PR title from the merge body
    assert c.source_files == ["src/app.py"]
    assert c.tests_modified == ["test/test_app.py"]


def test_last_commit_before_and_compare(repo):
    repo.commit("fix: a", {"src/app.py": 11, "test/test_app.py": 6})  # 2026-07-02
    repo.commit("fix: b", {"src/app.py": 12, "test/test_app.py": 7})  # 2026-07-03
    repo.commit("fix: c", {"src/app.py": 13, "test/test_app.py": 8})  # 2026-07-04
    first = repo.git("rev-list", "--max-parents=0", "HEAD")
    assert mining.last_commit_before(repo.path, "2026-07-02") == first
    opts = mining.compare_cutoffs("proj", repo.path, ["2026-07-03", "2026-07-02"])
    assert [(o.day, o.commits_after, o.candidates_after) for o in opts] == [
        ("2026-07-02", 3, 3),
        ("2026-07-03", 2, 2),
    ]
    with pytest.raises(mining.GitError):
        mining.last_commit_before(repo.path, "2020-01-01")


def test_cli_mine_writes_yaml_and_refuses_private(repo, tmp_path):
    cutoff = repo.git("rev-parse", "HEAD")
    repo.commit("fix: handle empty input", {"src/app.py": 13, "test/test_app.py": 9})
    (tmp_path / "repos.yaml").write_text(
        "repos:\n"
        f"  - {{name: proj, path: '{repo.path.as_posix()}', privacy: shareable,"
        f" eval_cutoff: '{cutoff}'}}\n"
        "  - {name: hidden, path: /nowhere, privacy: private}\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(app, ["eval", "mine"])
    assert result.exit_code == 0, result.output
    assert "proj: 1 fix candidates" in result.output
    assert "hidden" not in result.output
    data = yaml.safe_load((tmp_path / "eval/candidates/proj.yaml").read_text(encoding="utf-8"))
    assert data["cutoff"] == cutoff
    assert data["candidate_count"] == 1
    assert data["candidates"][0]["source_files"] == ["src/app.py"]
    assert not (tmp_path / "eval/candidates/hidden.yaml").exists()

    refused = runner.invoke(app, ["eval", "mine", "--repo", "hidden"])
    assert refused.exit_code == 1
    assert "not available" in refused.output

    compare = runner.invoke(app, ["eval", "mine", "--compare", "2026-07-02,2026-07-03"])
    assert compare.exit_code == 0, compare.output
    assert "proj:" in compare.output


def test_cli_mine_reports_git_errors(repo, tmp_path):
    (tmp_path / "repos.yaml").write_text(
        f"repos:\n  - {{name: proj, path: '{repo.path.as_posix()}', privacy: shareable}}\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    no_cutoff = runner.invoke(app, ["eval", "mine"])
    assert no_cutoff.exit_code == 1
    assert "no eval_cutoff" in no_cutoff.output
    too_early = runner.invoke(app, ["eval", "mine", "--since", "2020-01-01"])
    assert too_early.exit_code == 1
    assert "no commit before 2020-01-01" in too_early.output
    bad_date = runner.invoke(app, ["eval", "mine", "--compare", "July"])
    assert bad_date.exit_code == 1


def test_messages_drop_trailers_and_emails(repo):
    cutoff = repo.git("rev-parse", "HEAD")
    repo.commit(
        "fix: handle empty input\n\nReported in chat by bob@example.org.\n\n"
        "Co-authored-by: Alice <alice@example.com>\nSigned-off-by: Bob <bob@example.org>",
        {"src/app.py": 13, "test/test_app.py": 9},
    )
    [c] = mining.mine("proj", repo.path, cutoff).candidates
    assert c.message == "fix: handle empty input\n\nReported in chat by <email>."
    assert "Alice" not in c.message and "@" not in c.message


def test_feature_titles():
    yes = [
        "feat(bearer-auth): allow MessageFunction to return a Response (#5269)",
        "subsonicupdate: add a command to trigger a library scan (#7087)",
        "Add --json flag",
        "lyrics: support synced lyrics",
    ]
    no = ["fix: add missing check", "docs: add example", "refactor: move helper"]
    assert all(mining.is_feature_title(t) for t in yes)
    assert not any(mining.is_feature_title(t) for t in no[1:])


def test_mine_features(repo, tmp_path):
    cutoff = repo.git("rev-parse", "HEAD")
    repo.commit("feat(app): add a --json flag", {"src/app.py": 20, "test/test_app.py": 8})
    repo.commit("fix: add missing check", {"src/app.py": 3, "test/test_app.py": 2})
    repo.commit("feat: no tests", {"src/app.py": 4})
    result = mining.mine("proj", repo.path, cutoff, kind="feature")
    assert [c.title for c in result.candidates] == ["feat(app): add a --json flag"]
    assert result.reasons["no feature keyword"] == 1
    assert result.reasons["no test added or changed"] == 1
    out = tmp_path / "proj.features.yaml"
    mining.write_candidates(result, out)
    assert "--kind feature" in out.read_text(encoding="utf-8").splitlines()[0]
    with pytest.raises(ValueError, match="kind"):
        mining.mine("proj", repo.path, cutoff, kind="chore")
