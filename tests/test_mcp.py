import asyncio
import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml
from mcp import Client, StdioServerParameters
from typer.testing import CliRunner

from repoctx import mcp_server, privacy
from repoctx.cli import app
from repoctx.config import Config, RepoConfig, WikiConfig
from repoctx.index import store, walker
from repoctx.search import related_tests
from repoctx.wiki import build, render, source
from tests.gitrepo import Repo
from tests.test_wiki import answer, count

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"
AGENTS = privacy.Profile("agents", expose_private=False)
TOOLS = {"list_repos", "search_code", "read_chunk", "find_symbol", "find_tests"}
WIKI_TOOLS = {"repo_overview", "package_summary", "conventions", "internal_api"}
SECRETS = ("launch_codes", "open_the_vault", "sesame")
cli = CliRunner()


def add_wiki(cfg: Config, repo: RepoConfig, commit: str | None = None) -> None:
    """A wiki made by the real builder and renderer, with made-up answers from the model."""
    with store.open_index(store.index_path(repo, cfg.data_dir, commit)) as con:
        view = source.load_view(repo.name, walker.Source(repo.path, repo.languages, commit), con)
    wiki = build.Builder(view, WikiConfig(), count).build(
        lambda prompts: {p.id: answer(p) for p in prompts}
    )
    folder = render.wiki_dir(repo, cfg.data_dir, commit)
    render.write(folder, render.documents(wiki, "test-model"), {"commit": view.commit})


def add_index(cfg: Config, repo: RepoConfig, commit: str | None = None) -> None:
    store.build_index(repo, store.index_path(repo, cfg.data_dir, commit), commit=commit, full=True)


@pytest.fixture
def sample(tmp_path) -> Repo:
    repo = Repo(tmp_path / "sample")
    shutil.copytree(FIXTURE, repo.path, dirs_exist_ok=True)
    repo.commit("start", {})
    return repo


@pytest.fixture
def repos(cfg, sample, tmp_path) -> list[RepoConfig]:
    """One shareable and one private repo, both indexed and with a wiki."""
    secret = Repo(tmp_path / "hidden")
    secret.commit("start", {"src/launch_codes.py": "def open_the_vault():\n    return 'sesame'\n"})
    out = [
        RepoConfig(name="sample", path=sample.path, privacy="shareable"),
        RepoConfig(name="hidden", path=secret.path, privacy="private"),
    ]
    for r in out:
        add_index(cfg, r)
        add_wiki(cfg, r)
    return out


class Agent:
    """Calls the tools like a coding agent does."""

    def __init__(self, cfg, repos, profile=AGENTS, **kw):
        self.server = mcp_server.create_server(cfg, privacy.RepoRegistry(repos, profile), **kw)

    def run(self, use):
        async def main():
            async with Client(self.server) as client:
                return await use(client)

        return asyncio.run(main())

    def ask(self, tool: str, *, error: bool = False, **args) -> str:
        result = self.run(lambda c: c.call_tool(tool, args))
        text = "\n".join(c.text for c in result.content)
        assert bool(result.is_error) == error, text
        assert result.structured_content is None
        return text


@pytest.fixture
def agent(cfg, repos) -> Agent:
    return Agent(cfg, repos, wiki=True)


# ---------------------------------------------------------------- what an agent sees first


@pytest.mark.parametrize("wiki", [False, True])
def test_tools_are_read_only_and_cheap_to_load(cfg, repos, wiki):
    async def use(client):
        return (await client.list_tools()).tools, client.instructions

    tools, instructions = Agent(cfg, repos, wiki=wiki).run(use)
    expected = TOOLS | WIKI_TOOLS if wiki else TOOLS
    assert {t.name for t in tools} == expected
    for t in tools:
        assert t.annotations.read_only_hint and not t.annotations.open_world_hint
        assert t.output_schema is None and t.meta == {"anthropic/alwaysLoad": True}
        assert t.name == "list_repos" or "repo" in t.input_schema["properties"]
    # They are part of every request that the agent makes, whether it uses them or not.
    size = sum(len(json.dumps([t.name, t.description, t.input_schema])) for t in tools)
    assert size < (6500 if wiki else 4000)
    assert len(instructions) < 2000  # Claude Code cuts them off at 4,096
    assert all(name in instructions for name in expected - {"list_repos", "read_chunk"})
    assert wiki or not any(name in instructions for name in (*WIKI_TOOLS, "notes"))
    assert "- sample (all languages): indexed at commit " in instructions
    assert "grep for the exact names" in instructions


def test_list_repos(cfg, repos, sample, agent):
    commit = sample.git("rev-parse", "HEAD")[:12]
    out = agent.ask("list_repos")
    assert out.startswith(f"- sample (all languages): indexed at commit {commit}")
    assert out.endswith(f"notes written at commit {commit}")
    assert str(sample.path) not in out and sample.path.as_posix() not in out
    new = RepoConfig(name="new", path=sample.path, privacy="shareable", languages=["go"])
    out = Agent(cfg, [*repos, new], folder=sample.path, wiki=True).ask("list_repos")
    assert "(current repo)" in out.split("\n")[0]
    assert "- new (go): not indexed; no notes" in out
    assert "notes" not in Agent(cfg, repos).ask("list_repos")


# ---------------------------------------------------------------- code


def test_search_code(agent):
    out = agent.ask("search_code", query="wait longer after every failure", k=3)
    first = out.split("\n\n")[0]
    assert "app/retry.py:" in first and "RetryPolicy.wait (method) | chunk_id sample:" in first
    assert "time.sleep(attempt * self.backoff_ms / 1000)" in out
    assert out.count("chunk_id") == 3
    # Only the first three show code. The others are one line each, so they stay cheap.
    out = agent.ask("search_code", query="handler path", k=20)
    rest, note = out[out.index("\n4. ") + 1 :].split("\n\n")
    assert all("chunk_id" in line for line in rest.split("\n"))
    assert (
        note == mcp_server.NOT_EVERYTHING
    )  # a list of the best matches isn't a list of every place
    assert "Nothing found" in agent.ask("search_code", query="zebra")


@pytest.mark.parametrize("prefix", ["web/", "web", "./web/src", "web\\src\\", "/web/src/router"])
def test_search_in_one_folder(agent, prefix):
    query = "handler path"
    everywhere = agent.ask("search_code", query=query, k=20)
    assert "server/server.go" in everywhere and "web/src/router.ts" in everywhere
    found = agent.ask("search_code", query=query, k=20, path_prefix=prefix)
    paths = [line.split(" ")[1] for line in found.split("\n") if "| chunk_id " in line]
    assert paths and all(p.startswith("web/src/") for p in paths)


def test_a_folder_filter_is_plain_text(agent):
    for prefix in ("%", "_eb/", "web/src/router.ts/", "nowhere/"):
        out = agent.ask("search_code", query="handler path", path_prefix=prefix)
        assert out.startswith("Nothing found in paths that start with ")


def test_long_results_are_cut_and_can_be_read_whole(cfg, tmp_path):
    repo = Repo(tmp_path / "long")
    body = "".join(f"    step_{i} = {i}\n" for i in range(75))
    repo.commit("start", {"a.py": f"def pipeline():\n{body}"})
    config = RepoConfig(name="long", path=repo.path, privacy="shareable")
    add_index(cfg, config)
    agent = Agent(cfg, [config])
    out = agent.ask("search_code", query="pipeline", k=1)
    assert "step_38 = 38" in out and "step_39" not in out
    assert out.endswith(f"[36 more lines: use read_chunk]\n\n{mcp_server.NOT_EVERYTHING}")
    chunk_id = out.split("chunk_id ")[1].split()[0]
    whole = agent.ask("read_chunk", chunk_id=chunk_id)
    assert whole == f"a.py:1-76 (of 76 lines)\ndef pipeline():\n{body.rstrip()}"


def test_read_chunk(agent, sample):
    source_lines = (FIXTURE / "server" / "server.go").read_text(encoding="utf-8").split("\n")
    out = agent.ask("find_symbol", name="ParseHTTPHeader")
    chunk_id = out.split("chunk_id ")[1].split("\n")[0]
    header, text = agent.ask("read_chunk", chunk_id=chunk_id).split("\n", 1)
    first, last = header.split(" ")[0].split(":")[1].split("-")
    assert text.split("\n") == source_lines[int(first) - 1 : int(last)]
    assert "func ParseHTTPHeader" in text

    out = agent.ask("read_chunk", path=".\\server\\server.go", start=9, end=10)
    assert out == "server/server.go:9-10 (of 43 lines)\n" + "\n".join(source_lines[8:10])
    out = agent.ask("read_chunk", path="router.ts", error=True)
    assert "Did you mean web/src/router.ts?" in out
    assert "only 43 lines" in agent.ask("read_chunk", path="server/server.go", start=99, error=True)
    assert "Pass either" in agent.ask("read_chunk", error=True)
    assert "Pass either" in agent.ask("read_chunk", path="a", chunk_id="sample:1", error=True)
    assert "no chunk sample:999" in agent.ask("read_chunk", chunk_id="sample:999", error=True)
    assert "no chunk sample:x" in agent.ask("read_chunk", chunk_id="sample:x", error=True)

    sample.write("server/server.go", "package server\n" * 43)
    assert "changed after it was indexed" in agent.ask("read_chunk", chunk_id=chunk_id)
    sample.write("server/server.go", "package server\n")
    assert "has only 1 lines" in agent.ask("read_chunk", chunk_id=chunk_id, error=True)


def test_read_chunk_stops_after_400_lines(agent, sample):
    sample.commit("big", {"big.py": 1000})
    out = agent.ask("read_chunk", path="big.py", start=101)
    assert out.startswith("big.py:101-500 (of 1000 lines)\nline 100\n")
    assert out.endswith("line 499\n[Stopped after 400 lines; next: start=501]")
    assert agent.ask("read_chunk", path="big.py", start=990, end=5000).endswith("line 999")
    assert "end must not be" in agent.ask("read_chunk", path="big.py", start=5, end=4, error=True)


def test_read_chunk_reads_nothing_outside_the_repo(agent, sample, tmp_path):
    (tmp_path / "notes.txt").write_text("sesame", encoding="utf-8")
    sample.write("untracked.env", "sesame")
    hidden = "..\\hidden\\src\\launch_codes.py"
    for path in ("../notes.txt", hidden, "untracked.env", ".git/config"):
        out = agent.ask("read_chunk", path=path, error=True)
        assert "has no readable file" in out and "sesame" not in out
    out = agent.ask("read_chunk", path=str(tmp_path / "notes.txt"), error=True)
    assert "has no readable file" in out


def test_find_symbol(agent):
    out = agent.ask("find_symbol", name="wait")
    line, code = out.split("\n")
    assert line.startswith("app/retry.py:33 | RetryPolicy.wait (method) | chunk_id sample:")
    assert code == "    def wait("
    assert agent.ask("find_symbol", name="RetryPolicy.wait()") == out
    assert agent.ask("find_symbol", name="RetryPolicy::wait") == out
    assert "class RetryPolicy:" in agent.ask("find_symbol", name="RetryPolicy")
    # The class line is part of the method's chunk, but isn't what defines the method.
    assert "add(path: string" in agent.ask("find_symbol", name="TrieRouter.add")

    out = agent.ask("find_symbol", name="retrypolicy")
    assert out.startswith("No definition of retrypolicy found. Similar names: RetryPolicy")
    out = agent.ask("find_symbol", name="RetryPolicy.stop")
    assert out.startswith("No definition of RetryPolicy.stop found. But RetryPolicy is:\napp/retry")
    out = agent.ask("find_symbol", name="Nothing.like_it")
    assert out.startswith("No definition of Nothing.like_it found. search_code also")


# ---------------------------------------------------------------- the notes


def test_overview_and_conventions(agent):
    out = agent.ask("repo_overview")
    assert out.startswith("# sample") and "About overview" in out
    # Links between files mean nothing to an agent that only has the tools.
    assert "## Packages (for package_summary)" in out and "](packages/" not in out
    folders = out.split("(for package_summary)")[1]
    for line in folders.strip().split("\n"):
        name = line.removeprefix("- ").split(" (")[0]
        if not name.startswith("the top"):
            assert agent.ask("package_summary", package_path=name).startswith("# ")
    assert agent.ask("conventions").startswith("# Conventions")


def test_package_summary(agent):
    page = agent.ask("package_summary", package_path="web/src")
    assert page.startswith("# web/src") and "### web/src/router.ts" in page
    for same in ("web/src/", "./web/src", "web\\src", "packages/web/src.md"):
        assert agent.ask("package_summary", package_path=same) == page
    one = agent.ask("package_summary", package_path="web/src/router.ts")
    assert one.startswith("### web/src/router.ts\n\n- **Purpose:** about") and "view" not in one
    parent = agent.ask("package_summary", package_path="web")
    assert "### web/src/router.ts" in parent and "### app/" not in parent


def test_package_summary_opens_only_the_pages_of_this_wiki(agent, cfg, repos):
    wiki = render.wiki_dir(repos[0], cfg.data_dir)
    (wiki.parent / "outside.md").write_text("sesame", encoding="utf-8")
    for path in ("../overview", "../../outside", "..\\..\\outside", "packages/../../outside.md"):
        out = agent.ask("package_summary", package_path=path, error=True)
        assert "No notes on " in out and "Folders with notes: " in out and "web/src" in out
        assert "sesame" not in out


def test_long_package_pages_are_shortened(agent, monkeypatch):
    page = agent.ask("package_summary", package_path="web/src")
    monkeypatch.setattr(mcp_server, "MAX_PAGE_CHARS", 100)
    short = agent.ask("package_summary", package_path="web/src")
    assert short.startswith("# web/src")
    assert "- web/src/router.ts: about `web/src/router.ts`" in short
    assert "Key symbols" in page and "Key symbols" not in short
    assert "- web/src/router.ts: about" in agent.ask("package_summary", package_path="web")


def test_internal_api_without_entries(agent):
    assert agent.ask("internal_api").startswith("No symbol is used by enough other files")


def test_internal_api(cfg, tmp_path):
    repo = Repo(tmp_path / "shop")
    repo.commit(
        "start",
        {
            "money.py": "class Price:\n    pass\n\n\ndef round_up():\n    pass\n",
            "cart.py": "from money import Price, round_up\n\nprint(Price(), round_up())\n",
        },
    )
    config = RepoConfig(name="shop", path=repo.path, privacy="shareable")
    add_index(cfg, config)
    add_wiki(cfg, config)
    agent = Agent(cfg, [config], wiki=True)
    everything = agent.ask("internal_api")
    assert everything.startswith("# Internal API")
    assert "## Price" in everything and "## round_up" in everything
    assert agent.ask("internal_api", filter=" ") == everything
    one = agent.ask("internal_api", filter="CLASS price")
    assert one.startswith("## Price") and "`class Price`" in one and "## round_up" not in one
    assert "## round_up" in agent.ask("internal_api", filter="money.py:5")
    out = agent.ask("internal_api", filter="zebra")
    assert out.startswith("No entry contains 'zebra'. Entries: ")
    assert "Price" in out and "round_up" in out


def test_without_an_index_or_notes(cfg, sample):
    config = RepoConfig(name="sample", path=sample.path, privacy="shareable")
    agent = Agent(cfg, [config], wiki=True)
    for tool, args in (
        ("search_code", {"query": "x"}),
        ("find_symbol", {"name": "x"}),
        ("find_tests", {"files": ["x.py"]}),
    ):
        assert "repoctx index" in agent.ask(tool, error=True, **args)
    for tool in ("repo_overview", "conventions", "internal_api"):
        out = agent.ask(tool, error=True)
        assert "no notes on sample yet" in out and "search_code" in out
    assert "no notes" in agent.ask("package_summary", package_path="web", error=True)
    instructions = agent.run(lambda c: asyncio.sleep(0, c.instructions))
    assert "search_code" in instructions and "conventions" not in instructions


# ---------------------------------------------------------------- which tests to run


def test_find_tests(cfg, repos, agent):
    out = agent.ask("find_tests", files=["./app\\retry.py"])
    assert "- app/test_retry.py (uses " in out and "total_wait_ms" in out
    assert "\npython -m pytest -q app/test_retry.py\n" in out
    assert "No tests found for docs/x.md" in agent.ask("find_tests", files=["docs/x.md"])
    assert agent.ask("find_tests", files=[], error=True)
    own = repos[0].model_copy(update={"test_cmd": "make check FILES={files}"})
    out = Agent(cfg, [own]).ask("find_tests", files=["app/retry.py"])
    assert "\nmake check FILES=app/test_retry.py\n" in out


def related(tmp_path, cfg, files: dict[str, str], *paths: str) -> list[str]:
    repo = Repo(tmp_path / f"related-{len(list(tmp_path.iterdir()))}")
    repo.commit("start", files)
    config = RepoConfig(name="related", path=repo.path, privacy="shareable")
    add_index(cfg, config)
    with store.open_index(store.index_path(config, cfg.data_dir)) as con:
        return [t.path for t in related_tests.find(con, list(paths))]


def test_related_tests_go_by_name_and_by_use(tmp_path, cfg):
    files = {
        "lib/db.py": "def connect_all():\n    pass\n\ndef get():\n    pass\n",
        "lib/web.py": "def serve_page():\n    pass\n\ndef get():\n    pass\n",
        "test/test_sync.py": "import db\n\ndef test_it():\n    db.connect_all()\n",
        "test/test_web.py": "import web\n\ndef test_web():\n    web.serve_page()\n    web.get()\n",
        "test/helper.py": "import db\n\ndef setup_db():\n    db.connect_all()\n",
    }
    # test_sync.py uses the rarer name. A helper can't be run as a test.
    found = related(tmp_path, cfg, files, "lib/db.py")
    assert found[0] == "test/test_sync.py" and "test/helper.py" not in found
    assert related(tmp_path, cfg, files, "lib/web.py")[0] == "test/test_web.py"
    # A test with the same name wins, even if it uses nothing from the file.
    files = {"test/test_db.py": "def test_db():\n    pass\n"}
    assert related(tmp_path, cfg, files, "lib/db.py")[0] == "test/test_db.py"


def test_related_tests_of_several_files_count_equally(tmp_path, cfg):
    files = {
        "a/one.go": "package a\n\nfunc One() {}\n",
        "a/one_test.go": "package a\n\nfunc TestOne(t *testing.T) { One() }\n",
        "b/index.ts": "export const two = () => 2\n",
        "b/index.test.ts": "import { two } from '.'\ntwo()\n",
        "c/index.test.ts": "it('is about c', () => {})\n",
    }
    found = related(tmp_path, cfg, files, "a/one.go", "b/index.ts")
    assert sorted(found) == ["a/one_test.go", "b/index.test.ts"]


@pytest.mark.parametrize(
    ("tests", "sources", "package", "expected"),
    [
        (
            ["test/test_a.py", "test/my b.py"],
            [],
            None,
            'python -m pytest -q test/test_a.py "test/my b.py"',
        ),
        (["task_test.go"], ["errors/task.go"], None, "go test ./errors ."),
        (
            ["a.test.ts"],
            [],
            '{"devDependencies": {"vitest": "3"}}',
            "npx vitest run --coverage.enabled=false a.test.ts",
        ),
        (["a.test.js"], [], '{"dependencies": {"jest": "30"}}', "npx jest a.test.js"),
        (["a.test.ts"], [], '{"devDependencies": {"ava": "6"}}', None),
        (["a.test.ts"], [], "[1]", None),
        (["a.test.ts"], [], None, None),
        ([], ["a.py"], None, None),
    ],
)
def test_the_command_for_some_tests(tests, sources, package, expected):
    assert related_tests.command(tests, sources, lambda path: package) == expected


GO_TESTS = "func TestOne(t *testing.T) {}\n\nfunc helper() {}\n\nfunc TestTwo(t *testing.T) {}\n"


@pytest.mark.parametrize(
    ("sources", "template", "expected"),
    [
        (["api/a.go"], None, 'go test ./api ./web\ngo test -run "^(TestOne|TestTwo)$" ./it'),
        (["it/a.go"], None, "go test ./it ./web"),  # a new test would go there
        (
            ["api/a.go"],
            "go test -v {folders}",
            'go test -v ./api ./web\ngo test -v -run "^(TestOne|TestTwo)$" ./it',
        ),
        (["api/a.go"], "make t F={files}", "make t F=it/b_test.go web/c_test.go"),
    ],
)
def test_only_the_found_tests_of_a_big_folder(sources, template, expected):
    tests = ["it/b_test.go", "web/c_test.go"]
    got = related_tests.command(tests, sources, lambda p: GO_TESTS, template, big={"it"})
    assert got == expected


def test_the_command_from_repos_yaml():
    def run(template):
        return related_tests.command(["x/a_test.go"], ["y/b.go"], lambda path: None, template)

    assert run("bazel test {folders}") == "bazel test ./y ./x"
    assert run("go test ./...") == "go test ./y ./x"  # it would run everything


# ---------------------------------------------------------------- private repos


def calls(name: str) -> list[tuple[str, dict]]:
    """Every way to name a repo."""
    return [
        ("search_code", {"query": "vault", "repo": name}),
        ("read_chunk", {"path": "src/launch_codes.py", "repo": name}),
        ("read_chunk", {"chunk_id": f"{name}:1"}),
        ("read_chunk", {"chunk_id": "1", "repo": name}),
        ("find_symbol", {"name": "open_the_vault", "repo": name}),
        ("find_tests", {"files": ["src/launch_codes.py"], "repo": name}),
        ("repo_overview", {"repo": name}),
        ("package_summary", {"package_path": "src", "repo": name}),
        ("conventions", {"repo": name}),
        ("internal_api", {"repo": name}),
    ]


def test_agents_cannot_reach_a_private_repo(agent, cfg, repos):
    assert {tool for tool, _ in calls("x")} == (TOOLS | WIKI_TOOLS) - {"list_repos"}
    for (tool, args), (_, other) in zip(calls("hidden"), calls("missing"), strict=True):
        out = agent.ask(tool, error=True, **args)
        assert "not available in profile 'agents'. Available: sample" in out
        assert not any(s in out for s in SECRETS)
        # The answer doesn't tell whether there is such a repo.
        assert out.replace("hidden", "missing") == agent.ask(tool, error=True, **other)

    open_calls = [
        ("list_repos", {}),
        ("search_code", {"query": "open the vault, launch codes, sesame", "k": 20}),
        ("find_symbol", {"name": "open_the_vault"}),
        ("repo_overview", {}),
        ("internal_api", {}),
    ]
    seen = [agent.ask(tool, **args) for tool, args in open_calls[:2] + open_calls[3:]]
    seen.append(agent.run(lambda c: asyncio.sleep(0, c.instructions)))
    assert not any(s in text for text in seen for s in (*SECRETS, "hidden"))
    out = agent.ask("find_symbol", name="open_the_vault")
    assert out.startswith("No definition") and "launch_codes" not in out

    # The same calls do work in the local profile, so the private repo was there to be found.
    local = Agent(cfg, repos, privacy.Profile("local", expose_private=True), wiki=True)
    assert "sesame" in local.ask("search_code", query="vault", repo="hidden")
    assert "sesame" in local.ask("read_chunk", chunk_id="hidden:1")
    assert "[hidden] src/launch_codes.py:1" in local.ask("find_symbol", name="open_the_vault")


def test_private_repos_are_not_the_current_repo(cfg, repos):
    agent = Agent(cfg, repos, folder=repos[1].path)
    assert "hidden" not in agent.ask("list_repos")
    with pytest.raises(ValueError, match="no repos to serve"):
        Agent(cfg, [repos[1]])


def test_failures_are_not_logged_with_what_was_asked(agent, caplog, monkeypatch):
    agent.ask("search_code", query="zebra crossing", repo="hidden", error=True)
    assert "zebra" not in caplog.text and "hidden" not in caplog.text


# ---------------------------------------------------------------- which repo


def test_current_repo(cfg, repos, sample, tmp_path):
    other = Repo(tmp_path / "other")
    other.commit("start", {"b.py": "def wait():\n    return 'other'\n"})
    config = RepoConfig(name="other", path=other.path, privacy="shareable")
    add_index(cfg, config)
    both = [repos[0], config]
    worktree = tmp_path / "worktrees" / "fix"
    sample.git("worktree", "add", "-q", str(worktree))
    (worktree / "deep").mkdir()

    for folder in (sample.path, sample.path / "app", worktree, worktree / "deep"):
        assert mcp_server.current_repo(both, folder) == "sample"
        agent = Agent(cfg, both, folder=folder, wiki=True)
        assert "current repo is sample" in agent.run(lambda c: asyncio.sleep(0, c.instructions))
        assert "other" not in agent.ask("find_symbol", name="wait")
    assert mcp_server.current_repo(both, tmp_path) is None

    agent = Agent(cfg, both, folder=tmp_path, wiki=True)  # in neither of them: search both
    out = agent.ask("find_symbol", name="wait")
    assert "[sample] app/retry.py:33" in out and "[other] b.py:1" in out
    found = agent.ask("search_code", query="wait", k=20)
    assert "[sample] " in found and "[other] " in found
    assert "[" not in agent.ask("find_symbol", name="wait", repo="other")
    out = agent.ask("conventions", error=True)
    assert "Say which repo you mean: sample, other" in out


# ---------------------------------------------------------------- repoctx serve


def test_serving_a_commit_hides_what_came_later(cfg, sample):
    old = sample.git("rev-parse", "HEAD")
    sample.commit("fix", {"app/retry.py": "def the_fix():\n    pass\n", "app/new.py": "FIX = 1\n"})
    config = RepoConfig(name="sample", path=sample.path, privacy="shareable")
    add_index(cfg, config, old)
    add_wiki(cfg, config, old)
    agent = Agent(cfg, [config], commit=old, wiki=True)
    assert "class RetryPolicy" in agent.ask("read_chunk", path="app/retry.py")
    assert "no readable file" in agent.ask("read_chunk", path="app/new.py", error=True)
    assert "the_fix" not in agent.ask("search_code", query="the fix", k=20)
    assert agent.ask("find_symbol", name="the_fix").startswith("No definition")
    assert agent.ask("list_repos").count(old[:12]) == 2


@pytest.fixture
def served(monkeypatch):
    """What `repoctx serve` would serve."""
    servers = []
    create = mcp_server.create_server

    def fake(*args, **kw):
        servers.append((args, kw))
        create(*args, **kw)
        return type("Server", (), {"run": lambda self: None})()

    monkeypatch.setattr(mcp_server, "create_server", fake)
    return servers


def write_repos(folder: Path, repos: list[RepoConfig]) -> Path:
    entries = [{"name": r.name, "path": str(r.path), "privacy": r.privacy} for r in repos]
    path = folder / "repos.yaml"
    path.write_text(yaml.safe_dump({"repos": entries}), encoding="utf-8")
    return path


def test_serve_refuses_private_repos(repos, served, tmp_path):
    write_repos(tmp_path, repos)
    result = cli.invoke(app, ["serve", "--repo", "hidden"])
    assert result.exit_code == 1 and "not available in profile 'agents'" in result.output
    result = cli.invoke(app, ["serve", "--profile", "local"])
    assert result.exit_code == 1 and "expose_private" in result.output
    result = cli.invoke(app, ["serve", "--profile", "everything"])
    assert result.exit_code == 1
    assert not served

    Path("config.yaml").write_text("mcp: {expose_private: true}\n", encoding="utf-8")
    assert cli.invoke(app, ["serve", "--repo", "hidden"]).exit_code == 1 and not served
    assert cli.invoke(app, ["serve"]).exit_code == 0
    (_, registry), _ = served.pop()
    assert [r.name for r in registry.visible()] == ["sample"]
    assert cli.invoke(app, ["serve", "--profile", "local"]).exit_code == 0
    (_, registry), _ = served.pop()
    assert [r.name for r in registry.visible()] == ["sample", "hidden"]


def test_serve_one_repo_at_a_commit(cfg, repos, served, sample, tmp_path):
    write_repos(tmp_path, repos)
    head = sample.git("rev-parse", "HEAD")
    result = cli.invoke(app, ["serve", "--at", head])
    assert result.exit_code == 1 and "--at needs --repo" in result.output
    assert cli.invoke(app, ["serve", "--repo", "sample", "--at", "nope"]).exit_code == 1
    assert not served
    assert cli.invoke(app, ["serve", "--repo", "sample", "--at", head[:10]]).exit_code == 0
    kw = served.pop()[1]
    assert kw["commit"] == head and kw["wiki"] is False
    assert cli.invoke(app, ["serve", "--wiki"]).exit_code == 0 and served.pop()[1]["wiki"] is True


def test_serve_takes_config_yaml_from_the_folder_of_repos_yaml(
    repos, served, tmp_path, monkeypatch
):
    ours, theirs = tmp_path / "ours", tmp_path / "theirs"
    ours.mkdir()
    theirs.mkdir()
    repos_file = write_repos(ours, repos)
    (ours / "config.yaml").write_text("search: {mode: bm25}\n", encoding="utf-8")
    (theirs / "config.yaml").write_text("theme: just-the-docs\n", encoding="utf-8")
    monkeypatch.chdir(theirs)
    assert cli.invoke(app, ["serve", "--repos", str(repos_file)]).exit_code == 0
    (config, _), kw = served.pop()
    assert config.search.mode == "bm25" and kw["folder"] == theirs
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repos[0].path))
    monkeypatch.setenv("REPOCTX_REPOS", str(repos_file))
    assert cli.invoke(app, ["serve"]).exit_code == 0
    assert served.pop()[1]["folder"] == repos[0].path


def test_serve_over_stdio(repos, tmp_path):
    """The real program, started like a coding agent starts it."""
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    (folder / "config.yaml").write_text("- not ours\n", encoding="utf-8")
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "repoctx", "serve", "--repos", str(write_repos(tmp_path, repos))],
        env={"REPOCTX_DATA_DIR": str(tmp_path / "data"), "CLAUDE_PROJECT_DIR": str(repos[0].path)},
        cwd=folder,
    )

    async def main():
        async with Client(server) as client:
            found = await client.call_tool("find_symbol", {"name": "RetryPolicy"})
            denied = await client.call_tool("find_tests", {"files": ["a.py"], "repo": "hidden"})
            return client.instructions, found.content[0].text, denied.is_error

    instructions, found, denied = asyncio.run(main())
    assert "current repo is sample" in instructions and "hidden" not in instructions
    assert found.startswith("app/retry.py:") and denied
