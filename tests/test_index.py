import os
import shutil
import sqlite3
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from repoctx.cli import app
from repoctx.config import RepoConfig, SearchConfig
from repoctx.index import store, symbols, walker
from repoctx.index.chunker import MAX_LINES, WINDOW_LINES, parse_file
from repoctx.index.terms import split_identifier, terms_for
from repoctx.search import bm25, hybrid
from repoctx.search.hits import Hit
from tests.gitrepo import Repo

FIXTURE = Path(__file__).parent / "fixtures" / "sample_repo"
cli = CliRunner()


def chunks_of(rel: str):
    p = FIXTURE / rel
    return parse_file(p.read_bytes(), walker.EXTENSIONS[p.suffix][1]).chunks


def ranges(rel: str) -> dict[str, tuple[int, int, str]]:
    return {c.symbol: (c.start_line, c.end_line, c.kind) for c in chunks_of(rel) if c.symbol}


@pytest.fixture
def sample(tmp_path) -> Repo:
    repo = Repo(tmp_path / "sample")
    shutil.copytree(FIXTURE, repo.path, dirs_exist_ok=True)
    repo.commit("start", {})
    return repo


def config_for(repo: Repo, **kw) -> RepoConfig:
    return RepoConfig(**{"name": "sample", "path": repo.path, "privacy": "shareable", **kw})


def build(repo: RepoConfig, tmp_path: Path, *, full=False, commit=None) -> store.IndexStats:
    path = store.index_path(repo, tmp_path / "data", commit)
    return store.build_index(repo, path, commit=commit, full=full)


def find(repo: RepoConfig, tmp_path: Path, query: str, k=5, commit=None, **cfg) -> list[Hit]:
    with store.open_index(store.index_path(repo, tmp_path / "data", commit)) as con:
        return hybrid.search(con, query, k, SearchConfig(mode="bm25", **cfg))


# ---------------------------------------------------------------- terms


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("parseHTTPResponse", "parse http response"),
        ("retry_backoff_ms", "retry backoff ms"),
        ("TrieRouter", "trie router"),
        ("MAX_BODY_SIZE", "max body size"),
        ("sha256sum", "sha 256 sum"),
        ("__init__", "init"),
        ("x", "x"),
        ("größeÄndern", "gr öß e ä ndern"),
    ],
)
def test_split_identifier(name, words):
    assert " ".join(split_identifier(name)) == words


def test_terms_add_path_words_and_only_split_compound_names():
    assert terms_for("foo(maxBodySize)", "src/bodyLimit/index.ts").split() == (
        ["src", "body", "limit", "index", "max", "body", "size"]
    )


# ---------------------------------------------------------------- chunks


def test_python_chunks():
    assert ranges("app/retry.py") == {
        "RetryError": (14, 16, "class"),
        "RetryPolicy": (19, 41, "class"),
        "RetryPolicy.__init__": (24, 26, "method"),
        "RetryPolicy.total_wait_ms": (28, 30, "method"),
        "RetryPolicy.wait": (32, 37, "method"),
        "RetryPolicy.Stats": (39, 41, "class"),
        "RetryPolicy.Stats.record": (40, 41, "method"),
        "default_policy": (44, 49, "function"),
        "fetch_with_retry": (52, 56, "function"),
    }
    by_symbol = {c.symbol: c for c in chunks_of("app/retry.py")}
    outline = by_symbol["RetryPolicy"].text
    assert "How often to retry" in outline and "total_wait_ms(self) -> int: ..." in outline
    assert "attempt: int,\n    ) -> None: ..." in outline
    assert "time.sleep" not in outline and "self.ok = ok" not in outline
    wait = by_symbol["RetryPolicy.wait"].text
    assert wait.startswith("class RetryPolicy:\n    # Waits longer") and "time.sleep" in wait


def test_go_chunks():
    assert ranges("server/server.go") == {
        "Server": (17, 20, "struct"),
        "Middleware": (23, 24, "type"),
        "Store": (26, 28, "interface"),
        "ParseHTTPHeader": (31, 34, "function"),
        "Server.Handle": (36, 39, "method"),
        "cache.Get": (41, 43, "method"),
    }


def test_typescript_chunks():
    assert ranges("web/src/router.ts") == {
        "METHODS": (4, 5, "module"),
        "Route": (7, 9, "interface"),
        "Params": (11, 11, "type"),
        "joinPath": (13, 16, "function"),
        "parse": (18, 22, "function"),  # with its overloads
        "TrieRouter": (24, 39, "class"),
        "TrieRouter.add": (30, 32, "method"),
        "TrieRouter.match": (34, 36, "method"),
        "TrieRouter.#insert": (38, 38, "method"),
        "Internal.secretSauce": (42, 42, "function"),
        "Mode": (45, 47, "enum"),
        "default": (49, 51, "function"),
    }
    assert ranges("web/src/view.tsx") == {"Page": (1, 3, "function")}
    assert ranges("web/src/setup.js") == {"install": (1, 3, "function")}


def test_module_code_keeps_constants_but_not_imports_or_licenses():
    module = [c for c in chunks_of("app/retry.py") if c.kind == "module"]
    assert [d.name for c in module for d in c.definitions] == [
        "DEFAULT_ATTEMPTS",
        "BACKOFF_BY_NAME",
    ]
    assert not any("import " in c.text for c in module)
    licensed = parse_file(b"# Copyright X\n# Permission is hereby granted\n\nx = 1\n", "python")
    assert [c.text for c in licensed.chunks] == [
        "# Copyright X\n# Permission is hereby granted\n\nx = 1"
    ]
    source = b"# Copyright X\n# All rights\n\nimport os\n\ndef f():\n    pass\n"
    header = parse_file(source, "python")
    assert [c.symbol for c in header.chunks] == ["f"]


def test_long_functions_are_split_at_blank_lines():
    body = "".join("    x = 1\n" * 39 + "\n" for _ in range(7))
    chunks = parse_file(f"def big():\n{body}".encode(), "python").chunks
    assert [(c.start_line, c.end_line, c.part) for c in chunks] == [
        (1, 80, 0),
        (82, 200, 1),
        (202, 280, 2),
    ]
    assert all(c.symbol == "big" and c.end_line - c.start_line < MAX_LINES for c in chunks)
    assert chunks[1].text.startswith("def big():\n...\n    x = 1")
    assert [len(c.definitions) for c in chunks] == [1, 0, 0]


def test_files_without_symbols_use_overlapping_windows():
    chunks = parse_file(b"call(1)\n" * 200, "typescript").chunks
    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 80), (71, 150), (141, 200)]
    assert chunks[0].kind == "window" and WINDOW_LINES == 80


def test_odd_input_does_not_break_the_parser():
    assert parse_file(b"", "python").chunks == []
    assert parse_file(b"\n\n", "go").chunks == []
    crlf = parse_file(b"def f():\r\n    return 1\r\n\r\ndef g(): pass\r\n", "python").chunks
    assert [(c.symbol, c.start_line, c.end_line) for c in crlf] == [("f", 1, 2), ("g", 4, 4)]
    assert "\r" not in crlf[0].text
    broken = parse_file(b"def ok():\n    pass\n\nclass (:\n  \xff\xfe\n", "python")
    assert broken.has_errors and any("def ok" in c.text for c in broken.chunks)


# ---------------------------------------------------------------- choosing files


def test_walker_skips_what_should_not_be_indexed(sample):
    sample.commit(
        "more",
        {
            "web/data.js": "x=" + "1," * 2000,
            "web/big.js": "// line\n" * 130_000,
            "web/bin.js": "a\0b",
        },
    )
    (sample.path / "untracked.py").write_text("secret = 1\n")
    listing = walker.Source(sample.path, []).list()
    paths = {e.path for e in listing.entries}
    assert "untracked.py" not in paths and "docs/index.md" not in paths
    assert not any(p.startswith("vendor/") for p in paths) and "web/app.min.js" not in paths
    assert listing.skipped["too large"] == 1 and listing.skipped["vendored"] == 1
    go_only = walker.Source(sample.path, ["go"]).list()
    assert {e.path for e in go_only.entries} == {"server/server.go", "server/zz_generated.go"}
    assert walker.content_skip_reason(b"a\0b") == "binary"
    assert walker.content_skip_reason(b"x=" + b"1," * 2000) == "minified"
    assert walker.content_skip_reason(b"// Code generated by x. DO NOT EDIT.\n") == "generated"
    mention = b"# explains that Code generated by X says DO NOT EDIT"
    assert walker.content_skip_reason(mention) is None


def test_walker_never_follows_links(sample):
    oid = sample.git("hash-object", "-w", "app/retry.py")
    sample.git("update-index", "--add", "--cacheinfo", f"120000,{oid},link.py")
    sample.git("commit", "-q", "-m", "link")
    for commit in (None, "HEAD"):
        listing = walker.Source(sample.path, [], commit).list()
        assert "link.py" not in {e.path for e in listing.entries}
        assert listing.skipped["link"] == 1


# ---------------------------------------------------------------- the index


def test_search_finds_split_names_and_ranks_code_over_tests(sample, tmp_path):
    repo = config_for(sample)
    stats = build(repo, tmp_path)
    assert stats.mode == "full" and stats.files == 6 and stats.skipped["generated"] == 1
    top = find(repo, tmp_path, "Where do we parse an HTTP header?")[0]
    assert (top.path, top.symbol) == ("server/server.go", "ParseHTTPHeader")
    assert (top.start_line, top.end_line) == (31, 34)
    hits = find(repo, tmp_path, "default_policy")
    assert hits[0].path == "app/retry.py"
    assert "app/test_retry.py" in {h.path for h in hits}
    assert find(repo, tmp_path, "waiting")[0].symbol == "RetryPolicy.wait"  # stemming


@pytest.mark.parametrize("query", ['"', "a AND (", "NEAR(x, 2)", "text:*", "-", "", "how does it"])
def test_search_treats_queries_as_plain_words(sample, tmp_path, query):
    repo = config_for(sample)
    build(repo, tmp_path)
    find(repo, tmp_path, query)  # must not raise


def test_one_file_cannot_fill_the_results(sample, tmp_path):
    repo = config_for(sample)
    build(repo, tmp_path)
    files = [h.path for h in find(repo, tmp_path, "retry policy attempts", k=10)]
    assert files.count("app/retry.py") == 2
    more = find(repo, tmp_path, "retry policy attempts", k=10, max_per_file=9)
    assert [h.path for h in more].count("app/retry.py") > 2


def test_query_terms():
    assert bm25.query_terms("How does the parseBody() cache work?") == [
        "parsebody",
        "parse",
        "body",
        "cache",
        "work",
    ]


def snapshot(path: Path) -> list[tuple]:
    con = sqlite3.connect(path)
    try:
        rows = con.execute(
            "SELECT f.path, f.sha256, c.start_line, c.end_line, c.symbol, c.text, c.part"
            " FROM chunks c JOIN files f ON f.id = c.file_id ORDER BY 1, 3, 4, 5"
        ).fetchall()
        names = con.execute("SELECT name, qualified, line FROM definitions ORDER BY 1, 2, 3")
        counts = con.execute(
            "SELECT f.path, i.name, i.count FROM identifiers i JOIN files f ON f.id = i.file_id"
            " ORDER BY 1, 2"
        )
        fts = con.execute("SELECT count(*) FROM chunks_fts").fetchone()
        return [*rows, *names.fetchall(), *counts.fetchall(), fts]
    finally:
        con.close()


def test_update_reads_only_what_changed_and_matches_a_full_index(sample, tmp_path):
    repo = config_for(sample)
    path = store.index_path(repo, tmp_path / "data")
    build(repo, tmp_path)
    assert build(repo, tmp_path).parsed == 0

    retry = sample.path / "app/retry.py"
    retry.write_text(retry.read_text().replace("fetch_with_retry", "download_again"))
    (sample.path / "web/src/setup.js").unlink()
    os.utime(sample.path / "server/server.go", (1, 1))  # touched, same content
    sample.write("app/new_file.py", "def brand_new():\n    return 1\n")
    sample.git("add", "-A")
    stats = build(repo, tmp_path)
    assert (stats.mode, stats.parsed, stats.removed) == ("update", 2, 1)
    assert find(repo, tmp_path, "download_again")[0].symbol == "download_again"
    assert find(repo, tmp_path, "brand new")[0].path == "app/new_file.py"
    assert all(h.symbol != "fetch_with_retry" for h in find(repo, tmp_path, "fetch_with_retry"))
    assert all(h.path != "web/src/setup.js" for h in find(repo, tmp_path, "install app"))

    updated = snapshot(path)
    build(repo, tmp_path, full=True)
    assert snapshot(path) == updated


def test_a_failed_index_run_leaves_the_old_index_alone(sample, tmp_path, monkeypatch):
    repo = config_for(sample)
    build(repo, tmp_path)
    before = snapshot(store.index_path(repo, tmp_path / "data"))
    calls = []

    def boom(*args):
        calls.append(args)
        if len(calls) == 3:
            raise RuntimeError("boom")
        return parse_file(*args)

    monkeypatch.setattr(store, "parse_file", boom)
    with pytest.raises(RuntimeError, match="boom"):
        build(repo, tmp_path, full=True)
    assert snapshot(store.index_path(repo, tmp_path / "data")) == before


def test_new_settings_or_versions_rebuild_the_index(sample, tmp_path, monkeypatch):
    build(config_for(sample), tmp_path)
    assert build(config_for(sample, languages=["go"]), tmp_path).mode == "full"
    monkeypatch.setattr(store, "CHUNKER_VERSION", 999)
    repo = config_for(sample, languages=["go"])
    with pytest.raises(store.IndexUnavailable, match="another version"):
        find(repo, tmp_path, "x")
    assert build(repo, tmp_path).mode == "full"


def test_index_of_a_commit_is_separate_and_ignores_the_working_tree(sample, tmp_path):
    repo = config_for(sample)
    old = sample.git("rev-parse", "HEAD")
    sample.commit("later", {"app/later.py": "def added_later():\n    pass\n"})
    build(repo, tmp_path)
    build(repo, tmp_path, commit=old)
    assert find(repo, tmp_path, "added later")[0].path == "app/later.py"
    assert all(h.path != "app/later.py" for h in find(repo, tmp_path, "added later", commit=old))
    assert sample.git("worktree", "list").count("\n") == 0 and not sample.git("status", "-s")


def test_find_symbol_and_most_used(sample, tmp_path):
    repo = config_for(sample)
    build(repo, tmp_path)
    with store.open_index(store.index_path(repo, tmp_path / "data")) as con:
        assert [(h.path, h.line) for h in symbols.find_symbol(con, "wait")] == [
            ("app/retry.py", 33)
        ]
        assert symbols.find_symbol(con, "RetryPolicy.wait") == symbols.find_symbol(con, "wait")
        assert symbols.find_symbol(con, "Server.wait") == []
        used = {u.name: u for u in symbols.most_used(con)}
    # test_retry.py also uses default_policy, but tests aren't counted
    assert (used["default_policy"].references, used["default_policy"].files) == (1, 1)
    assert used["DEFAULT_ATTEMPTS"].references == 2


# ---------------------------------------------------------------- command line and privacy


@pytest.fixture
def two_repos(sample, tmp_path):
    secret = Repo(tmp_path / "hidden")
    secret.commit(
        "start", {"src/launch_codes.py": "def open_the_vault():\n    return 'swordfish'\n"}
    )
    repos = [
        {"name": "sample", "path": str(sample.path), "privacy": "shareable"},
        {"name": "hidden", "path": str(secret.path), "privacy": "private"},
    ]
    Path("repos.yaml").write_text(yaml.safe_dump({"repos": repos}), encoding="utf-8")
    return secret


def test_cli_index_update_and_search(two_repos):
    assert "run `repoctx index" in cli.invoke(app, ["search", "x"]).output
    out = cli.invoke(app, ["index", "sample"])
    assert out.exit_code == 0 and "sample (working tree): 6 files" in out.output
    assert "0 files read" in cli.invoke(app, ["update", "sample"]).output
    out = cli.invoke(app, ["search", "parse http header", "-r", "sample", "-k", "2", "--full"])
    assert "1. server/server.go:31-34  ParseHTTPHeader (function)" in out.output
    assert "func ParseHTTPHeader(line string)" in out.output and " 3. " not in out.output
    assert "1. sample:server/server.go" in cli.invoke(app, ["search", "parse http header"]).output
    assert cli.invoke(app, ["index", "nope"]).exit_code == 1


def test_private_repos_are_indexed_without_printing_anything_about_them(two_repos):
    out = cli.invoke(app, ["index", "hidden"])
    assert out.exit_code == 0 and "1 files, 1 chunks" in out.output
    assert not any(s in out.output for s in ("launch_codes", "vault", "swordfish", "src/"))
    assert (Path(os.environ["REPOCTX_DATA_DIR"]) / "private/hidden/index.sqlite").exists()


def test_private_repos_never_show_up_in_a_search_by_an_agent(two_repos):
    for name in ("sample", "hidden"):
        cli.invoke(app, ["index", name])
    for args in (["-r", "hidden"], ["-r", "hidden", "--full"], [], ["--full"]):
        out = cli.invoke(app, ["search", "open the vault swordfish", *args])
        assert not any(s in out.output for s in ("launch_codes", "return 'swordfish'", "def open"))
    denied = cli.invoke(app, ["search", "vault", "-r", "hidden"])
    unknown = cli.invoke(app, ["search", "vault", "-r", "nope"])
    assert denied.exit_code == unknown.exit_code == 1
    assert denied.output.replace("hidden", "nope") == unknown.output
    # The local profile needs its second key in config.yaml.
    assert cli.invoke(app, ["search", "vault", "--profile", "local"]).exit_code == 1
    Path("config.yaml").write_text("mcp: {expose_private: true}\n", encoding="utf-8")
    assert "launch_codes" not in cli.invoke(app, ["search", "vault"]).output
    assert "launch_codes" in cli.invoke(app, ["search", "vault", "--profile", "local"]).output


def test_errors_about_private_repos_give_no_details(two_repos, monkeypatch):
    def boom(*args):
        raise RuntimeError("cannot parse src/launch_codes.py: 'swordfish'")

    monkeypatch.setattr(store, "parse_file", boom)
    out = cli.invoke(app, ["index", "hidden"])
    assert out.exit_code == 1 and "RuntimeError" in out.output
    assert "launch_codes" not in out.output and "swordfish" not in out.output
    assert "launch_codes" in cli.invoke(app, ["index", "sample"]).output
