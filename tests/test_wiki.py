import json
import re
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from typer.testing import CliRunner

from repoctx import headless, privacy
from repoctx.cli import app
from repoctx.config import (
    EvalConfig,
    RepoConfig,
    ThroughputAssumptions,
    WikiConfig,
    load_config,
    load_repos,
)
from repoctx.costs import CostLedger
from repoctx.index import store, walker
from repoctx.wiki import build, claude_job, modal_job, plan, render, select, source
from repoctx.wiki.prompts import Prompt
from repoctx.wiki.validate import MARK, Checker, bullets
from tests.gitrepo import Repo

cli = CliRunner()

FILES = {
    "README.md": '<p align="center"><img src="logo.svg"></p>\n\n# Shop\n\nSells things.\n',
    "pyproject.toml": '[tool.pytest.ini_options]\naddopts = "--strict-markers"\n',
    "shop/cart.py": (
        "from shop.money import Price\n\n\nclass Cart:\n"
        "    def total(self) -> Price:\n        return Price(1)\n"
    ),
    "shop/money.py": (
        "class Price:\n    def __init__(self, amount: int):\n        self.amount = amount\n\n\n"
        "def _hidden():\n    pass\n"
    ),
    "shop/cli.py": (
        "import logging\n\nfrom shop.cart import Cart\nfrom shop.money import Price\n\n"
        'log = logging.getLogger("shop")\n\n\ndef main():\n    log.info("started")\n'
        "    print(Cart().total(), Price(2))\n"
    ),
    "tests/test_cart.py": "from shop.cart import Cart\n\n\ndef test_total():\n    assert Cart()\n",
}


def count(text: str) -> int:
    return len(text) // 4 + 1


def view_of(path: Path, commit: str | None = None, languages=("python", "go", "ts")) -> source.View:
    repo = RepoConfig(name="shop", path=path, privacy="shareable", languages=list(languages))
    index = path.parent / f"index-{commit}.sqlite"
    store.build_index(repo, index, commit=commit, full=True)
    with store.open_index(index) as con:
        return source.load_view("shop", walker.Source(path, repo.languages, commit), con)


@pytest.fixture
def shop(tmp_path):
    repo = Repo(tmp_path / "shop")
    repo.commit("start", FILES)
    return repo


def answer(p: Prompt) -> str:
    """A stand-in for the model, which also makes things up."""
    kind, _, what = p.id.partition(":")
    if kind == "file":
        return f"- **Purpose:** about `{what}`.\n- **Key symbols:** `Price`, `inventedName`."
    if kind == "api":
        numbers = re.findall(r"^(\d+)\. `(\w+)`", p.user, re.MULTILINE)
        return "\n".join(f"{n}. Purpose of {name}." for n, name in numbers)
    if kind == "conventions" and what:
        return (
            "- Loggers are named after the package (`shop/cli.py:6`, `shop/cli.py:999`)\n"
            "- Everything is cached (`shop/cache.py:1`)\n- Uses good names"
        )
    if kind == "conventions":
        return "## Logging\n- Use `getLogger` (`shop/cli.py:6`)\n- Be kind"
    return f"About {kind}: `Cart.total` and `Cart.refund`."


# ---------------------------------------------------------------- what goes in


def test_small_folders_are_described_with_the_one_above():
    files = ["a/x/1.py", "a/y/z/1.py", "a/y/z/2.py", "a/y/z/3.py", "a/1.py", "a/2.py", "b/c/1.py"]
    assert select.packages(files) == {
        "": ["b/c/1.py"],
        "a": ["a/1.py", "a/2.py", "a/x/1.py"],
        "a/y/z": ["a/y/z/1.py", "a/y/z/2.py", "a/y/z/3.py"],
    }


def test_a_commit_is_described_without_anything_newer(shop):
    first = shop.git("rev-parse", "HEAD")
    shop.commit("later", {"shop/later.py": "def later(): pass\n", "README.md": "# Later\n"})
    old, new = view_of(shop.path, first), view_of(shop.path)
    assert "shop/later.py" in new.paths and "Later" in new.readme and new.commit != first
    assert "shop/later.py" not in old.paths and "later" not in old.where
    assert old.readme.strip() == "# Shop\n\nSells things." and old.commit == first
    assert "--strict-markers" in old.build_files["pyproject.toml"]


def test_api_symbols_come_with_a_real_use(shop):
    symbols = {s.definition.name: s for s in select.api_symbols(view_of(shop.path))}
    assert symbols["Price"].files == 2 and symbols["Price"].usage == "shop/cart.py:6"
    assert symbols["Cart"].usage_line == "print(Cart().total(), Price(2))"  # not in the test
    assert symbols["Cart"].signature == "class Cart"
    assert "_hidden" not in symbols and "main" not in symbols


def test_api_symbols_with_the_same_name_follow_the_import(tmp_path):
    repo = Repo(tmp_path / "web")
    repo.commit(
        "start",
        {
            "src/context.ts": "export class Context {}\n",
            "src/jsx/context.ts": "export type Other = 1\n",
            "src/jsx/provider.ts": "export type Context<T> = {\n  value: T\n}\n",
            "src/app.ts": "import { Context } from './context'\n\nconst c = new Context()\n",
            "src/view.ts": "import type { Context } from './jsx/provider'\nlet x: Context<1>\n",
            "pkg/a.go": "package pkg\n\nfunc Open(\n\tname string,\n) error { return nil }\n",
            "cmd/main.go": 'package main\n\nimport "x/pkg"\n\nfunc main() { pkg.Open("a") }\n',
        },
    )
    found = {
        (s.definition.path, s.usage, s.signature) for s in select.api_symbols(view_of(repo.path))
    }
    assert found == {
        ("src/context.ts", "src/app.ts:3", "export class Context {}"),
        ("src/jsx/provider.ts", "src/view.ts:2", "export type Context<T>"),
        ("pkg/a.go", "cmd/main.go:5", "func Open( name string, ) error { return nil }"),
    }


def test_long_files_are_split_between_lines():
    text = "\n".join(f"line {i} " + "x" * (i % 50) for i in range(400)) + "\n" + "y" * 9000
    parts = build.split(text, count, 200)
    assert len(parts) > 10 and all(count(p) <= 210 for p in parts)
    whole, huge = "\n".join(parts).rsplit("\n", 1)
    assert whole == text.rpartition("\n")[0] and set(huge) == {"y"}
    assert build.split("short", count, 200) == ["short"]


# ---------------------------------------------------------------- checking what comes out


@pytest.mark.parametrize(
    ("span", "scope", "found"),
    [
        ("Price", None, "code"),
        ("Cart.total", None, "code"),
        ("Cart.total()", None, "code"),
        ("Cart.refund", None, None),
        ("inventedName", None, None),
        ("shop/cart.py", None, "code"),
        ("shop/", None, "code"),
        ("shop/basket.py", None, None),
        ("cart.py", None, None),
        ("shop/cart.py:4", None, "code"),
        ("shop/cart.py:4-6", None, "code"),
        ("shop/cart.py:2", None, None),  # an empty line
        ("shop/cart.py:7", None, None),
        ("shop/*.py", None, "code"),
        ("Pri…", None, "code"),
        ("Basket...", None, None),
        ("--strict-markers", None, "text"),
        ("--strict-marker-names", None, None),
        ("shop.money", "shop/cart.py", "code"),
        ("getLogger", "shop/cart.py", None),  # real, but not in that file
        ("getLogger", "shop/cli.py", "code"),
        ("_hidden amount", None, "code"),
        ("getLogger _hidden", None, None),  # both real, but never in one file
        ("None", None, ""),
        ("return 1", None, ""),
        ("->", None, ""),
    ],
)
def test_names_are_looked_up_in_the_code(shop, span, scope, found):
    assert Checker(view_of(shop.path)).find(span, scope) == found


def test_file_names_and_commands_as_people_write_them(tmp_path):
    repo = Repo(tmp_path / "shop")
    build_file = "version: '3'\ntasks:\n  lint:\n    cmds:\n      - ruff check\n"
    repo.commit("start", {**FILES, "Taskfile.yml": build_file})
    checker = Checker(view_of(repo.path))
    assert checker.find("cart.py", folder="shop") == "code"
    assert checker.find("basket.py", folder="shop") is None
    assert checker.find("cart.py", folder="tests") is None
    assert checker.find("task lint") == "text" and checker.find("task deploy") is None


def test_unknown_names_are_marked_and_counted(shop):
    text, r = Checker(view_of(shop.path)).mark("Uses `Price`, `None`, `--strict-markers`, `Nope`.")
    assert text == f"Uses `Price`, `None`, `--strict-markers`, `Nope` {MARK}."
    assert (r.checked, r.in_code, r.in_text, r.unverified) == (3, 1, 1, ["Nope"])
    assert r.ratio == pytest.approx(2 / 3)


def test_claims_without_a_real_source_are_dropped(shop):
    checker = Checker(view_of(shop.path))
    kept, dropped = checker.supported(answer(Prompt("conventions:1", "", 1, "")))
    assert dropped == 2 and len(kept) == 1
    assert "`shop/cli.py:6`" in kept[0] and "999" not in kept[0]
    assert bullets("# T\n- a\n  b\n\ntext\n* c") == ["- a b", "- c"]


# ---------------------------------------------------------------- building


def test_later_rounds_only_see_checked_answers(shop, tmp_path):
    rounds: list[dict[str, Prompt]] = []

    def generate(prompts):
        rounds.append({p.id: p for p in prompts})
        return {p.id: answer(p) for p in prompts}

    wiki = build.Builder(view_of(shop.path), WikiConfig(), count).build(generate)
    assert [sorted({i.split(":")[0] for i in r}) for r in rounds] == [
        ["api", "conventions", "file"],
        ["conventions", "package"],
        ["agents", "overview"],
    ]
    assert "file:tests/test_cart.py" not in rounds[0]
    # An example in the prompt could be copied into the answer.
    assert "1. " not in rounds[0]["api:1"].user.split("\n\n")[0]
    assert f"`inventedName` {MARK}" in rounds[1]["package:shop"].user
    merged = rounds[1]["conventions"].user
    assert "Loggers are named" in merged and "cached" not in merged and "good names" not in merged
    assert (
        "Sells things" in rounds[2]["overview"].user
        and "logo.svg" not in rounds[2]["overview"].user
    )
    assert "--strict-markers" in rounds[2]["agents"].user

    docs = render.documents(wiki, "some/model")
    assert set(docs) == {
        "overview.md", "conventions.md", "api.md", "packages/shop.md", "AGENTS.draft.md",
    }  # fmt: skip
    assert "Purpose of Price." in docs["api.md"][0] and "`shop/cart.py:6`" in docs["api.md"][0]
    assert "### shop/cart.py" in docs["packages/shop.md"][0]
    assert f"`Cart.refund` {MARK}" in docs["overview.md"][0]
    assert f"Be kind ({MARK}: no valid source)" in docs["conventions.md"][0]
    r = docs["conventions.md"][1]
    assert (r.claims, r.uncited) == (2, 1)

    out = tmp_path / "wiki"
    render.write(out, docs, {})
    (out / "packages" / "gone.md").write_text("from an earlier version", encoding="utf-8")
    render.write(out, docs, {"commit": "x"})
    assert not (out / "packages" / "gone.md").exists() and not list(tmp_path.glob("wiki.new"))
    checks = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    assert checks["documents"]["overview.md"]["unverified"] == ["Cart.refund"]
    assert 0 < checks["total"] < 1


def test_answers_are_cleaned():
    assert build.clean("<think>\nhm\n</think>\n\n- a") == "- a"
    assert build.clean("```markdown\n- a\n```") == "- a"


# ---------------------------------------------------------------- planning


def test_the_plan_never_underestimates_the_prompts(shop, tmp_path):
    view, cfg, speed = view_of(shop.path), WikiConfig(), ThroughputAssumptions()
    planner = plan.Planner(count, build.Answers(tmp_path / "a.sqlite", cfg), speed)
    build.Builder(view, cfg, count).build(planner)
    real = []

    def generate(prompts):
        real.append(sum(count(p.system) + count(p.user) for p in prompts))
        return {p.id: answer(p) for p in prompts}

    build.Builder(view, cfg, count).build(generate)
    assert len(planner.rounds) == len(real) == 3 == planner.calls
    assert all(r.tokens_in >= n for r, n in zip(planner.rounds, real, strict=True))
    assert planner.seconds > speed.startup_seconds and planner.timeout >= plan.MIN_TIMEOUT_S


def test_a_long_round_is_sent_in_several_calls():
    speed = ThroughputAssumptions(prefill_tokens_per_s=1000, decode_tokens_per_s=1)
    prompts = [Prompt(str(i), "x", 500, "s") for i in range(5)]
    assert [len(c) for c in plan.calls(prompts, count, speed)] == [2, 2, 1]


def test_saved_answers_depend_on_model_and_prompt(tmp_path):
    p, other = Prompt("a", "text", 5, ""), Prompt("a", "changed text", 5, "")
    claude, modal = WikiConfig(writer="claude"), WikiConfig(writer="modal")

    def saved(cfg, prompt=p):
        return build.Answers(tmp_path / "a.sqlite", cfg).get([prompt])

    for cfg, name in ((claude, "claude_model"), (modal, "model_id")):
        assert not saved(cfg)
        build.Answers(tmp_path / "a.sqlite", cfg).put([(p, name)])
        assert saved(cfg) == {"a": name} and not saved(cfg, other)
        assert not saved(cfg.model_copy(update={name: "x/y"}))


# ---------------------------------------------------------------- the command: budget and privacy


@pytest.fixture
def remote(monkeypatch):
    asked = []

    @contextmanager
    def session(cfg, timeout, max_calls):
        measured = modal_job.Measured(load_seconds=5, seconds=3, tokens_in=10, tokens_out=4)

        def ask(prompts):
            asked.append(prompts)
            return [answer(p) for p in prompts]

        yield ask, measured

    monkeypatch.setattr(modal_job, "session", session)
    monkeypatch.setattr(plan, "load_counter", lambda cfg: count)
    return asked


@pytest.fixture
def repos(shop, tmp_path):
    secret = Repo(tmp_path / "hidden")
    secret.commit("start", {"src/launch_codes.py": "def open_the_vault():\n    return 'sesame'\n"})
    entries = [
        {"name": "shop", "path": str(shop.path), "privacy": "shareable"},
        {"name": "hidden", "path": str(secret.path), "privacy": "private"},
    ]
    Path("repos.yaml").write_text(yaml.safe_dump({"repos": entries}), encoding="utf-8")
    return shop


def run(*args, code=0, writer="modal"):
    chosen = ["--writer", writer] if writer else []
    result = cli.invoke(app, ["wiki", "build", *args, *chosen])
    assert result.exit_code == code, result.output
    return result.output


def jobs():
    return CostLedger(load_config(None).costs_path).jobs()


def test_dry_run_shows_the_cost_and_starts_nothing(repos, remote):
    out = run("shop", "--dry-run")
    assert "3 source files in 1 packages" in out and "Estimate: job=wiki:shop gpu=L40S" in out
    assert "nothing started" in out and not remote and not jobs()


def test_build_asks_first_is_logged_and_writes_the_pages(repos, remote):
    assert "Start the job?" in run("shop", code=1)
    assert not remote and not jobs()
    out = run("shop", "--yes")
    assert len(remote) == 3 and "5 pages in" in out and "1 of 2 have a valid source line" in out
    [job] = jobs()
    assert (job.job, job.gpu, job.status) == ("wiki:shop", "L40S", "completed")
    folder = load_config(None).data_dir / "shareable" / "shop" / "wiki-by-modal"
    assert (folder / "AGENTS.draft.md").exists()
    info = json.loads((folder / "info.json").read_text(encoding="utf-8"))
    assert info["measured"]["tokens_in"] == 10 and info["commit"] == repos.git("rev-parse", "HEAD")

    assert "costs nothing" in run("shop", "--dry-run")
    run("shop", "--yes")
    assert len(remote) == 3 and len(jobs()) == 1  # everything was saved


def test_unchanged_files_are_summarised_once(repos, remote):
    first = repos.git("rev-parse", "HEAD")
    repos.commit("later", {"shop/later.py": "def later():\n    return 1\n"})
    run("shop", "--at", first, "--yes")
    remote.clear()
    out = run("shop", "--yes")
    assert "saved earlier" in out
    assert [p.id for p in remote[0] if p.id.startswith("file:")] == ["file:shop/later.py"]
    data = load_config(None).data_dir / "shareable" / "shop"
    assert (data / f"wiki-{first[:12]}-by-modal").is_dir() and (data / "wiki-by-modal").is_dir()


def test_only_describes_one_folder(repos, remote):
    repos.commit("more", {"api/a.py": "def a():\n    return 1\n"})
    assert "1 source files" in run("shop", "--only", "api", "--yes")
    assert (load_config(None).data_dir / "shareable" / "shop" / "wiki-only-api-by-modal").is_dir()
    assert "Nothing to describe" in run("shop", "--only", "nope", code=1)


@pytest.mark.parametrize("budget", ["max_job_usd: 0.01", "max_total_usd: 0.01"])
def test_build_over_budget_is_refused(repos, remote, budget):
    Path("config.yaml").write_text(f"budget: {{{budget}}}\n", encoding="utf-8")
    assert "Refused" in run("shop", "--yes", code=2)
    assert not remote and not jobs()


def test_a_failed_build_is_logged_and_continues_later(repos, remote, monkeypatch):
    real = modal_job.session

    @contextmanager
    def dies(cfg, timeout, max_calls):
        with real(cfg, timeout, max_calls) as (ask, measured):

            def once(prompts):
                if remote:
                    raise RuntimeError("container died")
                return ask(prompts)

            yield once, measured

    monkeypatch.setattr(modal_job, "session", dies)
    assert "container died" in run("shop", "--yes", code=1)
    assert jobs()[0].status == "failed"
    monkeypatch.setattr(modal_job, "session", real)
    run("shop", "--yes")
    assert not any(p.id.startswith("file:") for call in remote[1:] for p in call)


def test_private_repos_are_described_without_leaking_anything(repos, remote, monkeypatch):
    leaks = ("launch_codes", "vault", "sesame", "src/")
    out = run("hidden", code=1)
    assert "PRIVATE repo" in out and not remote and not any(s in out for s in leaks)
    out = run("hidden", "--yes")
    assert not any(s in out for s in leaks)
    ledger = load_config(None).costs_path.read_text(encoding="utf-8")
    assert "wiki:<private>" in ledger and "hidden" not in ledger
    data = load_config(None).data_dir
    assert (data / "private" / "hidden" / "wiki" / "overview.md").exists()
    assert not (data / "shareable" / "hidden").exists()

    def broken(*args):
        raise RuntimeError("vault")

    monkeypatch.setattr(source, "load_view", broken)
    out = run("hidden", code=1)
    assert "failed (RuntimeError)" in out and not any(s in out for s in leaks)


# ---------------------------------------------------------------- Claude as the writer


@pytest.fixture
def claude(monkeypatch, remote):
    asked = []

    def ask(ec, args, prompt, what):
        asked.append((what, args))
        p = next(q for q in claude_prompts if q.user == prompt)
        usage = {"input_tokens": 100, "cache_read_input_tokens": 20, "output_tokens": 10}
        return {"result": answer(p), "usage": usage, "total_cost_usd": 0.01}

    claude_prompts = []
    real = claude_job._one
    monkeypatch.setattr(
        claude_job, "_one", lambda ec, cfg, p: claude_prompts.append(p) or real(ec, cfg, p)
    )
    monkeypatch.setattr(headless, "ask", ask)
    return asked


def test_claude_is_the_usual_writer(repos, remote, claude):
    out = run("shop", "--dry-run", writer=None)
    assert "of Claude usage at API rates" in out and "claude-sonnet-5-6 (medium)" in out
    assert "Send this repo's code to Claude" in run("shop", writer=None, code=1)
    assert not claude
    out = run("shop", "--yes", writer=None)
    assert f"Claude usage: ${len(claude) / 100:.2f}" in out and not remote and not jobs()
    args = claude[0][1]
    assert args[args.index("--model") + 1] == "claude-sonnet-5-6"
    assert args[args.index("--tools") + 1] == "" and "--json-schema" not in args
    data = load_config(None).data_dir / "shareable" / "shop"
    info = json.loads((data / "wiki" / "info.json").read_text(encoding="utf-8"))
    assert info["model"] == "claude-sonnet-5-6 (medium)"
    assert info["measured"]["tokens_in"] == 120 * len(claude)

    run("shop", "--yes")  # the answers of one writer are never used for the other
    assert len(remote) == 3 and (data / "wiki-by-modal").is_dir()
    before = len(claude)
    run("shop", "--yes", writer=None)
    assert len(claude) == before
    note = (data / "wiki" / "overview.md").read_text(encoding="utf-8")
    assert "Written by `claude-sonnet-5-6 (medium)`" in note


@pytest.mark.parametrize("writer", [None, "claude"])
def test_claude_never_gets_a_private_repo(repos, claude, monkeypatch, writer):
    def read(*a, **kw):
        raise AssertionError("read a private repo")

    monkeypatch.setattr(store, "build_index", read)
    out = run("hidden", "--yes", code=2, writer=writer)
    assert "Refused" in out and "--writer modal" in out and not claude
    repo = load_repos(None).get("hidden")
    with pytest.raises(privacy.PrivacyError):
        claude_job.writer(repo, EvalConfig(), WikiConfig(), None, claude_job.Measured())


def test_a_claude_build_that_stops_continues_later(repos, claude, monkeypatch):
    works = headless.ask

    def limited(ec, args, prompt, what):
        if what.startswith("package:"):
            raise headless.ClaudeError("usage limit reached")
        return works(ec, args, prompt, what)

    monkeypatch.setattr(headless, "ask", limited)
    out = run("shop", "--yes", writer=None, code=1)
    assert "usage limit reached" in out and "Claude usage: $" in out
    first = {what for what, _ in claude}
    claude.clear()
    monkeypatch.setattr(headless, "ask", works)
    run("shop", "--yes", writer=None)
    assert not first & {what for what, _ in claude}


def test_a_claude_session_does_not_pay_for_a_cache(monkeypatch):
    seen = {}

    def fake(args, **kw):
        seen.update(kw)
        return SimpleNamespace(stdout='{"result": "hi"}', stderr="")

    monkeypatch.setattr(headless.subprocess, "run", fake)
    assert headless.ask(EvalConfig(), ["claude"], "question", "a test") == {"result": "hi"}
    assert seen["env"]["DISABLE_PROMPT_CACHING"] == "1" and seen["input"] == "question"


def test_the_claude_estimate_counts_sessions_and_thinking():
    cfg = WikiConfig(claude_usd_per_mtok_in=4, claude_usd_per_mtok_out=20)
    measured = plan.Round(prompts=127, tokens_in=277_655, tokens_out=58_000)
    assert claude_job.estimate(cfg, [measured]) == pytest.approx(3.85, abs=0.02)


def test_claude_usage_is_limited(repos, claude):
    Path("config.yaml").write_text("wiki: {claude_max_usd: 0.0001}\n", encoding="utf-8")
    assert "Refused" in run("shop", "--yes", writer=None, code=2) and not claude
    text = "wiki: {claude_max_usd: 0.005, claude_usd_per_mtok_in: 0, claude_usd_per_mtok_out: 0}\n"
    Path("config.yaml").write_text(text, encoding="utf-8")
    assert "over wiki.claude_max_usd" in run("shop", "--yes", writer=None, code=1)
    assert len(claude) <= 2 * claude_job.WORKERS


# ---------------------------------------------------------------- the Modal job


def test_modal_limits_bound_the_cost():
    # The worst case in the budget check is only true if Modal enforces these limits itself.
    spec = Path(modal_job.__file__).read_text(encoding="utf-8")
    assert "startup_timeout=STARTUP_TIMEOUT_S" in spec and "scaledown_window=IDLE_S" in spec
    assert spec.count("max_containers=1") == 2 and "retries" not in spec
    assert "min_containers" not in spec and "vllm==" in spec


@pytest.mark.parametrize("module", ["repoctx.wiki.modal_job", "repoctx.index.modal_embed"])
def test_modal_code_loads_without_the_rest_of_repoctx(module):
    # On Modal only this file's own packages exist; importing e.g. the index would crash there.
    code = f"import sys, {module}; print(*[m for m in sys.modules if m.startswith('repoctx.')])"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert set(done.stdout.split()) == {module, module.rpartition(".")[0]}


def test_a_session_uses_the_limits_and_stops_at_the_planned_calls(monkeypatch):
    seen = {}

    class Remote:
        def __init__(self, **params):
            seen.update(params)
            self.write = SimpleNamespace(remote=self._write)

        def _write(self, prompts, temperature):
            seen["sent"] = prompts
            answers = [{"text": "- done\n- half a li", "complete": False}] * len(prompts)
            return {"answers": answers, "tokens_in": 7, "tokens_out": 2, "seconds": 1.5,
                    "load_seconds": 9.0}  # fmt: skip

    monkeypatch.setattr(modal_job.app, "run", lambda: nullcontext())
    monkeypatch.setattr(
        modal_job, "download", SimpleNamespace(remote=lambda *a: seen.update(weights=a))
    )
    options = SimpleNamespace(with_options=lambda **kw: seen.update(kw) or Remote)
    monkeypatch.setattr(modal_job, "Writer", options)
    cfg = WikiConfig()
    with modal_job.session(cfg, timeout=900, max_calls=1) as (ask, measured):
        assert ask([Prompt("a", "question", 50, "")]) == ["- done"]
        with pytest.raises(RuntimeError, match="more calls than planned"):
            ask([Prompt("b", "question", 50, "")])
    assert (seen["gpu"], seen["timeout"]) == ("L40S", 900)
    assert seen["weights"] == (cfg.model_id, cfg.revision)
    assert [m["role"] for m in seen["sent"][0]["messages"]] == ["system", "user"]
    assert measured.cut_off == 1 and measured.tokens_in == 7 and measured.load_seconds == 9.0
