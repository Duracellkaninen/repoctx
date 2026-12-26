import json
import math
import re
import struct
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from repoctx.cli import app
from repoctx.config import EmbedConfig, SearchConfig, load_config, load_repos
from repoctx.costs import CostLedger
from repoctx.index import embed, encoder, modal_embed, store
from repoctx.search import dense, hybrid
from repoctx.search.hits import Hit
from tests.gitrepo import Repo

cli = CliRunner()
TOPICS = ["retry", "vault", "header", "banana"]


def vector_of(text: str) -> bytes:
    """A stand-in for the model: one dimension per topic, plus a constant so it's never zero."""
    counts = [len(re.findall(t, text.lower())) for t in TOPICS]
    values = [*map(float, counts), 0.1]
    norm = math.sqrt(sum(v * v for v in values))
    return struct.pack(f"<{len(values)}f", *(v / norm for v in values))


class FakeVector:
    def __init__(self, text):
        self.text = text

    def astype(self, dtype):
        assert dtype == "<f4"
        return self

    def tobytes(self):
        return vector_of(self.text)


class FakeModel:
    def __init__(self):
        self.seen = []

    def encode(self, texts, **kwargs):
        assert kwargs["normalize_embeddings"] is True
        self.seen += texts
        return [FakeVector(t) for t in texts]


@pytest.fixture
def model(monkeypatch):
    fake = FakeModel()
    monkeypatch.setattr(encoder, "load_model", lambda *args: fake)
    monkeypatch.setattr(encoder, "installed", lambda: True)
    return fake


@pytest.fixture
def repos(tmp_path):
    open_, secret = Repo(tmp_path / "open"), Repo(tmp_path / "hidden")
    open_.commit(
        "start",
        {
            "net/client.py": "def again():\n    # retry retry\n    return 1\n",
            "net/test_client.py": "def test_again():\n    # retry\n    assert 1\n",
            "web/parse.go": "package web\n\n// reads one header\nfunc Read() {}\n",
        },
    )
    secret.commit("start", {"src/launch_codes.py": "def open_the_vault():\n    return 'sesame'\n"})
    entries = [
        {"name": "open", "path": str(open_.path), "privacy": "shareable"},
        {"name": "hidden", "path": str(secret.path), "privacy": "private"},
    ]
    Path("repos.yaml").write_text(yaml.safe_dump({"repos": entries}), encoding="utf-8")
    for name in ("open", "hidden"):
        assert cli.invoke(app, ["index", name]).exit_code == 0
    return open_


def run(*args: str, code: int = 0) -> str:
    out = cli.invoke(app, list(args))
    assert out.exit_code == code, out.output
    return out.output


# ---------------------------------------------------------------- batching and the encoder


def test_batches_group_similar_lengths_and_stay_within_the_limits():
    texts = ["a" * n for n in (5, 100, 7, 90, 6, 300)]
    out = encoder.batches(texts, max_texts=3, max_chars=200)
    assert out == [[5], [1, 3], [2, 4, 0]]  # the 300 is over the limit, so it goes alone
    assert encoder.batches(["a"] * 5, max_texts=2, max_chars=100) == [[0, 1], [2, 3], [4]]
    assert encoder.batches([], max_texts=2, max_chars=100) == []


def test_a_half_downloaded_model_is_not_used(tmp_path, monkeypatch):
    constants = pytest.importorskip("huggingface_hub.constants")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path))
    folder = tmp_path / "models--org--model" / "snapshots" / "abc"
    assert not encoder.downloaded("org/model", "abc")
    folder.mkdir(parents=True)
    parts = [{"path": "", "type": "Transformer"}, {"path": "1_Pooling", "type": "x.Pooling"}]
    (folder / "modules.json").write_text(json.dumps([*parts, {"path": "2", "type": "Normalize"}]))
    assert not encoder.downloaded("org/model", "abc")
    (folder / "1_Pooling").mkdir()
    (folder / "1_Pooling" / "config.json").write_text("{}")
    assert encoder.downloaded("org/model", "abc")


def test_queries_get_the_instruction_the_model_expects(model):
    encode = embed.QueryEncoder(EmbedConfig(query_prompt="Instruct: Find code\nQuery:"))
    assert encode("where is the vault?") == vector_of("vault")
    assert model.seen == ["Instruct: Find code\nQuery:where is the vault?"]


# ---------------------------------------------------------------- storing vectors


def test_embedding_twice_does_nothing_and_only_changed_code_is_embedded_again(repos, model):
    assert "3 chunks to embed" in run("embed", "open")
    assert model.seen[0].startswith(("net/", "web/"))
    assert "0 chunks to embed" in run("embed", "open")
    repos.write("web/parse.go", "package web\n\n// reads one banana\nfunc Read() {}\n")
    run("update", "open")
    model.seen.clear()
    run("embed", "open")
    assert len(model.seen) == 1 and "banana" in model.seen[0]


def test_an_index_of_a_commit_shares_vectors_with_the_working_tree(repos, model):
    run("embed", "open")
    run("index", "open", "--at", "HEAD")
    assert "0 chunks to embed" in run("embed", "open", "--at", "HEAD")


def test_the_indexes_of_several_commits_in_one_job(repos, model):
    first = repos.git("rev-parse", "HEAD")
    banana = "package web\n\n// reads one banana\nfunc Read() {}\n"
    second = repos.commit("banana", {"web/parse.go": banana})
    for commit in (first, second):
        run("index", "open", "--at", commit)
    assert "4 chunks to embed" in run("embed", "open", "--at", first, "--at", second)
    assert "0 chunks to embed" in run("embed", "open", "--at", first)


def test_an_interrupted_run_keeps_what_it_had_and_continues(repos, monkeypatch, model):
    def stops_early(cfg, texts):
        yield [0], [vector_of(texts[0])]
        raise KeyboardInterrupt

    original = embed.encode_locally
    monkeypatch.setattr(embed, "encode_locally", stops_early)
    assert "1 embeddings are saved" in run("embed", "open", code=130)
    monkeypatch.setattr(embed, "encode_locally", original)
    assert "2 chunks to embed" in run("embed", "open")


def test_vectors_of_another_model_are_not_mixed_in(repos, model):
    run("embed", "open")
    Path("config.yaml").write_text("embed: {revision: other}\n", encoding="utf-8")
    assert "no embeddings yet" in run("search", "retry", "-r", "open", "--mode", "dense", code=1)
    assert "3 chunks to embed" in run("embed", "open")


# ---------------------------------------------------------------- searching


def hit(i: int) -> Hit:
    return Hit(i, f"f{i}.py", 1, 2, None, "function", 0.0, "")


def test_fusion_adds_reciprocal_ranks():
    fused = hybrid.fuse([[hit(1), hit(2), hit(3)], [hit(3), hit(4)]], rrf_k=60)
    assert [h.chunk_id for h in fused] == [3, 1, 2, 4]
    assert fused[0].score == pytest.approx(1 / 63 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)


def test_dense_search_ranks_by_meaning_and_puts_tests_lower(repos, model):
    run("embed", "open")
    out = run("search", "how do we retry", "-r", "open", "--mode", "dense")
    # The test file is closer to the query, but code comes first.
    assert out.index("net/client.py") < out.index("net/test_client.py")
    cfg = load_config(None)
    repo = load_repos(None).get("open")
    with (
        store.open_index(store.index_path(repo, cfg.data_dir)) as con,
        embed.with_vectors(con, embed.vectors_path(repo, cfg.data_dir)),
    ):
        key = embed.model_key(cfg.embed)
        same = dense.rank(con, vector_of("retry"), key, SearchConfig(dense_test_factor=1.0))
        assert same[0].path == "net/test_client.py" and 0.99 < same[0].score <= 1.0001


def test_hybrid_finds_what_either_search_finds(repos, model):
    assert "no embeddings yet" in run("search", "x", "-r", "open", "--mode", "hybrid", code=1)
    run("embed", "open")
    out = run("search", "Read banana", "-r", "open", "--mode", "hybrid")
    assert " 1. web/parse.go" in out and "net/client.py" in out
    assert "net/client.py" not in run("search", "Read banana", "-r", "open", "--mode", "bm25")


def test_search_by_meaning_in_one_folder(repos, model):
    run("embed", "open")
    cfg, r = load_config(None), load_repos(None).get("open")
    for mode in ("dense", "hybrid"):
        cfg.search = SearchConfig(mode=mode)
        with hybrid.open_search(cfg, r, embed.QueryEncoder(cfg.embed)) as s:
            assert {h.path.split("/")[0] for h in s.run("how do we retry", 9)} == {"net", "web"}
            assert {h.path for h in s.run("how do we retry", 9, "web/")} == {"web/parse.go"}


def test_new_code_without_a_vector_is_still_found_and_mentioned(repos, model):
    run("embed", "open")
    repos.write("new.py", "def brand_new_thing():\n    pass\n")
    repos.git("add", "-A")
    run("update", "open")
    out = run("search", "brand new thing", "-r", "open", "--mode", "hybrid")
    assert "new.py" in out and "1 chunks have no embedding yet" in out


def test_missing_packages_give_a_clear_message(repos, monkeypatch, model):
    run("embed", "open")

    def not_installed(*args):
        raise encoder.EmbeddingsNotInstalled(encoder.INSTALL)

    monkeypatch.setattr(encoder, "load_model", not_installed)
    monkeypatch.setattr(encoder, "installed", lambda: False)
    assert "repoctx-search[embed]" in run("search", "x y", "--mode", "dense", code=1)
    out = run("search", "retry")  # BM25 doesn't need them, but better results are possible
    assert "net/client.py" in out and "using BM25 only" in out


def test_a_python_without_sqlite_extensions_still_searches_by_words(repos, monkeypatch, model):
    vectors = embed.vectors_path(load_repos().get("open"), load_config(None).data_dir)
    monkeypatch.setattr(embed, "loads_extensions", lambda: False)
    assert "SQLite extensions" in run("embed", "open", code=1)
    assert not vectors.exists()
    assert "using BM25 only" not in run("search", "retry")  # there's nothing to miss yet

    monkeypatch.setattr(embed, "loads_extensions", lambda: True)
    run("embed", "open")
    monkeypatch.setattr(embed, "loads_extensions", lambda: False)
    out = run("search", "retry")
    assert "net/client.py" in out and "using BM25 only" in out
    assert "SQLite extensions" in run("search", "retry", "--mode", "dense", code=1)


def test_auto_uses_hybrid_only_where_there_are_embeddings(repos, model):
    cfg, r = load_config(None), load_repos().get("open")
    assert cfg.search.mode == "auto"

    def mode(commit=None):
        with hybrid.open_search(cfg, r, embed.QueryEncoder(cfg.embed), commit) as s:
            return s.mode

    out = run("search", "Read banana", "-r", "open")
    assert "web/parse.go" in out and "net/client.py" not in out
    assert mode() == "bm25" and model.seen == []  # the model isn't even loaded
    assert not embed.vectors_path(r, cfg.data_dir).exists()

    run("embed", "open")
    assert mode() == "hybrid"
    assert "net/client.py" in run("search", "Read banana", "-r", "open")
    assert "net/client.py" not in run("search", "Read banana", "-r", "open", "--mode", "bm25")


def test_repos_with_different_modes_take_turns(repos, model, tmp_path):
    other = Repo(tmp_path / "other")
    other.commit("start", {f"lib/retry{n}.py": f"def retry{n}():\n    pass\n" for n in range(4)})
    data = yaml.safe_load(Path("repos.yaml").read_text(encoding="utf-8"))
    entry = {"name": "other", "path": other.path.as_posix(), "privacy": "shareable"}
    data["repos"].append(entry)
    Path("repos.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
    run("index", "other")
    run("embed", "open")
    lines = [ln for ln in run("search", "retry", "-k", "4").splitlines() if ". " in ln[:4]]
    assert [ln.split()[1].split(":")[0] for ln in lines] == ["open", "other", "open", "other"]


# ---------------------------------------------------------------- Modal: budget and privacy


@pytest.fixture
def remote(monkeypatch):
    calls = []

    def fake(model_id, revision, texts):
        calls.append(texts)
        for i, t in enumerate(texts):
            yield [i], [vector_of(t)]

    monkeypatch.setattr(modal_embed, "run_remote", fake)
    return calls


def jobs():
    return CostLedger(load_config(None).costs_path).jobs()


def test_modal_dry_run_shows_the_cost_and_starts_nothing(repos, remote):
    out = run("embed", "open", "--where", "modal", "--dry-run")
    assert "Estimate: job=embed:open gpu=A10" in out and "nothing started" in out
    assert not remote and not jobs()
    assert "3 chunks to embed" in run("embed", "open", "--dry-run")


def test_modal_job_asks_first_and_is_logged(repos, remote):
    assert not remote and "Start the job?" in run("embed", "open", "--where", "modal", code=1)
    assert not remote and not jobs()
    out = run("embed", "open", "--where", "modal", "--yes")
    assert "saved 3 embeddings" in out and len(remote) == 1
    [job] = jobs()
    assert (job.job, job.gpu, job.status) == ("embed:open", "A10", "completed")
    assert "0 chunks to embed" in run("embed", "open", "--where", "modal", "--yes")
    assert len(remote) == 1


@pytest.mark.parametrize("budget", ["max_job_usd: 0.01", "max_total_usd: 0.01"])
def test_modal_job_over_budget_is_refused(repos, remote, budget):
    Path("config.yaml").write_text(f"budget: {{{budget}}}\n", encoding="utf-8")
    assert "Refused" in run("embed", "open", "--where", "modal", "--yes", code=2)
    assert not remote and not jobs()


def test_modal_limits_bound_the_cost():
    # The worst case in the budget check is only true if Modal enforces these limits itself.
    spec = Path(modal_embed.__file__).read_text(encoding="utf-8")
    assert "timeout=TIMEOUT_S" in spec and "startup_timeout=STARTUP_TIMEOUT_S" in spec
    assert "max_containers=1" in spec and "retries" not in spec
    prices = load_config(None).gpu_prices
    assert prices[modal_embed.PRICED_AS] == max(prices[g] for g in modal_embed.GPUS)


def test_a_failed_modal_job_is_logged_and_its_vectors_are_kept(repos, monkeypatch):
    def fails(model_id, revision, texts):
        yield [0], [vector_of(texts[0])]
        raise RuntimeError("container died")

    monkeypatch.setattr(modal_embed, "run_remote", fails)
    out = run("embed", "open", "--where", "modal", "--yes", code=1)
    assert "container died" in out and "1 embeddings are saved" in out
    assert jobs()[0].status == "failed"
    assert "2 chunks to embed" in run("embed", "open", "--dry-run")


def test_private_repos_embed_without_leaking_anything(repos, remote, monkeypatch, model):
    leaks = ("launch_codes", "vault", "sesame", "src/")
    out = run("embed", "hidden", "--where", "modal", code=1)
    assert "PRIVATE repo" in out and not remote
    out = run("embed", "hidden", "--where", "modal", "--yes")
    assert not any(s in out for s in leaks)
    ledger = load_config(None).costs_path.read_text(encoding="utf-8")
    assert "embed:<private>" in ledger and "hidden" not in ledger

    for mode in ("dense", "hybrid"):
        for args in ([], ["-r", "hidden"]):
            found = cli.invoke(app, ["search", "open the vault", "--mode", mode, *args]).output
            assert not any(s in found for s in ("launch_codes", "sesame", "src/"))

    def fails(cfg, texts):
        raise RuntimeError(f"bad text {texts[0]}")

    monkeypatch.setattr(embed, "encode_locally", fails)
    Path("config.yaml").write_text("embed: {revision: other}\n", encoding="utf-8")
    out = run("embed", "hidden", code=1)
    assert "RuntimeError" in out and not any(s in out for s in leaks)
