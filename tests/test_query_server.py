"""Search questions answered by a model on a rented GPU. No test here starts one."""

import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from repoctx.cli import app
from repoctx.config import EmbedConfig, load_config
from repoctx.costs import CostLedger
from repoctx.index import embed, modal_embed, modal_query, query_server


@pytest.fixture
def url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


@contextmanager
def serving(url, encode, model="m@1", seconds=30):
    with query_server.QueryServer(url, model, encode) as server:
        thread = threading.Thread(target=server.run, args=(seconds,))
        thread.start()
        try:
            yield server
        finally:
            server.shutdown()
            thread.join(5)


def test_questions_go_to_the_server_with_the_prompt(url):
    cfg = EmbedConfig(model_id="big", revision="1", query_prompt="Query:", query_url=url)
    with serving(url, lambda prompt: prompt.encode(), model="big@1") as server:
        assert embed.QueryEncoder(cfg)("where is é") == "Query:where is é".encode()
        assert server.answered == 1


def test_another_model_is_refused(url):
    # Vectors of two models can't be compared, so an answer would give wrong results silently.
    with (
        serving(url, lambda prompt: b"v"),
        pytest.raises(query_server.QueryServerError, match="this server runs m@1"),
    ):
        query_server.ask(url, "other@1", "q")


def test_failures_are_reported_without_the_question(url):
    def fails(prompt):
        raise RuntimeError(prompt)

    with serving(url, fails), pytest.raises(query_server.QueryServerError) as e:
        query_server.ask(url, "m@1", "secret question")
    assert "the model failed (RuntimeError)" in str(e.value) and "secret" not in str(e.value)
    with pytest.raises(query_server.QueryServerError, match="repoctx embed-server"):
        query_server.ask(url, "m@1", "q")  # nothing is running any more


def test_web_pages_cannot_use_it(url):
    with serving(url, lambda prompt: b"v"), pytest.raises(urllib.error.HTTPError) as e:
        form = {"Content-Type": "text/plain"}  # what a browser sends without asking first
        urllib.request.urlopen(urllib.request.Request(f"{url}/embed", b"{}", form), timeout=5)
    assert e.value.code == 400


def test_it_stops_when_the_time_is_up(url):
    start = time.monotonic()
    with query_server.QueryServer(url, "m@1", lambda prompt: b"v") as server:
        server.run(0.2)
    assert time.monotonic() - start < 10


@pytest.mark.parametrize("bad", ["http://example.com:8765", "http://127.0.0.1", "https://x"])
def test_only_an_address_on_this_computer(bad):
    with pytest.raises(ValidationError):
        EmbedConfig(query_url=bad)


# ---------------------------------------------------------------- the command


def write_config(url, extra=""):
    text = f"embed: {{model_id: big, revision: '1', query_url: '{url}'}}\n{extra}"
    Path("config.yaml").write_text(text, encoding="utf-8")


def run(*args, code=0):
    result = CliRunner().invoke(app, ["embed-server", *args])
    assert result.exit_code == code, result.output
    return result.output


def jobs():
    return CostLedger(load_config(None).costs_path).jobs()


@pytest.fixture
def gpu(monkeypatch):
    seen = []

    @contextmanager
    def running(model_id, revision):
        seen.append((model_id, revision))
        yield lambda prompt: b"vector"
        seen.append("stopped")

    monkeypatch.setattr(modal_query, "running", running)
    return seen


def test_command_checks_the_cost_before_starting(gpu, url):
    assert "Set embed.query_url" in run(code=1)
    write_config(url)
    out = run("--minutes", "60", "--dry-run")
    assert "job=embed-server gpu=A10" in out and "nothing started" in out
    assert "Start the GPU?" in run(code=1)
    write_config(url, "budget: {max_job_usd: 0.01}\n")
    assert "Refused" in run("--yes", code=2)
    assert not gpu and not jobs()


def test_command_runs_until_told_to_stop_and_logs_the_cost(gpu, url):
    write_config(url)
    done = []
    thread = threading.Thread(target=lambda: done.append(run("--yes")))
    thread.start()
    for _ in range(100):
        try:
            assert query_server.ask(url, "big@1", "q") == b"vector"
            break
        except query_server.QueryServerError:
            time.sleep(0.05)
    query_server.stop(url)
    thread.join(10)
    assert "Stopped after 1 questions" in done[0] and gpu == [("big", "1"), "stopped"]
    [job] = jobs()
    assert (job.job, job.status) == ("embed-server", "completed")


def test_stop_reaches_the_running_server(gpu, url):
    write_config(url)
    with query_server.QueryServer(url, "big@1", lambda prompt: b"v") as server:
        thread = threading.Thread(target=server.run, args=(30,))
        thread.start()
        assert "Stopping" in run("--stop")
        thread.join(10)
        assert not thread.is_alive()
    assert "no embedding server answers" in run("--stop", code=1)


def test_no_gpu_is_started_if_the_address_is_taken(gpu, url):
    write_config(url)
    with serving(url, lambda prompt: b"v"):
        assert "embedding server failed" in run("--yes", code=1)
    assert not gpu


def test_modal_limits_bound_the_cost():
    # The worst case in the budget check is only true if Modal enforces these limits itself.
    spec = Path(modal_query.__file__).read_text(encoding="utf-8")
    assert "scaledown_window=IDLE_S" in spec and "max_containers=1" in spec
    assert "startup_timeout=me.STARTUP_TIMEOUT_S" in spec and "min_containers" not in spec
    assert modal_query.max_seconds(60) == modal_embed.STARTUP_TIMEOUT_S + 3600 + modal_query.IDLE_S


def test_modal_code_loads_without_the_rest_of_repoctx():
    code = (
        "import sys, repoctx.index.modal_query;"
        " print(*[m for m in sys.modules if m.startswith('repoctx.')])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    names = {"repoctx.index", "repoctx.index.modal_embed", "repoctx.index.modal_query"}
    assert set(done.stdout.split()) == names
