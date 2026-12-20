import pytest
from typer.testing import CliRunner

from repoctx.cli import app
from repoctx.config import load_config
from repoctx.costs import CostLedger, estimate_job

runner = CliRunner()


def test_costs_empty():
    result = runner.invoke(app, ["costs"])
    assert result.exit_code == 0, result.output
    assert "No jobs logged" in result.output
    assert "$50.00 cap" in result.output


def test_costs_lists_jobs():
    cfg = load_config()
    ledger = CostLedger(cfg.costs_path)
    est = estimate_job(cfg, "smoke:nvidia-smi", "T4", 90, 240)
    job_id = ledger.start(est)
    ledger.finish(job_id, est, "completed", 45.0)
    result = runner.invoke(app, ["costs"])
    assert result.exit_code == 0, result.output
    assert job_id in result.output
    assert "completed" in result.output
    month = runner.invoke(app, ["costs", "--month"])
    assert job_id in month.output


def test_costs_record_actual():
    cfg = load_config()
    ledger = CostLedger(cfg.costs_path)
    job_id = ledger.start(estimate_job(cfg, "x", "T4", 10, 20))
    result = runner.invoke(app, ["costs", "record-actual", job_id, "0.03"])
    assert result.exit_code == 0, result.output
    assert ledger.total_usd() == pytest.approx(0.03)
    bad = runner.invoke(app, ["costs", "record-actual", "nope", "1"])
    assert bad.exit_code == 1


def test_smoke_dry_run_starts_nothing(monkeypatch):
    from repoctx import modal_smoke

    def fail():
        raise AssertionError("dry run must not call Modal")

    monkeypatch.setattr(modal_smoke, "run_remote", fail)
    result = runner.invoke(app, ["smoke", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Estimate:" in result.output
    assert not load_config().costs_path.exists()


def test_smoke_refused_over_budget(tmp_path, monkeypatch):
    from repoctx import modal_smoke

    monkeypatch.setattr(modal_smoke, "run_remote", lambda: pytest.fail("must not run"))
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("budget:\n  max_job_usd: 0.001\n", encoding="utf-8")
    result = runner.invoke(app, ["--config", str(cfg_file), "smoke", "--yes"])
    assert result.exit_code == 2
    assert "Refused" in result.output


def test_smoke_runs_and_logs(monkeypatch):
    from repoctx import modal_smoke

    fake = {"returncode": 0, "stdout": "Tesla T4", "stderr": "", "seconds": 0.4}
    monkeypatch.setattr(modal_smoke, "run_remote", lambda: fake)
    result = runner.invoke(app, ["smoke", "--yes"])
    assert result.exit_code == 0, result.output
    assert "Tesla T4" in result.output
    [job] = CostLedger(load_config().costs_path).jobs()
    assert job.status == "completed"
    assert job.job == "smoke:nvidia-smi"


def test_check_config_counts_private_without_naming(tmp_path):
    (tmp_path / "pub").mkdir()
    repos = tmp_path / "repos.yaml"
    repos.write_text(
        "repos:\n"
        f"  - {{name: pub, path: '{(tmp_path / 'pub').as_posix()}', privacy: shareable}}\n"
        "  - {name: hush-hush, path: /nowhere, privacy: private}\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["check-config"])
    assert result.exit_code == 0, result.output
    assert "pub" in result.output
    assert "private repos: 1" in result.output
    assert "hush-hush" not in result.output
    assert "nowhere" not in result.output


def test_later_phase_commands_say_so():
    result = runner.invoke(app, ["index", "somerepo", "--at", "abc"])
    assert result.exit_code == 2
    assert "Phase 2" in result.output
