import json

import pytest

from repoctx.config import BudgetConfig, Config
from repoctx.costs import (
    BudgetExceeded,
    CostLedger,
    check_budget,
    cost_usd,
    estimate_job,
    run_guarded,
)


@pytest.fixture
def ledger(cfg) -> CostLedger:
    return CostLedger(cfg.costs_path)


def test_cost_usd_math(cfg):
    # 1 hour of T4 + 1 core + 1 GiB at the default prices.
    assert cost_usd(cfg, "T4", 3600, 1.0, 1.0) == pytest.approx(0.54 + 0.0472 + 0.00799)
    assert cost_usd(cfg, "L40S", 1800, 0, 0) == pytest.approx(1.99 / 2)


def test_estimate_job(cfg):
    est = estimate_job(cfg, "smoke", "T4", expected_seconds=90, max_seconds=240)
    assert est.estimated_usd == pytest.approx(cost_usd(cfg, "T4", 90, 1.0, 1.0))
    assert est.max_usd == pytest.approx(cost_usd(cfg, "T4", 240, 1.0, 1.0))
    assert est.max_usd < 0.10
    with pytest.raises(ValueError):
        estimate_job(cfg, "bad", "T4", expected_seconds=100, max_seconds=50)


def test_ledger_lifecycle(cfg, ledger):
    est = estimate_job(cfg, "smoke", "T4", 90, 240)
    job_id = ledger.start(est)
    [job] = ledger.jobs()
    assert job.status == "started"
    assert job.counted_usd == pytest.approx(est.max_usd)  # unfinished counts as worst case

    ledger.finish(job_id, est, "completed", 60.0)
    [job] = ledger.jobs()
    assert job.status == "completed"
    assert job.seconds == 60.0
    assert job.counted_usd == pytest.approx(est.estimated_usd * 60 / 90, abs=1e-6)  # rounded

    ledger.record_actual(job_id, 0.02)
    [job] = ledger.jobs()
    assert job.status == "completed"
    assert job.counted_usd == 0.02
    assert ledger.total_usd() == 0.02

    lines = cfg.costs_path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["status"] for line in lines] == ["started", "completed", "actual"]


def test_record_actual_unknown_job(ledger):
    with pytest.raises(KeyError):
        ledger.record_actual("nope", 1.0)


def test_total_month_filter(cfg, ledger):
    est = estimate_job(cfg, "a", "T4", 10, 20)
    ledger.start(est)
    month = ledger.jobs()[0].ts[:7]
    assert ledger.total_usd(month) == pytest.approx(est.max_usd)
    assert ledger.total_usd("1999-01") == 0


def test_budget_refuses_expensive_job(ledger):
    cfg = Config(budget=BudgetConfig(max_job_usd=1.0, max_total_usd=50))
    est = estimate_job(cfg, "wiki", "L40S", expected_seconds=1000, max_seconds=3600)  # ~$2 worst
    with pytest.raises(BudgetExceeded, match="max_job_usd"):
        check_budget(cfg, ledger, est)


def test_budget_refuses_over_total(tmp_path):
    cfg = Config(data_dir=tmp_path / "d", budget=BudgetConfig(max_job_usd=10, max_total_usd=1.0))
    ledger = CostLedger(cfg.costs_path)
    est = estimate_job(cfg, "x", "T4", 3000, 3600)  # ~$0.60 worst case
    check_budget(cfg, ledger, est)
    ledger.start(est)  # now ~$0.60 counted
    with pytest.raises(BudgetExceeded, match="max_total_usd"):
        check_budget(cfg, ledger, est)


def test_run_guarded_dry_run_logs_nothing(cfg, ledger):
    est = estimate_job(cfg, "smoke", "T4", 90, 240)
    called = []
    assert run_guarded(cfg, est, lambda: called.append(1), dry_run=True, ledger=ledger) is None
    assert called == []
    assert not cfg.costs_path.exists()


def test_run_guarded_refuses_before_running(ledger):
    cfg = Config(budget=BudgetConfig(max_job_usd=0.001))
    est = estimate_job(cfg, "smoke", "T4", 90, 240)
    called = []
    with pytest.raises(BudgetExceeded):
        run_guarded(cfg, est, lambda: called.append(1), ledger=ledger)
    assert called == []
    assert ledger.jobs() == []


def test_run_guarded_success_and_failure(cfg, ledger):
    est = estimate_job(cfg, "smoke", "T4", 90, 240)
    assert run_guarded(cfg, est, lambda: "out", ledger=ledger) == "out"

    def boom():
        raise RuntimeError("container died")

    with pytest.raises(RuntimeError):
        run_guarded(cfg, est, boom, ledger=ledger)
    statuses = [(j.status, j.notes) for j in ledger.jobs()]
    assert statuses == [("completed", None), ("failed", "RuntimeError")]
