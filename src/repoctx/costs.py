"""Cloud cost estimates, budget checks and the ~/.repoctx/costs.jsonl ledger.

Every Modal GPU job goes through `run_guarded`:
  1. estimate (expected cost, plus the worst case the timeout allows),
  2. refuse if the worst case exceeds budget.max_job_usd, or if spent + worst case exceeds
     budget.max_total_usd,
  3. append a `started` record before the job runs (a crashed job still counts),
  4. append `completed` / `failed` with measured wall seconds.

Modal has no per-call billing API, so "actual" cost is optional and entered by hand from the Modal
dashboard (`repoctx costs record-actual`). Until then a job counts as its estimate from measured
local wall time (which includes cold start, so it over-counts slightly), or as its worst case if
it never reported back.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from repoctx.config import Config


class BudgetExceeded(RuntimeError):
    pass


def cost_usd(
    config: Config, gpu: str, seconds: float, cpu_cores: float, memory_gib: float
) -> float:
    per_hour = (
        config.gpu_price_per_hour(gpu)
        + cpu_cores * config.modal.cpu_price_per_core_hour
        + memory_gib * config.modal.memory_price_per_gib_hour
    )
    return per_hour * max(seconds, 0.0) / 3600.0


@dataclass(frozen=True)
class JobEstimate:
    job: str
    gpu: str
    expected_seconds: float
    max_seconds: float
    cpu_cores: float
    memory_gib: float
    estimated_usd: float
    max_usd: float

    def describe(self) -> str:
        return (
            f"job={self.job} gpu={self.gpu} "
            f"expected={self.expected_seconds:.0f}s (~${self.estimated_usd:.4f}) "
            f"worst-case={self.max_seconds:.0f}s (${self.max_usd:.4f})"
        )


def estimate_job(
    config: Config,
    job: str,
    gpu: str,
    expected_seconds: float,
    max_seconds: float,
    cpu_cores: float = 1.0,
    memory_gib: float = 1.0,
) -> JobEstimate:
    if max_seconds < expected_seconds:
        raise ValueError("max_seconds must be >= expected_seconds")
    return JobEstimate(
        job=job,
        gpu=gpu,
        expected_seconds=expected_seconds,
        max_seconds=max_seconds,
        cpu_cores=cpu_cores,
        memory_gib=memory_gib,
        estimated_usd=cost_usd(config, gpu, expected_seconds, cpu_cores, memory_gib),
        max_usd=cost_usd(config, gpu, max_seconds, cpu_cores, memory_gib),
    )


@dataclass
class JobSummary:
    job_id: str
    ts: str
    job: str
    gpu: str | None
    status: str
    seconds: float | None
    estimated_usd: float | None
    max_usd: float | None
    actual_usd: float | None
    notes: str | None

    @property
    def counted_usd(self) -> float:
        """What this job counts against the budget."""
        if self.actual_usd is not None:
            return self.actual_usd
        if self.status in ("completed", "failed") and self.estimated_usd is not None:
            return self.estimated_usd
        # Started but never reported back: assume the worst case the timeout allows.
        return self.max_usd or self.estimated_usd or 0.0


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class CostLedger:
    def __init__(self, path: Path):
        self.path = Path(path)

    def _append(self, record: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    out.append(json.loads(line))
        return out

    def start(self, est: JobEstimate) -> str:
        job_id = uuid.uuid4().hex[:12]
        self._append(
            {
                "ts": _now(),
                "job_id": job_id,
                "status": "started",
                **asdict(est),
                "seconds": None,
                "actual_usd": None,
            }
        )
        return job_id

    def finish(
        self, job_id: str, est: JobEstimate, status: str, seconds: float, notes: str | None = None
    ) -> None:
        if status not in ("completed", "failed"):
            raise ValueError(status)
        self._append(
            {
                "ts": _now(),
                "job_id": job_id,
                "status": status,
                "job": est.job,
                "gpu": est.gpu,
                "seconds": round(seconds, 2),
                "estimated_usd": round(cost_usd_from_estimate(est, seconds), 6),
                "notes": notes,
            }
        )

    def record_actual(self, job_id: str, usd: float) -> None:
        if job_id not in {s.job_id for s in self.jobs()}:
            raise KeyError(f"no job {job_id!r} in {self.path}")
        self._append({"ts": _now(), "job_id": job_id, "status": "actual", "actual_usd": usd})

    def jobs(self) -> list[JobSummary]:
        merged: dict[str, dict[str, Any]] = {}
        for rec in self.records():
            job_id = rec.get("job_id")
            if not job_id:
                continue
            cur = merged.setdefault(job_id, {"job_id": job_id, "ts": rec.get("ts")})
            for key, value in rec.items():
                if key == "ts":
                    continue  # keep the start time
                if key == "status" and value == "actual":
                    continue  # an actual-cost entry doesn't change the job's outcome
                if value is not None:
                    cur[key] = value
        return [
            JobSummary(
                job_id=m["job_id"],
                ts=m.get("ts") or "",
                job=m.get("job", "?"),
                gpu=m.get("gpu"),
                status=m.get("status", "?"),
                seconds=m.get("seconds"),
                estimated_usd=m.get("estimated_usd"),
                max_usd=m.get("max_usd"),
                actual_usd=m.get("actual_usd"),
                notes=m.get("notes"),
            )
            for m in merged.values()
        ]

    def total_usd(self, month: str | None = None) -> float:
        """Total counted spend; `month` is 'YYYY-MM' (UTC) to filter."""
        return sum(j.counted_usd for j in self.jobs() if month is None or j.ts.startswith(month))


def cost_usd_from_estimate(est: JobEstimate, seconds: float) -> float:
    """Scale the estimate's hourly rate to measured seconds (no config needed)."""
    if est.expected_seconds > 0:
        rate = est.estimated_usd / est.expected_seconds
    else:
        rate = est.max_usd / est.max_seconds if est.max_seconds > 0 else 0.0
    return rate * max(seconds, 0.0)


def check_budget(config: Config, ledger: CostLedger, est: JobEstimate) -> None:
    b = config.budget
    if est.max_usd > b.max_job_usd:
        raise BudgetExceeded(
            f"worst case ${est.max_usd:.2f} exceeds budget.max_job_usd ${b.max_job_usd:.2f} "
            f"({est.describe()})"
        )
    spent = ledger.total_usd()
    if spent + est.max_usd > b.max_total_usd:
        raise BudgetExceeded(
            f"spent ${spent:.2f} + worst case ${est.max_usd:.2f} would exceed "
            f"budget.max_total_usd ${b.max_total_usd:.2f}"
        )


def run_guarded[T](
    config: Config,
    est: JobEstimate,
    run: Callable[[], T],
    *,
    dry_run: bool = False,
    ledger: CostLedger | None = None,
) -> T | None:
    """Budget-check, log and time a cloud job. Returns None on dry run (nothing is logged)."""
    ledger = ledger or CostLedger(config.costs_path)
    check_budget(config, ledger, est)
    if dry_run:
        return None
    job_id = ledger.start(est)
    t0 = time.monotonic()
    try:
        result = run()
    except BaseException as e:
        ledger.finish(job_id, est, "failed", time.monotonic() - t0, notes=type(e).__name__)
        raise
    ledger.finish(job_id, est, "completed", time.monotonic() - t0)
    return result
