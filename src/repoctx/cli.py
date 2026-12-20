"""repoctx command line: index, update, search, wiki, serve, eval, costs."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from repoctx import privacy
from repoctx.config import Config, load_config, load_repos
from repoctx.costs import BudgetExceeded, CostLedger, estimate_job, run_guarded

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
costs_app = typer.Typer(help="Cloud spend from ~/.repoctx/costs.jsonl.")
app.add_typer(costs_app, name="costs")

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", help="Path to config.yaml (default: ./config.yaml).")
]


def _cfg(ctx: typer.Context) -> Config:
    if ctx.obj is None:
        ctx.obj = load_config(None)
    return ctx.obj


@app.callback()
def main(ctx: typer.Context, config: ConfigOpt = None) -> None:
    ctx.obj = load_config(config)


# ---------------------------------------------------------------- costs


@costs_app.callback(invoke_without_command=True)
def costs(
    ctx: typer.Context,
    month: Annotated[bool, typer.Option("--month", help="Only the current month (UTC).")] = False,
) -> None:
    """Print every logged cloud job and the running total."""
    if ctx.invoked_subcommand:
        return
    cfg = _cfg(ctx)
    ledger = CostLedger(cfg.costs_path)
    month_key = datetime.now(UTC).strftime("%Y-%m") if month else None
    jobs = [j for j in ledger.jobs() if month_key is None or j.ts.startswith(month_key)]
    if not jobs:
        typer.echo(f"No jobs logged in {cfg.costs_path}" + (f" for {month_key}" if month else ""))
    else:
        typer.echo(
            f"{'started (UTC)':<26}{'job_id':<14}{'job':<22}{'gpu':<7}{'status':<11}"
            f"{'secs':>8}{'est $':>10}{'actual $':>10}{'counted $':>11}"
        )
        for j in jobs:
            secs = f"{j.seconds:.0f}" if j.seconds is not None else "-"
            est = f"{j.estimated_usd:.4f}" if j.estimated_usd is not None else "-"
            act = f"{j.actual_usd:.4f}" if j.actual_usd is not None else "-"
            typer.echo(
                f"{j.ts:<26}{j.job_id:<14}{j.job[:21]:<22}{(j.gpu or '-'):<7}{j.status:<11}"
                f"{secs:>8}{est:>10}{act:>10}{j.counted_usd:>11.4f}"
            )
    total = ledger.total_usd(month_key)
    all_time = ledger.total_usd()
    label = f"Total {month_key}" if month else "Total"
    cap, job_cap = cfg.budget.max_total_usd, cfg.budget.max_job_usd
    typer.echo(
        f"{label}: ${total:.4f}   (all time ${all_time:.4f} of ${cap:.2f} cap, "
        f"${cap - all_time:.2f} left; per-job cap ${job_cap:.2f})"
    )


@costs_app.command("record-actual")
def costs_record_actual(
    ctx: typer.Context,
    job_id: Annotated[str, typer.Argument(help="job_id from `repoctx costs`.")],
    usd: Annotated[float, typer.Argument(help="Actual cost from the Modal dashboard.")],
) -> None:
    """Record the actual billed cost of a job (from the Modal usage page)."""
    ledger = CostLedger(_cfg(ctx).costs_path)
    try:
        ledger.record_actual(job_id, usd)
    except KeyError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    typer.echo(f"Recorded ${usd:.4f} for {job_id}")


# ---------------------------------------------------------------- smoke test


@app.command()
def smoke(
    ctx: typer.Context,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Estimate only.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask for confirmation.")] = False,
) -> None:
    """Phase 0: run nvidia-smi on a Modal T4 (cost-estimated, budget-checked, logged)."""
    from repoctx import modal_smoke as ms

    cfg = _cfg(ctx)
    est = estimate_job(
        cfg,
        job="smoke:nvidia-smi",
        gpu=ms.GPU,
        expected_seconds=ms.EXPECTED_WALL_S,
        max_seconds=ms.TIMEOUT_S + ms.STARTUP_MARGIN_S,
        cpu_cores=ms.CPU_CORES,
        memory_gib=ms.MEMORY_MIB / 1024,
    )
    typer.echo(f"Estimate: {est.describe()}")
    ledger = CostLedger(cfg.costs_path)
    try:
        if dry_run:
            run_guarded(cfg, est, ms.run_remote, dry_run=True, ledger=ledger)
            typer.echo("Dry run: within budget, nothing started, nothing logged.")
            return
        if not yes and not typer.confirm("Start the job?"):
            raise typer.Exit(1)
        result = run_guarded(cfg, est, ms.run_remote, ledger=ledger)
    except BudgetExceeded as e:
        typer.echo(f"Refused: {e}", err=True)
        raise typer.Exit(2) from None
    assert result is not None
    typer.echo(result["stdout"] or result["stderr"])
    typer.echo(f"nvidia-smi exit code {result['returncode']}, in-container {result['seconds']}s")
    last = ledger.jobs()[-1]
    typer.echo(f"Logged job {last.job_id}: {last.seconds}s, ~${last.counted_usd:.4f}")
    if result["returncode"] != 0:
        raise typer.Exit(1)


# ---------------------------------------------------------------- config


@app.command("check-config")
def check_config(
    ctx: typer.Context,
    repos: Annotated[
        Path | None, typer.Option("--repos", help="Path to repos.yaml (default: ./repos.yaml).")
    ] = None,
) -> None:
    """Validate config.yaml and repos.yaml. Private repos are counted, never named."""
    cfg = _cfg(ctx)
    typer.echo(f"data_dir: {cfg.data_dir}")
    typer.echo(
        f"budget: ${cfg.budget.max_total_usd:.2f} total, ${cfg.budget.max_job_usd:.2f} per job"
    )
    typer.echo(f"mcp.expose_private: {cfg.mcp.expose_private}")
    try:
        rf = load_repos(repos)
    except FileNotFoundError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    shareable = [r for r in rf.repos if not privacy.is_private(r)]
    n_private = len(rf.repos) - len(shareable)
    typer.echo(f"shareable repos ({len(shareable)}):")
    for r in shareable:
        exists = "ok" if r.path.exists() else "MISSING"
        typer.echo(f"  {r.name:<24} {exists:<8} {','.join(r.languages) or '-'}  {r.path}")
    typer.echo(f"private repos: {n_private}")


# ---------------------------------------------------------------- later phases

_LATER = {
    "index": 2,
    "update": 2,
    "search": 2,
    "wiki": 4,
    "serve": 5,
    "eval": 1,
}


def _not_yet(name: str, phase: int) -> None:
    def cmd() -> None:
        typer.echo(f"`repoctx {name}` is not implemented yet (Phase {phase}).", err=True)
        raise typer.Exit(2)

    cmd.__doc__ = f"(Phase {phase}, not implemented yet)"
    app.command(name, context_settings={"allow_extra_args": True, "ignore_unknown_options": True})(
        cmd
    )


for _name, _phase in _LATER.items():
    _not_yet(_name, _phase)
