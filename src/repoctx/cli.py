"""repoctx command line: index, update, search, wiki, serve, eval, costs."""

from __future__ import annotations

import io
import os
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import typer

from repoctx import privacy
from repoctx.config import (
    Config,
    RepoConfig,
    load_config,
    load_repos,
    resolve_config_path,
    resolve_repos_path,
)
from repoctx.costs import BudgetExceeded, CostLedger, estimate_job, run_guarded
from repoctx.evals import grading, judge, mining, preflight, retrieval, reword, runner
from repoctx.evals import report as report_mod
from repoctx.evals.tasks import ResolvedTask, TaskFileError, load_tasks, validate_all
from repoctx.index import embed, encoder, query_server, store, walker
from repoctx.search import hybrid
from repoctx.wiki import build as wiki_build
from repoctx.wiki import plan as wiki_plan
from repoctx.wiki import render as wiki_render
from repoctx.wiki import source as wiki_source
from repoctx.wiki.prompts import PROMPT_VERSION, Prompt

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)
costs_app = typer.Typer(help="Cloud spend from ~/.repoctx/costs.jsonl.")
app.add_typer(costs_app, name="costs")
wiki_app = typer.Typer(no_args_is_help=True, help="Summaries of a repo, written by a model.")
app.add_typer(wiki_app, name="wiki")

ConfigOpt = Annotated[
    Path | None, typer.Option("--config", help="Path to config.yaml (default: ./config.yaml).")
]


def _config_option(ctx: typer.Context) -> Path | None:
    return ctx.find_root().params.get("config")


def _cfg(ctx: typer.Context) -> Config:
    if ctx.obj is None:
        ctx.obj = load_config(None)
    return ctx.obj


@app.callback()
def main(ctx: typer.Context, config: ConfigOpt = None) -> None:
    if ctx.invoked_subcommand != "serve":  # it runs in other folders and loads its own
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


# ---------------------------------------------------------------- index and search

ReposOpt = Annotated[
    Path | None, typer.Option("--repos", help="Path to repos.yaml (default: ./repos.yaml).")
]


def _index_repo(
    ctx: typer.Context, name: str, repos_file: Path | None, *, at: str | None, full: bool
) -> None:
    """Index one repo. Private repos are allowed, because only counts are ever printed."""
    try:
        repo = load_repos(repos_file).get(name)
    except KeyError:
        typer.echo(f"no repo named {name!r} in repos.yaml", err=True)
        raise typer.Exit(1) from None
    try:
        commit = walker.resolve_commit(repo.path, at) if at else None
        path = store.index_path(repo, _cfg(ctx).data_dir, commit)
        s = store.build_index(repo, path, commit=commit, full=full)
    except Exception as e:
        # A private repo's error could quote its paths or code.
        detail = type(e).__name__ if privacy.is_private(repo) else f"{type(e).__name__}: {e}"
        typer.echo(f"{repo.name}: indexing failed ({detail})", err=True)
        raise typer.Exit(1) from None
    where = f"commit {s.commit[:10]}" if at else "working tree"
    skipped = ", ".join(f"{n} {reason}" for reason, n in s.skipped.most_common()) or "none"
    typer.echo(
        f"{repo.name} ({where}): {s.files} files, {s.chunks} chunks in {s.seconds:.1f}s "
        f"({s.mode}: {s.parsed} files read, {s.removed} removed). Skipped: {skipped}"
    )


@app.command("index")
def index_cmd(
    ctx: typer.Context,
    repo: Annotated[str, typer.Argument(help="Repo name from repos.yaml.")],
    at: Annotated[
        str | None, typer.Option("--at", help="Index this commit instead of the working tree.")
    ] = None,
    repos_file: ReposOpt = None,
) -> None:
    """Build a repo's search index from scratch. Prints counts only."""
    _index_repo(ctx, repo, repos_file, at=at, full=True)


@app.command("update")
def update_cmd(
    ctx: typer.Context,
    repo: Annotated[str, typer.Argument(help="Repo name from repos.yaml.")],
    repos_file: ReposOpt = None,
) -> None:
    """Refresh a repo's index: only new and changed files are read again."""
    _index_repo(ctx, repo, repos_file, at=None, full=False)


@app.command("embed")
def embed_cmd(
    ctx: typer.Context,
    repo: Annotated[str, typer.Argument(help="Repo name from repos.yaml. Index it first.")],
    at: Annotated[
        list[str] | None,
        typer.Option("--at", help="Embed the index of a commit (repeatable: all in one job)."),
    ] = None,
    where: Annotated[
        str | None, typer.Option(help="local or modal (default: embed.where in config.yaml).")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show the amount of work and the cost.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask for confirmation.")] = False,
    repos_file: ReposOpt = None,
) -> None:
    """Optional: embed a repo's chunks, so search also finds code by meaning (hybrid).

    Only chunks without an embedding are processed, so an interrupted run can be continued.
    """
    cfg = _cfg(ctx)
    where = where or cfg.embed.where
    if where not in ("local", "modal"):
        raise typer.BadParameter("must be local or modal", param_hint="--where")
    try:
        r = load_repos(repos_file).get(repo)
    except KeyError:
        typer.echo(f"no repo named {repo!r} in repos.yaml", err=True)
        raise typer.Exit(1) from None
    model = embed.model_key(cfg.embed)
    vectors = embed.vectors_path(r, cfg.data_dir)
    saved = 0

    def progress(n: int) -> None:
        nonlocal saved
        if n * 10 // len(texts) > saved * 10 // len(texts):
            typer.echo(f"  {n}/{len(texts)}")
        saved = n

    try:
        todo: dict[str, str] = {}
        for commit in [walker.resolve_commit(r.path, a) for a in at] if at else [None]:
            with (
                store.open_index(store.index_path(r, cfg.data_dir, commit)) as con,
                embed.with_vectors(con, vectors),
            ):
                todo |= embed.missing(con, model)
        texts = list(todo.values())
        typer.echo(f"{r.name}: {len(texts)} chunks to embed ({sum(map(len, texts))} characters)")
        if not texts:
            return
        if where == "local":
            if not dry_run:
                results = embed.encode_locally(cfg.embed, texts)
                embed.save(vectors, model, list(todo), results, progress)
        elif not _embed_on_modal(cfg, r, texts, list(todo), vectors, progress, dry_run, yes):
            return
    except KeyboardInterrupt:
        typer.echo(f"Stopped. {saved} embeddings are saved; run it again to continue.", err=True)
        raise typer.Exit(130) from None
    except BudgetExceeded as e:
        typer.echo(f"Refused: {e}", err=True)
        raise typer.Exit(2) from None
    except encoder.EmbeddingsNotInstalled as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    except typer.Exit:
        raise
    except Exception as e:
        # A private repo's error could quote its paths or code.
        detail = type(e).__name__ if privacy.is_private(r) else f"{type(e).__name__}: {e}"
        typer.echo(
            f"{r.name}: embedding failed ({detail}). {saved} embeddings are saved; "
            "run it again to continue.",
            err=True,
        )
        raise typer.Exit(1) from None
    if not dry_run:
        typer.echo(f"{r.name}: saved {saved} embeddings")


@app.command("embed-server")
def embed_server_cmd(
    ctx: typer.Context,
    minutes: Annotated[
        int, typer.Option(min=1, max=360, help="Stop by itself after this long.")
    ] = 60,
    stop: Annotated[bool, typer.Option("--stop", help="Stop the one that is running.")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show only the cost.")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask for confirmation.")] = False,
) -> None:
    """Embed search questions on a rented GPU, for a model too big for this computer.

    Other repoctx commands use it while it runs, if they have the same embed.query_url in their
    config. Every search question is then sent to Modal, also those about private repos.
    """
    from repoctx.index import modal_embed, modal_query

    cfg = _cfg(ctx)
    url, model = cfg.embed.query_url, embed.model_key(cfg.embed)
    if not url:
        typer.echo("Set embed.query_url in the config, e.g. http://127.0.0.1:8765", err=True)
        raise typer.Exit(1)
    if stop:
        try:
            query_server.stop(url)
        except query_server.QueryServerError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from None
        typer.echo("Stopping.")
        return
    est = estimate_job(
        cfg,
        job="embed-server",
        gpu=modal_embed.PRICED_AS,
        expected_seconds=modal_query.EXPECTED_STARTUP_S + minutes * 60,
        max_seconds=modal_query.max_seconds(minutes),
        cpu_cores=modal_embed.CPU_CORES,
        memory_gib=modal_embed.MEMORY_MIB / 1024,
    )
    typer.echo(f"Estimate: {est.describe()}")
    ledger = CostLedger(cfg.costs_path)

    def job() -> int:
        # The address comes first: if it's taken, no GPU is started.
        with (
            query_server.QueryServer(url, model, lambda prompt: encode(prompt)) as server,
            modal_query.running(cfg.embed.model_id, cfg.embed.revision) as encode,
        ):
            typer.echo("Starting the GPU and loading the model...")
            encode(cfg.embed.query_prompt)
            typer.echo(f"Ready: {model} at {url}, for {minutes} minutes")
            server.run(minutes * 60)
            return server.answered

    try:
        run_guarded(cfg, est, job, dry_run=True, ledger=ledger)
        if dry_run:
            typer.echo("Dry run: within budget, nothing started, nothing logged.")
            return
        if not yes and not typer.confirm("Start the GPU?"):
            raise typer.Exit(1)
        answered = run_guarded(cfg, est, job, ledger=ledger)
    except BudgetExceeded as e:
        typer.echo(f"Refused: {e}", err=True)
        raise typer.Exit(2) from None
    except typer.Exit:
        raise
    except Exception as e:
        typer.echo(f"The embedding server failed ({type(e).__name__}: {e})", err=True)
        raise typer.Exit(1) from None
    last = [j for j in ledger.jobs() if j.job == est.job][-1]
    typer.echo(f"Stopped after {answered} questions: {last.seconds}s, ~${last.counted_usd:.4f}")


def _embed_on_modal(
    cfg: Config,
    repo: RepoConfig,
    texts: list[str],
    hashes: list[str],
    vectors: Path,
    progress: Callable[[int], None],
    dry_run: bool,
    yes: bool,
) -> bool:
    from repoctx.index import modal_embed as me

    max_seconds = me.TIMEOUT_S + me.STARTUP_TIMEOUT_S
    expected = me.expected_seconds(texts)
    est = estimate_job(
        cfg,
        job=f"embed:{privacy.repo_log_label(repo)}",
        gpu=me.PRICED_AS,
        expected_seconds=min(expected, max_seconds),
        max_seconds=max_seconds,
        cpu_cores=me.CPU_CORES,
        memory_gib=me.MEMORY_MIB / 1024,
    )
    typer.echo(f"Estimate: {est.describe()}")
    if expected > max_seconds:
        typer.echo("This won't finish within the time limit; run it again to continue.")
    ledger = CostLedger(cfg.costs_path)
    model = embed.model_key(cfg.embed)

    def job() -> int:
        results = me.run_remote(cfg.embed.model_id, cfg.embed.revision, texts)
        return embed.save(vectors, model, hashes, results, progress)

    if dry_run:
        run_guarded(cfg, est, job, dry_run=True, ledger=ledger)
        typer.echo("Dry run: within budget, nothing started, nothing logged.")
        return False
    if privacy.is_private(repo):
        typer.echo("This sends code from a PRIVATE repo to Modal. It isn't stored there.")
    if not yes and not typer.confirm("Start the job?"):
        raise typer.Exit(1)
    run_guarded(cfg, est, job, ledger=ledger)
    last = [j for j in ledger.jobs() if j.job == est.job][-1]  # others may run at the same time
    typer.echo(f"Logged job {last.job_id}: {last.seconds}s, ~${last.counted_usd:.4f}")
    return True


@wiki_app.command("build")
def wiki_build_cmd(
    ctx: typer.Context,
    repo: Annotated[str, typer.Argument(help="Repo name from repos.yaml.")],
    at: Annotated[str | None, typer.Option("--at", help="Describe this commit.")] = None,
    only: Annotated[
        str | None, typer.Option("--only", help="Describe just the code under this folder.")
    ] = None,
    writer: Annotated[
        str | None, typer.Option("--writer", help="claude or modal (default: wiki.writer).")
    ] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Show the amount of work and the cost.")
    ] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Don't ask for confirmation.")] = False,
    repos_file: ReposOpt = None,
) -> None:
    """Write the wiki: overview, conventions, internal API, a page per package, AGENTS.md draft.

    Answers are saved as they come in, so an interrupted build continues where it stopped.
    """
    cfg = _cfg(ctx)
    try:
        r = load_repos(repos_file).get(repo)
    except KeyError:
        typer.echo(f"no repo named {repo!r} in repos.yaml", err=True)
        raise typer.Exit(1) from None
    try:
        _build_wiki(cfg, r, at, only, writer, dry_run, yes)
    except KeyboardInterrupt:
        typer.echo("Stopped. The answers so far are saved; run it again to continue.", err=True)
        raise typer.Exit(130) from None
    except (BudgetExceeded, privacy.PrivacyError) as e:
        typer.echo(f"Refused: {e}", err=True)
        raise typer.Exit(2) from None
    except typer.Exit:
        raise
    except Exception as e:
        # A private repo's error could quote its paths or code.
        detail = type(e).__name__ if privacy.is_private(r) else f"{type(e).__name__}: {e}"
        typer.echo(f"{r.name}: building the wiki failed ({detail}).", err=True)
        raise typer.Exit(1) from None


def _build_wiki(
    cfg: Config,
    repo: RepoConfig,
    at: str | None,
    only: str | None,
    writer: str | None,
    dry_run: bool,
    yes: bool,
) -> None:
    # Claude is refused for private repos, so there the other writer is the usual one.
    usual = "modal" if privacy.is_private(repo) else cfg.wiki.writer
    if writer:
        if writer not in ("claude", "modal"):
            raise typer.BadParameter("--writer is claude or modal")
        cfg = cfg.model_copy(update={"wiki": cfg.wiki.model_copy(update={"writer": writer})})
    if cfg.wiki.writer == "claude" and privacy.is_private(repo):  # before its code is read
        raise privacy.PrivacyError(
            f"{repo.name} is private, so Claude can't write its wiki. Use --writer modal."
        )
    commit = walker.resolve_commit(repo.path, at) if at else None
    index = store.index_path(repo, cfg.data_dir, commit)
    store.build_index(repo, index, commit=commit, full=False)
    source = walker.Source(repo.path, repo.languages, commit)
    with store.open_index(index) as con:
        view = wiki_source.load_view(repo.name, source, con)
    if only:
        view = view.only(only)
    count = wiki_plan.load_counter(cfg.wiki)
    builder = wiki_build.Builder(view, cfg.wiki, count)
    typer.echo(
        f"{repo.name} at {view.commit[:12]}: {len(builder.sources)} source files"
        f" in {len(builder.packages)} packages"
    )
    if not builder.sources:
        typer.echo("Nothing to describe.", err=True)
        raise typer.Exit(1)
    answers = wiki_build.Answers(index.with_name("wiki-answers.sqlite"), cfg.wiki)
    planner = wiki_plan.Planner(count, answers, cfg.wiki.throughput_assumptions)
    wiki = builder.build(planner)
    for n, x in enumerate(planner.rounds, 1):
        time = f", ~{x.seconds:.0f}s" if cfg.wiki.writer == "modal" else ""
        typer.echo(
            f"  round {n}: {x.prompts} prompts, {x.tokens_in:,} tokens in, up to {x.tokens_out:,}"
            f" out{time}" + (f" ({x.saved} answers saved earlier)" if x.saved else "")
        )
    measured = None
    if planner.calls:
        write = _write_with_claude if cfg.wiki.writer == "claude" else _write_on_modal
        done = write(cfg, repo, builder, answers, planner, dry_run, yes)
        if done is None:
            return
        wiki, measured = done
    elif dry_run:
        typer.echo("Everything was answered before, so building it costs nothing.")
        return
    docs = wiki_render.documents(wiki, cfg.wiki.written_by.partition("@")[0])
    variant = cfg.wiki.writer if cfg.wiki.writer != usual else None
    folder = wiki_render.wiki_dir(repo, cfg.data_dir, commit, only, variant)
    info = {
        "commit": view.commit,
        "only": only,
        "model": cfg.wiki.written_by,
        "prompt_version": PROMPT_VERSION,
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "measured": measured,
    }
    wiki_render.write(folder, docs, info)
    t = wiki_render.total(docs)
    typer.echo(
        f"{repo.name}: {len(docs)} pages in {folder}\n"
        f"  {t.ratio:.1%} of {t.checked} names and paths found ({t.in_code} in code,"
        f" {t.in_text} as text, {len(t.unverified)} not found)"
    )
    c = wiki.results.get("conventions")
    if c:
        typer.echo(f"  conventions: {c.claims - c.uncited} of {c.claims} have a valid source line")


Written = tuple[wiki_build.Wiki, dict[str, Any]]  # the wiki and what was measured


def _write_with_claude(
    cfg: Config,
    repo: RepoConfig,
    builder: wiki_build.Builder,
    answers: wiki_build.Answers,
    planner: wiki_plan.Planner,
    dry_run: bool,
    yes: bool,
) -> Written | None:
    from repoctx.wiki import claude_job

    w = cfg.wiki
    usd = claude_job.estimate(w, planner.rounds)
    typer.echo(
        f"Estimate: {sum(r.prompts for r in planner.rounds)} sessions with {w.written_by}, about"
        f" ${usd:.2f} of Claude usage at API rates. Stops above ${w.claude_max_usd:.2f}."
    )
    if usd > w.claude_max_usd:
        raise BudgetExceeded(f"${usd:.2f} is over wiki.claude_max_usd (${w.claude_max_usd:.2f})")
    if dry_run:
        typer.echo("Dry run: nothing started.")
        return None
    if not yes and not typer.confirm("Send this repo's code to Claude and start?"):
        raise typer.Exit(1)
    measured = claude_job.Measured()
    try:
        wiki = builder.build(claude_job.writer(repo, cfg.eval, w, answers, measured))
    finally:
        typer.echo(
            f"Claude usage: ${measured.usd:.2f} (API rates), {measured.tokens_in:,} tokens in,"
            f" {measured.tokens_out:,} out, {measured.seconds:.0f}s"
        )
    return wiki, asdict(measured)


def _write_on_modal(
    cfg: Config,
    repo: RepoConfig,
    builder: wiki_build.Builder,
    answers: wiki_build.Answers,
    planner: wiki_plan.Planner,
    dry_run: bool,
    yes: bool,
) -> Written | None:
    from repoctx.wiki import modal_job

    most = modal_job.STARTUP_TIMEOUT_S + planner.calls * (planner.timeout + modal_job.IDLE_S)
    est = estimate_job(
        cfg,
        job=f"wiki:{privacy.repo_log_label(repo)}",
        gpu=cfg.wiki.gpu,
        expected_seconds=planner.seconds,
        max_seconds=max(most, planner.seconds),
        cpu_cores=modal_job.CPU_CORES,
        memory_gib=modal_job.MEMORY_MIB / 1024,
    )
    typer.echo(f"Estimate: {est.describe()}")

    def job() -> tuple[wiki_build.Wiki, modal_job.Measured]:
        with modal_job.session(cfg.wiki, planner.timeout, planner.calls) as (ask, measured):

            def generate(prompts: list[Prompt]) -> dict[str, str]:
                out = answers.get(prompts)
                todo = [p for p in prompts if p.id not in out]
                for call in wiki_plan.calls(todo, planner.count, planner.t):
                    answered = list(zip(call, ask(call), strict=True))
                    answers.put(answered)
                    out |= {p.id: text for p, text in answered}
                return out

            return builder.build(generate), measured

    if dry_run:
        run_guarded(cfg, est, job, dry_run=True)
        typer.echo("Dry run: within budget, nothing started, nothing logged.")
        return None
    if privacy.is_private(repo):
        typer.echo("This sends code from a PRIVATE repo to Modal. It isn't stored there.")
    if not yes and not typer.confirm("Start the job?"):
        raise typer.Exit(1)
    ledger = CostLedger(cfg.costs_path)
    done = run_guarded(cfg, est, job, ledger=ledger)
    assert done  # only a dry run returns nothing
    wiki, measured = done
    last = [j for j in ledger.jobs() if j.job == est.job][-1]
    typer.echo(f"Logged job {last.job_id}: {last.seconds}s, ~${last.counted_usd:.4f}")
    typer.echo(
        f"Measured: {measured.load_seconds:.0f}s to load the model, {measured.seconds:.0f}s for"
        f" {measured.tokens_in:,} tokens in and {measured.tokens_out:,} out"
        f" ({measured.cut_off} answers cut off)"
    )
    return wiki, asdict(measured)


ModeOpt = Annotated[
    str | None,
    typer.Option("--mode", help="auto, bm25, dense or hybrid (default: search.mode in config)."),
]


def _with_mode(cfg: Config, mode: str | None) -> Config:
    if mode is None:
        return cfg
    if mode not in ("auto", "bm25", "dense", "hybrid"):
        raise typer.BadParameter("must be auto, bm25, dense or hybrid", param_hint="--mode")
    return cfg.model_copy(update={"search": cfg.search.model_copy(update={"mode": mode})})


@app.command("search")
def search_cmd(
    ctx: typer.Context,
    query: Annotated[str, typer.Argument(help="A question, words or a name.")],
    repo: Annotated[
        str | None, typer.Option("--repo", "-r", help="Repo name (default: all indexed ones).")
    ] = None,
    k: Annotated[int | None, typer.Option("-k", min=1, help="Number of results.")] = None,
    at: Annotated[str | None, typer.Option("--at", help="Search the index of a commit.")] = None,
    full: Annotated[bool, typer.Option("--full", help="Print the whole chunks.")] = False,
    mode: ModeOpt = None,
    profile: Annotated[
        str, typer.Option(help="agents (shareable repos only) or local.")
    ] = "agents",
    repos_file: ReposOpt = None,
) -> None:
    """Search the indexed code. Private repos need --profile local and mcp.expose_private."""
    cfg = _with_mode(_cfg(ctx), mode)
    k = k or cfg.search.k_default
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")
    try:
        registry = privacy.RepoRegistry(
            load_repos(repos_file).repos, privacy.Profile.from_name(profile, cfg)
        )
        repos = [registry.get(repo)] if repo else registry.visible()
        if at and not repo:
            raise ValueError("--at needs --repo")
        commit = walker.resolve_commit(repos[0].path, at) if at else None
        encode_query = embed.QueryEncoder(cfg.embed)
        found = hybrid.search_repos(cfg, repos, query, k, encode_query, commit)
    except (
        privacy.PrivacyError,
        ValueError,
        walker.WalkError,
        store.IndexUnavailable,
        encoder.EmbeddingsNotInstalled,
        query_server.QueryServerError,
    ) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    for note in found.notes:
        typer.echo(note, err=True)
    if not found.hits:
        typer.echo("No results.")
    for n, (name, h) in enumerate(found.hits, 1):
        prefix = "" if repo else f"{name}:"
        typer.echo(
            f"{n:>2}. {prefix}{h.path}:{h.start_line}-{h.end_line}  "
            f"{h.symbol or '-'} ({h.kind})  {h.score:.3g}"
        )
        if full:
            typer.echo("\n".join(f"    {line}" for line in h.text.split("\n")) + "\n")


# ---------------------------------------------------------------- MCP server


@app.command()
def serve(
    ctx: typer.Context,
    profile: Annotated[
        str, typer.Option(help="agents (shareable repos only) or local.")
    ] = "agents",
    repo: Annotated[
        str | None, typer.Option("--repo", "-r", help="Serve only this repo (default: all).")
    ] = None,
    at: Annotated[
        str | None, typer.Option("--at", help="Serve the index and wiki of a commit.")
    ] = None,
    wiki: Annotated[
        bool, typer.Option("--wiki", help="Also offer the tools that read the wiki.")
    ] = False,
    repos_file: ReposOpt = None,
) -> None:
    """Start the MCP server on stdin and stdout. Coding agents start it themselves: docs/mcp.md."""
    from repoctx import mcp_server  # here, because loading the MCP package takes a second

    repos_path = resolve_repos_path(repos_file)
    try:
        # An agent starts this in its own folder, where config.yaml may be another program's.
        cfg = load_config(_config_option(ctx), repos_path.parent)
        registry = privacy.RepoRegistry(
            load_repos(repos_path).repos, privacy.Profile.from_name(profile, cfg)
        )
        if at and not repo:
            raise ValueError("--at needs --repo")
        commit = None
        if repo:
            only = registry.get(repo)
            registry = privacy.RepoRegistry([only], registry.profile)
            commit = walker.resolve_commit(only.path, at) if at else None
        folder = Path(os.environ.get("CLAUDE_PROJECT_DIR") or Path.cwd())
        server = mcp_server.create_server(cfg, registry, commit=commit, folder=folder, wiki=wiki)
    except (privacy.PrivacyError, ValueError, FileNotFoundError, walker.WalkError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    server.run()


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


# ---------------------------------------------------------------- eval

eval_app = typer.Typer(no_args_is_help=True, help="Eval harness (shareable repos only).")
app.add_typer(eval_app, name="eval")


def _eval_repos(repos_file: Path | None, names: list[str] | None) -> list[RepoConfig]:
    """Shareable repos to work on; asking for a private or unknown repo is an error."""
    registry = privacy.RepoRegistry(load_repos(repos_file).repos, privacy.AGENTS)
    try:
        return [registry.get(n) for n in names] if names else registry.visible()
    except privacy.PrivacyError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None


@eval_app.command("mine")
def eval_mine(
    repo: Annotated[
        list[str] | None, typer.Option("--repo", "-r", help="Repo name (repeatable). Default: all.")
    ] = None,
    cutoff: Annotated[
        str | None, typer.Option(help="Cutoff commit (single repo only). Default: eval_cutoff.")
    ] = None,
    since: Annotated[
        str | None, typer.Option(help="Use the last commit before this date (YYYY-MM-DD) as C.")
    ] = None,
    compare: Annotated[
        str | None,
        typer.Option(
            help="Comma-separated dates: print candidate counts per cutoff, write nothing."
        ),
    ] = None,
    out_dir: Annotated[Path, typer.Option(help="Where <repo>.yaml files go.")] = Path(
        "eval/candidates"
    ),
    kind: Annotated[
        str, typer.Option(help="fix (bug-fix tasks) or feature (sources for convention tasks).")
    ] = "fix",
    max_source_files: int = mining.DEFAULT_MAX_SOURCE_FILES,
    max_source_lines: int = mining.DEFAULT_MAX_SOURCE_LINES,
    repos_file: ReposOpt = None,
) -> None:
    """List candidate bug-fix commits made after each repo's cutoff commit C."""
    repos = _eval_repos(repos_file, repo)
    limits = mining.Limits(max_source_files, max_source_lines)
    if kind not in mining.KINDS:
        typer.echo(f"--kind must be one of: {', '.join(mining.KINDS)}", err=True)
        raise typer.Exit(1)
    if cutoff and len(repos) != 1:
        typer.echo("--cutoff needs exactly one --repo", err=True)
        raise typer.Exit(1)
    for r in repos:
        try:
            if compare:
                days = [d.strip() for d in compare.split(",") if d.strip()]
                options = mining.compare_cutoffs(r.name, r.path, days, limits=limits)
                typer.echo(f"{r.name}:")
                typer.echo(
                    f"  {'before':<12}{'cutoff':<12}{'cutoff date':<27}{'commits':>8}{'cands':>7}"
                )
                for opt in options:
                    typer.echo(
                        f"  {opt.day:<12}{opt.cutoff[:10]:<12}{opt.cutoff_date:<27}"
                        f"{opt.commits_after:>8}{opt.candidates_after:>7}"
                    )
                continue
            if cutoff:
                c = cutoff
            elif since:
                c = mining.last_commit_before(r.path, since)
            elif r.eval_cutoff:
                c = r.eval_cutoff
            else:
                typer.echo(
                    f"{r.name}: no eval_cutoff in repos.yaml; pass --since or --cutoff", err=True
                )
                raise typer.Exit(1)
            result = mining.mine(r.name, r.path, c, limits=limits, kind=kind)
        except (mining.GitError, ValueError) as e:
            typer.echo(f"{r.name}: {e}", err=True)
            raise typer.Exit(1) from None
        out = out_dir / (f"{r.name}.yaml" if kind == "fix" else f"{r.name}.features.yaml")
        mining.write_candidates(result, out)
        typer.echo(
            f"{r.name}: {len(result.candidates)} {kind} candidates from "
            f"{result.commits_scanned} commits after {result.cutoff[:10]} "
            f"({result.cutoff_date[:10]}) -> {out}"
        )


TasksDirOpt = Annotated[Path, typer.Option("--tasks-dir", help="Folder with task YAML files.")]
RunsDirOpt = Annotated[Path, typer.Option("--runs-dir", help="Where run records go.")]
GradesOpt = Annotated[Path, typer.Option("--grades", help="Blind grades file.")]
WordingsOpt = Annotated[Path, typer.Option("--wordings", help="The questions in other words.")]
TASK_TARGETS = {"bugfix": 15, "qa": 25, "convention": 7}


def _resolved_tasks(tasks_dir: Path, repos_file: Path | None) -> list[ResolvedTask]:
    try:
        tasks = load_tasks(tasks_dir)
    except TaskFileError as e:
        for p in e.problems:
            typer.echo(f"ERROR {p}", err=True)
        raise typer.Exit(1) from None
    registry = privacy.RepoRegistry(load_repos(repos_file).repos, privacy.AGENTS)
    checked = validate_all(tasks, registry)
    for p in checked.problems:
        typer.echo(f"ERROR {p}", err=True)
    if checked.problems:
        raise typer.Exit(1)
    return checked.resolved


@eval_app.command("validate")
def eval_validate(tasks_dir: TasksDirOpt = Path("eval/tasks"), repos_file: ReposOpt = None) -> None:
    """Check every task file: schema, repo, cutoff and leakage rules."""
    resolved = _resolved_tasks(tasks_dir, repos_file)
    for rt in resolved:
        for w in rt.warnings:
            typer.echo(f"WARNING {rt.task.source}: task {rt.id}: {w}")
    counts = Counter((rt.repo.name, rt.task.type) for rt in resolved)
    repos = sorted({repo for repo, _ in counts})
    typer.echo(f"{'repo':<12}" + "".join(f"{t:>12}" for t in TASK_TARGETS))
    for repo in repos:
        typer.echo(f"{repo:<12}" + "".join(f"{counts[(repo, t)]:>12}" for t in TASK_TARGETS))
    totals = Counter(rt.task.type for rt in resolved)
    typer.echo(
        f"{'total':<12}" + "".join(f"{f'{totals[t]}/{n}':>12}" for t, n in TASK_TARGETS.items())
    )
    typer.echo(f"{len(resolved)} tasks OK")


def _run_line(rec: dict) -> str:
    claude = rec.get("claude") or {}
    parts = [rec.get("status", "?")]
    if "passed" in rec:
        parts.append("PASS" if rec["passed"] else "FAIL")
    if "qa" in rec:
        parts.append(f"file_hit={rec['qa']['file_hit']}")
    if rec.get("wall_seconds") is not None:
        parts.append(f"{rec['wall_seconds']:.0f}s")
    if claude.get("num_turns") is not None:
        parts.append(f"{claude['num_turns']} turns")
    if (claude.get("tokens") or {}).get("total"):
        parts.append(f"{claude['tokens']['total']:,} tokens")
    if rec.get("error"):
        parts.append(rec["error"])
    if rec.get("cleanup_error"):
        parts.append("checkout not deleted")
    return ", ".join(parts)


def _check_eval_data(cfg: Config, tasks: list[ResolvedTask], mcp_config: str) -> None:
    """The agent needs the index (and wiki) its MCP server reads, or the runs would be wasted."""
    at_checkout, wiki = "{checkout}" in mcp_config, '"--wiki"' in mcp_config
    needed = {(rt.repo.name, rt.checkout if at_checkout else rt.cutoff): rt.repo for rt in tasks}
    missing = []
    for (_, commit), repo in needed.items():
        if not store.index_path(repo, cfg.data_dir, commit).exists():
            missing.append(f"repoctx index {repo.name} --at {commit[:12]}")
        wiki_dir = wiki_render.wiki_dir(repo, cfg.data_dir, commit)
        if wiki and not (wiki_dir / "overview.md").exists():
            missing.append(f"repoctx wiki build {repo.name} --at {commit[:12]}")
    if missing:
        typer.echo("Run these first:\n  " + "\n  ".join(missing), err=True)
        raise typer.Exit(1)


@eval_app.command("run")
def eval_run(
    ctx: typer.Context,
    cond: Annotated[str, typer.Option("--cond", help="Condition: A, B, C or D.")],
    task: Annotated[list[str] | None, typer.Option("--task", help="Task id (repeatable).")] = None,
    task_type: Annotated[
        str | None, typer.Option("--type", help="bugfix, qa or convention.")
    ] = None,
    repo: Annotated[str | None, typer.Option("--repo", help="Only this repo's tasks.")] = None,
    repeat: Annotated[int, typer.Option(min=1, help="Runs per task.")] = 1,
    force: Annotated[bool, typer.Option(help="Redo runs that already have a record.")] = False,
    keep: Annotated[bool, typer.Option(help="Keep checkouts after each run (debugging).")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show the plan only.")] = False,
    tasks_dir: TasksDirOpt = Path("eval/tasks"),
    runs_dir: RunsDirOpt = runner.RUNS_DIR,
    mcp_dir: Annotated[Path, typer.Option(help="Folder with <cond>.json.")] = runner.MCP_DIR,
    repos_file: ReposOpt = None,
) -> None:
    """Run headless Claude Code on the tasks for one condition (resumable)."""
    ec = _cfg(ctx).eval
    resolved = _resolved_tasks(tasks_dir, repos_file)
    known = {rt.id for rt in resolved}
    if task and (unknown := sorted(set(task) - known)):
        typer.echo(f"unknown task id(s): {', '.join(unknown)}", err=True)
        raise typer.Exit(1)
    selected = [
        rt
        for rt in resolved
        if (not task or rt.id in task)
        and (not task_type or rt.task.type == task_type)
        and (not repo or rt.repo.name == repo)
    ]
    if not selected:
        typer.echo("no tasks selected", err=True)
        raise typer.Exit(1)
    try:
        mcp_config = runner.mcp_config_path(cond, mcp_dir)
    except (FileNotFoundError, ValueError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    note = runner.prompt_note(cond, mcp_dir)
    planned = [(rt, n) for n in range(1, repeat + 1) for rt in selected]
    if not force:
        for rt, n in planned:
            path = runner.record_path(runs_dir, cond, rt.id, n)
            if other := runner.other_settings(path, ec, note):
                typer.echo(
                    f"{path} was made with {other}. "
                    "Move the old runs away, or redo them with --force.",
                    err=True,
                )
                raise typer.Exit(1)
    todo = [
        (rt, n)
        for rt, n in planned
        if force or not runner.is_done(runner.record_path(runs_dir, cond, rt.id, n))
    ]
    typer.echo(
        f"Condition {cond}: {len(planned)} runs planned, {len(planned) - len(todo)} already done, "
        f"{len(todo)} to run (model {ec.model or 'default'}, max {ec.max_turns} turns, "
        f"timeout {ec.timeout_s}s, checkouts in {runner.work_dir(ec)})"
    )
    if note:
        typer.echo(f"Added to every prompt: {note}")
    values = {
        "python": sys.executable,
        "repos_file": str(resolve_repos_path(repos_file).resolve()),
        "config_file": str(p.resolve()) if (p := resolve_config_path(_config_option(ctx))) else "",
    }
    servers = mcp_config.read_text(encoding="utf-8")
    if "{cutoff}" in servers or "{checkout}" in servers:  # repoctx is one of the servers
        _check_eval_data(_cfg(ctx), [rt for rt, _ in todo], servers)
    if dry_run:
        for rt, n in todo:
            typer.echo(f"  {rt.id} r{n}  [{rt.task.type}, {rt.repo.name} @ {rt.checkout[:10]}]")
        if todo:
            argv = runner.claude_argv(ec, "<prompt>", mcp_config, cond)
            typer.echo("Command: " + " ".join(argv))
        return
    version = runner.claude_version(ec)
    typer.echo(f"Claude Code {version}")
    for i, (rt, n) in enumerate(todo, 1):
        typer.echo(f"[{i}/{len(todo)}] {cond} {rt.id} r{n} ... ", nl=False)
        rec = runner.run_task(
            ec,
            rt,
            cond,
            n,
            runs_dir=runs_dir,
            mcp_dir=mcp_dir,
            mcp_values=values,
            version=version,
            keep=keep,
        )
        typer.echo(_run_line(rec))
        if rec["status"] == runner.INTERRUPTED:
            typer.echo(
                f"Stopped: this run was not saved, {len(todo) - i + 1} left. "
                "Run the same command again to continue.",
                err=True,
            )
            raise typer.Exit(2)


@eval_app.command("preflight")
def eval_preflight(
    ctx: typer.Context,
    task: Annotated[list[str] | None, typer.Option("--task", help="Task id (repeatable).")] = None,
    repo: Annotated[str | None, typer.Option("--repo", help="Only this repo's tasks.")] = None,
    force: Annotated[bool, typer.Option(help="Recheck tasks with an up-to-date result.")] = False,
    keep: Annotated[bool, typer.Option(help="Keep checkouts (debugging).")] = False,
    tasks_dir: TasksDirOpt = Path("eval/tasks"),
    out_dir: Annotated[Path, typer.Option(help="Where results go.")] = preflight.PREFLIGHT_DIR,
    repos_file: ReposOpt = None,
) -> None:
    """Check each bugfix/convention task fails without its fix and passes with it (no agent)."""
    ec = _cfg(ctx).eval
    resolved = _resolved_tasks(tasks_dir, repos_file)
    known = {rt.id for rt in resolved}
    if task and (unknown := sorted(set(task) - known)):
        typer.echo(f"unknown task id(s): {', '.join(unknown)}", err=True)
        raise typer.Exit(1)
    selected = [
        rt
        for rt in resolved
        if rt.task.type != "qa"
        and (not task or rt.id in task)
        and (not repo or rt.repo.name == repo)
    ]
    if not selected:
        typer.echo("no bugfix or convention tasks selected", err=True)
        raise typer.Exit(1)
    verdicts: Counter[str] = Counter()
    for i, rt in enumerate(selected, 1):
        typer.echo(f"[{i}/{len(selected)}] {rt.id} ... ", nl=False)
        old = preflight.load_result(out_dir, rt.id)
        if old and not force and old.get("task_hash") == preflight.task_hash(rt):
            result = old
            typer.echo(preflight.summary_line(result) + " (cached)")
        else:
            result = preflight.preflight_task(ec, rt, keep=keep)
            preflight.save_result(out_dir, result)
            typer.echo(preflight.summary_line(result))
        verdicts[result["verdict"]] += 1
    typer.echo("Verdicts: " + ", ".join(f"{v} {n}" for v, n in sorted(verdicts.items())))
    bad = sum(n for v, n in verdicts.items() if v not in (preflight.OK, preflight.INFO))
    if bad:
        typer.echo(f"{bad} task(s) need attention; details in {out_dir}/<task>.json")
        raise typer.Exit(1)


@eval_app.command("judge")
def eval_judge(
    ctx: typer.Context,
    tasks_dir: TasksDirOpt = Path("eval/tasks"),
    runs_dir: RunsDirOpt = runner.RUNS_DIR,
    grades_file: GradesOpt = grading.GRADES_PATH,
    judgements_file: Annotated[
        Path, typer.Option("--judgements", help="The judge's verdicts.")
    ] = judge.JUDGEMENTS_PATH,
    limit: Annotated[int | None, typer.Option(min=1, help="Judge at most this many.")] = None,
    workers: Annotated[int, typer.Option(min=1, max=8, help="Sessions at the same time.")] = 4,
) -> None:
    """Let a separate Claude grade the QA answers, twice each and without knowing the condition."""
    ec = _cfg(ctx).eval
    try:
        tasks = {t.id: t for t in load_tasks(tasks_dir)}
    except TaskFileError as e:
        for p in e.problems:
            typer.echo(f"ERROR {p}", err=True)
        raise typer.Exit(1) from None
    done = judge.load_judgements(judgements_file)
    todo = [
        r
        for r in grading.to_grade(runner.load_records(runs_dir), grading.load_grades(grades_file))
        if r["task"] in tasks and judge.judgement_key(ec, r) not in done
    ][:limit]
    if not todo:
        typer.echo("Nothing to judge.")
        return
    typer.echo(f"{len(todo)} answers, {judge.PASSES} verdicts each by {judge.grader_name(ec)}")
    left, failed, cost = 0, None, 0.0
    with ThreadPoolExecutor(workers) as pool:
        jobs = [
            (
                r,
                [
                    pool.submit(judge.judge_once, ec, tasks[r["task"]], r)
                    for _ in range(judge.PASSES)
                ],
            )
            for r in todo
        ]
        for rec, futures in jobs:
            try:
                verdicts = [f.result() for f in futures]
            except (judge.JudgeError, CancelledError) as e:
                if failed is None:
                    failed = str(e)
                    pool.shutdown(wait=False, cancel_futures=True)
                continue
            entry = judge.save_judgement(ec, rec, verdicts, judgements_file)
            cost += sum(v["cost_usd"] or 0 for v in verdicts)
            score = entry["agreed_score"]
            if score is None:
                left += 1
            else:
                grading.save_grade(rec, score, grades_file, judge.grader_name(ec))
            shown = " / ".join(f"{v['score']:g}" for v in verdicts)
            doubt = ", doubts the key" if any(v["reference_doubt"] for v in verdicts) else ""
            typer.echo(f"  {rec['task']}: {shown}{'' if score is not None else ' -> you'}{doubt}")
    typer.echo(
        f"Left for you (`repoctx eval grade`): {left}. Claude usage: ${cost:.2f} (API rates)"
    )
    if failed is not None:
        typer.echo(f"Stopped: {failed}. Run the same command again to continue.", err=True)
        raise typer.Exit(2)


@eval_app.command("grade")
def eval_grade(
    tasks_dir: TasksDirOpt = Path("eval/tasks"),
    runs_dir: RunsDirOpt = runner.RUNS_DIR,
    grades_file: GradesOpt = grading.GRADES_PATH,
    seed: Annotated[str, typer.Option(help="Changes the shuffle order.")] = "",
    regrade: Annotated[bool, typer.Option(help="Show already graded answers again.")] = False,
    check: Annotated[
        int | None,
        typer.Option(min=1, help="Spot-check this many randomly picked answers the judge graded."),
    ] = None,
    checks_file: Annotated[
        Path, typer.Option("--checks", help="Your spot-check grades.")
    ] = grading.CHECKS_PATH,
) -> None:
    """Blind-grade QA answers from all conditions: 0, 0.5 or 1."""
    if isinstance(sys.stdout, io.TextIOWrapper):  # answers can have characters it can't encode
        sys.stdout.reconfigure(errors="replace")
    try:
        tasks = {t.id: t for t in load_tasks(tasks_dir)}
    except TaskFileError as e:
        for p in e.problems:
            typer.echo(f"ERROR {p}", err=True)
        raise typer.Exit(1) from None
    records = runner.load_records(runs_dir)
    grades = grading.load_grades(grades_file)
    if check:
        todo = grading.to_check(records, grades, grading.load_grades(checks_file), check)
        grades_file = checks_file  # the judge's grades stay as they are
    else:
        todo = grading.to_grade(records, grades, seed, regrade)
    if not todo:
        typer.echo("Nothing to grade.")
        return
    graded = 0
    for i, rec in enumerate(todo, 1):
        t = tasks.get(rec["task"])
        if t is None:
            typer.echo(f"(skipping an answer for unknown task {rec['task']})")
            continue
        typer.echo(f"\n=== Answer {i} of {len(todo)}  [blind id {grading.blind_id(rec, seed)}]")
        typer.echo(f"QUESTION ({t.repo}):\n{t.prompt.strip()}\n")
        typer.echo(f"KEY ANSWER:\n{(t.key.answer or '').strip()}")
        if t.key.must_mention:
            typer.echo("FULL MARKS NEED:\n" + "\n".join(f"- {m}" for m in t.key.must_mention))
        typer.echo(f"KEY FILES: {', '.join(t.key.files) or '-'}")
        typer.echo(f"KEY SYMBOLS: {', '.join(t.key.symbols) or '-'}\n")
        typer.echo(f"--- AGENT ANSWER ---\n{judge.blind_answer(rec)}\n")
        while (
            score := grading.parse_score(typer.prompt("Score [0 / 0.5 / 1, s=skip, q=quit]"))
        ) is None:
            typer.echo("Please type 0, 0.5, 1, s or q.")
        if score == "q":
            break
        if score == "s":
            continue
        grading.save_grade(rec, float(score), grades_file)
        graded += 1
    typer.echo(f"Graded {graded}; {len(todo) - graded} left.")


@eval_app.command("reword")
def eval_reword(
    ctx: typer.Context,
    tasks_dir: TasksDirOpt = Path("eval/tasks"),
    wordings_file: WordingsOpt = reword.WORDINGS_PATH,
    workers: Annotated[int, typer.Option(min=1, max=8, help="Sessions at the same time.")] = 4,
    repos_file: ReposOpt = None,
) -> None:
    """Let a separate Claude reword the questions without exact names. It sees no code."""
    ec = _cfg(ctx).eval
    wordings = reword.load_wordings(wordings_file)
    todo = {
        rt.id: retrieval.query_for(rt.task.prompt)
        for rt in _resolved_tasks(tasks_dir, repos_file)
        if rt.task.type == "qa" and rt.id not in wordings
    }
    failed, cost = [], 0.0
    with ThreadPoolExecutor(workers) as pool:
        jobs = {t: pool.submit(reword.reword, ec, t, q) for t, q in todo.items()}
        for task_id, job in jobs.items():
            try:
                wordings[task_id], spent = job.result()
            except judge.JudgeError as e:
                failed.append(str(e))
                continue
            cost += spent
            reword.save_wordings(wordings, wordings_file)
    typer.echo(
        f"Reworded {len(todo) - len(failed)} of {len(todo)} questions with {ec.judge_model}. "
        f"Claude usage: ${cost:.2f} (API rates)"
    )
    for message in failed:
        typer.echo(f"Failed: {message}", err=True)
    if failed:
        raise typer.Exit(2)


@eval_app.command("retrieval")
def eval_retrieval(
    ctx: typer.Context,
    tasks_dir: TasksDirOpt = Path("eval/tasks"),
    out: Annotated[Path, typer.Option(help="Where the results go.")] = retrieval.RESULTS_PATH,
    save: Annotated[bool, typer.Option(help="Write the results for the report.")] = True,
    mode: ModeOpt = None,
    reworded: Annotated[
        bool, typer.Option("--reworded", help="Ask the questions without exact names.")
    ] = False,
    wordings_file: WordingsOpt = reword.WORDINGS_PATH,
    repos_file: ReposOpt = None,
) -> None:
    """Measure whether repoctx search finds each question's key files. No model is used."""
    cfg = _with_mode(_cfg(ctx), mode)
    if cfg.search.mode == "auto":  # results are kept per mode, so measure exactly one
        cfg = _with_mode(cfg, "bm25")
        typer.echo("Measuring bm25; add --mode dense or hybrid for the others.")
    resolved = _resolved_tasks(tasks_dir, repos_file)
    wordings = None
    if reworded:
        wordings = reword.load_wordings(wordings_file)
        missing = [rt.id for rt in resolved if rt.task.type == "qa" and rt.id not in wordings]
        if missing:
            typer.echo(f"No wordings of {', '.join(missing)}; run `repoctx eval reword`.", err=True)
            raise typer.Exit(1)
    try:
        scores = retrieval.run(cfg, resolved, wordings)
    except (
        store.IndexUnavailable,
        encoder.EmbeddingsNotInstalled,
        query_server.QueryServerError,
    ) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(1) from None
    if not scores:
        typer.echo("No questions with key files.")
        return
    for s in scores:
        ranks = ", ".join(
            f"{f} {'#' + str(r) if r else 'not found'}"
            for f, r in zip(s.key_files, s.ranks, strict=True)
        )
        typer.echo(f"  {s.task}: {ranks}")
    typer.echo(f"{'':<10}{'tasks':>6}{'recall@5':>10}{'recall@10':>11}{'mrr@10':>8}")
    for name, m in retrieval.by_repo(scores).items():
        typer.echo(
            f"{name:<10}{m['tasks']:>6}{m['recall@5']:>10.0%}{m['recall@10']:>11.0%}"
            f"{m['mrr']:>8.2f}"
        )
    if save:
        retrieval.save_results(cfg, scores, out, reworded)
        typer.echo(f"Wrote {out}")


@eval_app.command("report")
def eval_report(
    runs_dir: RunsDirOpt = runner.RUNS_DIR,
    grades_file: GradesOpt = grading.GRADES_PATH,
    checks_file: Annotated[
        Path, typer.Option("--checks", help="Spot-check grades.")
    ] = grading.CHECKS_PATH,
    retrieval_file: Annotated[
        Path, typer.Option("--retrieval", help="Results of `eval retrieval`.")
    ] = retrieval.RESULTS_PATH,
    out: Annotated[Path, typer.Option(help="Report path.")] = report_mod.REPORT_PATH,
) -> None:
    """Write eval/REPORT.md from the run records and grades."""
    records = runner.load_records(runs_dir)
    path = report_mod.write_report(
        records,
        grading.load_grades(grades_file),
        out,
        grading.load_grades(checks_file),
        retrieval.load_results(retrieval_file),
    )
    typer.echo(f"Wrote {path} ({len(records)} runs)")
