"""eval/REPORT.md writer. Numbers go in exactly as measured.

Anything you write between the NOTES markers survives regeneration.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from repoctx.evals.grading import HUMAN, agreement, grade_for, qa_records, run_key

REPORT_PATH = Path("eval/REPORT.md")
NOTES_START = "<!-- NOTES:START (kept when the report is regenerated) -->"
NOTES_END = "<!-- NOTES:END -->"


@dataclass
class Rate:
    hits: float = 0.0
    n: int = 0

    def add(self, value: float | bool) -> None:
        self.hits += float(value)
        self.n += 1

    def fmt(self, suffix: str = "") -> str:
        if self.n == 0:
            return "–"
        return f"{100 * self.hits / self.n:.0f}% ({self.hits:g}/{self.n}{suffix})"


@dataclass
class CondStats:
    runs: int = 0
    status: Counter[str] = field(default_factory=Counter)
    bugfix: Rate = field(default_factory=Rate)
    qa_acc: Rate = field(default_factory=Rate)
    qa_ungraded: int = 0
    qa_file_hit: Rate = field(default_factory=Rate)
    convention: Rate = field(default_factory=Rate)
    tokens: list[int] = field(default_factory=list)
    wall: list[float] = field(default_factory=list)
    turns: list[int] = field(default_factory=list)
    cost_usd: float = 0.0
    cost_runs: int = 0


def _median(values: list[float] | list[int], fmt: str = "{:,.0f}") -> str:
    return fmt.format(statistics.median(values)) if values else "–"


def summarize(
    records: list[dict[str, Any]], grades: dict[str, dict[str, Any]]
) -> tuple[dict[str, CondStats], dict[tuple[str, str, str], Rate]]:
    by_cond: dict[str, CondStats] = defaultdict(CondStats)
    by_repo: dict[tuple[str, str, str], Rate] = defaultdict(Rate)  # (cond, repo, type)
    for r in records:
        s = by_cond[r["condition"]]
        s.runs += 1
        s.status[r.get("status", "?")] += 1
        claude = r.get("claude") or {}
        if (tok := (claude.get("tokens") or {}).get("total")) is not None:
            s.tokens.append(tok)
        if r.get("wall_seconds") is not None:
            s.wall.append(r["wall_seconds"])
        if claude.get("num_turns") is not None:
            s.turns.append(claude["num_turns"])
        if claude.get("total_cost_usd") is not None:
            s.cost_usd += claude["total_cost_usd"]
            s.cost_runs += 1
        key = (r["condition"], r.get("repo", "?"), r["type"])
        if r["type"] == "bugfix":
            passed = bool(r.get("passed"))
            s.bugfix.add(passed)
            by_repo[key].add(passed)
        elif r["type"] == "convention":
            passed = bool(r.get("passed"))
            s.convention.add(passed)
            by_repo[key].add(passed)
        elif r["type"] == "qa":
            s.qa_file_hit.add(bool((r.get("qa") or {}).get("file_hit")))
            score = grade_for(r, grades)
            if score is None:
                s.qa_ungraded += 1
            else:
                s.qa_acc.add(score)
                by_repo[key].add(score)
    return dict(by_cond), dict(by_repo)


def grading_line(
    records: list[dict[str, Any]],
    grades: dict[str, dict[str, Any]],
    checks: dict[str, dict[str, Any]],
) -> str | None:
    """Who graded the QA answers, and how often a person agreed with the judge."""
    by = Counter(
        grades[run_key(r)].get("grader", HUMAN)
        for r in qa_records(records)
        if grade_for(r, grades) is not None
    )
    if not by:
        return None
    line = "- QA answers graded by: " + ", ".join(
        f"{'a person' if g == HUMAN else g} {n}" for g, n in sorted(by.items())
    )
    if pairs := agreement(records, grades, checks):
        same = sum(judge == person for _, judge, person in pairs)
        diff = statistics.mean(judge - person for _, judge, person in pairs)
        line += (
            f". A person checked {len(pairs)} of the judge's grades without seeing them and gave "
            f"the same score on {same} (the judge scored {diff:+.2f} on average)"
        )
    elif set(by) != {HUMAN}:
        line += ". No person has checked the judge's grades"
    return line + "."


def retrieval_lines(results: dict[str, Any]) -> list[str]:
    if not results:
        return ["Not measured yet (`repoctx eval retrieval`)."]
    lines = [
        "The question is the search query; no agent or model is involved. Recall@k is the share of "
        "a question's key files that the first k results point to, averaged over the questions. "
        "MRR is the average of 1 / the rank of the first result in a key file (top 10 only). "
        '"Reworded" rows ask each question in three other wordings without exact names, and '
        "average them.",
        "",
        "| Search | Repo | Questions | Recall@5 | Recall@10 | MRR |",
        "|---|---|---|---|---|---|",
    ]
    for mode, res in sorted(results.items()):
        for repo, m in res["summary"].items():
            lines.append(
                f"| {mode} | {repo} | {m['tasks']} | {m['recall@5']:.0%} | {m['recall@10']:.0%} "
                f"| {m['mrr']:.2f} |"
            )
    return lines


def render(
    records: list[dict[str, Any]],
    grades: dict[str, dict[str, Any]],
    notes: str,
    checks: dict[str, dict[str, Any]] | None = None,
    retrieval: dict[str, Any] | None = None,
) -> str:
    by_cond, by_repo = summarize(records, grades)
    conds = sorted(by_cond)
    versions = sorted({r.get("claude_version", "?") for r in records})
    models = sorted({m for r in records for m in (r.get("claude") or {}).get("models", [])})
    efforts = sorted({(r.get("settings") or {}).get("effort") or "default" for r in records})
    repeats = sorted({r.get("repeat") for r in records})
    lines = [
        "# Eval report",
        "",
        f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M')} UTC by `repoctx eval report`. "
        "Numbers are exactly as measured.",
        "",
    ]
    if not records:
        lines += ["No runs yet (`repoctx eval run --cond A`).", ""]
    else:
        lines += [
            f"- Runs: {len(records)} · conditions: {', '.join(conds)} · repeats: "
            f"{', '.join(map(str, repeats))}",
            f"- Claude Code: {', '.join(versions)} · models: {', '.join(models) or '?'} · effort: "
            f"{', '.join(efforts)}",
            *filter(None, [grading_line(records, grades, checks or {})]),
            "",
            "## Results by condition",
            "",
            "| Cond | Runs | Bug-fix pass@1 | QA accuracy | QA file-hit | Convention pass "
            "| Median tokens | Median wall (s) | Median turns | Claude cost (reported) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for c in conds:
            s = by_cond[c]
            qa = s.qa_acc.fmt(" graded")
            if s.qa_ungraded:
                qa += f", {s.qa_ungraded} ungraded"
            cost = f"${s.cost_usd:.2f}" if s.cost_runs else "–"
            lines.append(
                f"| {c} | {s.runs} | {s.bugfix.fmt()} | {qa} | {s.qa_file_hit.fmt()} "
                f"| {s.convention.fmt()} | {_median(s.tokens)} | {_median(s.wall, '{:.0f}')} "
                f"| {_median(s.turns, '{:.0f}')} | {cost} |"
            )
        status = "; ".join(
            f"{c}: " + ", ".join(f"{k} {v}" for k, v in sorted(by_cond[c].status.items()))
            for c in conds
        )
        lines += ["", f"Run status: {status}", ""]
        repos = sorted({repo for _, repo, _ in by_repo})
        lines += [
            "## By repo",
            "",
            "Bug-fix and convention: pass rate. QA: mean blind grade (graded answers only).",
            "",
            "| Cond | Repo | Bug-fix | QA | Convention |",
            "|---|---|---|---|---|",
        ]
        for c in conds:
            for repo in repos:
                cells = [
                    by_repo.get((c, repo, t), Rate()).fmt() for t in ("bugfix", "qa", "convention")
                ]
                lines.append(f"| {c} | {repo} | {' | '.join(cells)} |")
        lines.append("")
    lines += [
        "## Retrieval (repoctx search only)",
        "",
        *retrieval_lines(retrieval or {}),
        "",
        "## Caveats",
        "",
        "- The eval repos are open source (task, beets, hono). The model has probably seen older "
        "versions of them in training. Cutoffs and bug fixes are after its June 2026 training "
        "cutoff, but answers about older code may come partly from memory. Every condition shares "
        "this advantage.",
        "- Claude models wrote the QA questions and keys, and graded the answers where noted "
        "above, so QA scores may be generous. Every condition gets the same questions and grader.",
        "- With 25 QA items, differences under about 10 points are noise.",
        "- Claude cost is the API-equivalent figure Claude Code reports. Runs use the Claude plan, "
        "not the cloud budget.",
        "",
        "## Notes",
        "",
        NOTES_START,
        notes.strip("\n"),
        NOTES_END,
        "",
    ]
    return "\n".join(lines)


def existing_notes(path: Path) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    if NOTES_START in text and NOTES_END in text:
        return text.split(NOTES_START, 1)[1].split(NOTES_END, 1)[0]
    return ""


def write_report(
    records: list[dict[str, Any]],
    grades: dict[str, dict[str, Any]],
    path: Path = REPORT_PATH,
    checks: dict[str, dict[str, Any]] | None = None,
    retrieval: dict[str, Any] | None = None,
) -> Path:
    text = render(records, grades, existing_notes(path), checks, retrieval)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
    return path
