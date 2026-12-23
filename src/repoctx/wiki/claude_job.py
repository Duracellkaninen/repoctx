"""Lets Claude write the wiki, through the user's Claude plan. Only for shareable repos.

Every prompt gets its own fresh session. Answers are saved one by one, so a build that stops, for
example at a usage limit, continues where it was.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

from repoctx import headless, privacy
from repoctx.config import EvalConfig, RepoConfig, WikiConfig
from repoctx.headless import ClaudeError
from repoctx.wiki.build import Answers, Generate
from repoctx.wiki.plan import Round
from repoctx.wiki.prompts import Prompt

WORKERS = 6
ATTEMPTS = 2

# Measured on a build of 127 sessions with Opus 5.6 at medium effort. The planner counts with the
# tokenizer of the Modal model, and its answer lengths leave out thinking.
TOKENS_IN = 1.42  # Claude's tokens per counted token
TOKENS_PER_SESSION = 870  # what Claude Code adds
TOKENS_OUT = 1.58  # written and thought, per token the answers may have at most


@dataclass
class Measured:
    seconds: float = 0.0
    tokens_in: int = 0  # including Claude Code's own few lines and cached tokens
    tokens_out: int = 0  # including thinking
    usd: float = 0.0  # what the usage would cost through the API


def estimate(cfg: WikiConfig, rounds: list[Round]) -> float:
    """About what the build would cost through the API, in dollars."""
    sessions = sum(r.prompts for r in rounds)
    tokens_in = sum(r.tokens_in for r in rounds) * TOKENS_IN + sessions * TOKENS_PER_SESSION
    tokens_out = sum(r.tokens_out for r in rounds) * TOKENS_OUT
    return (tokens_in * cfg.claude_usd_per_mtok_in + tokens_out * cfg.claude_usd_per_mtok_out) / 1e6


def _one(ec: EvalConfig, cfg: WikiConfig, p: Prompt) -> dict:
    args = headless.argv(ec, cfg.claude_model, cfg.claude_effort, p.system)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            result = headless.ask(ec, args, p.user, p.id)
            if not str(result.get("result") or "").strip():
                raise ClaudeError(f"empty answer on {p.id}")
            return result
        except ClaudeError:
            if attempt == ATTEMPTS:
                raise
    raise AssertionError("unreachable")


def writer(
    repo: RepoConfig, ec: EvalConfig, cfg: WikiConfig, answers: Answers, measured: Measured
) -> Generate:
    privacy.assert_shareable(repo)

    def generate(prompts: list[Prompt]) -> dict[str, str]:
        t0 = time.monotonic()
        out = answers.get(prompts)
        problem: Exception | None = None
        with ThreadPoolExecutor(WORKERS) as pool:
            jobs = {pool.submit(_one, ec, cfg, p): p for p in prompts if p.id not in out}
            for job in as_completed(jobs):
                if job.cancelled():
                    continue
                try:
                    result = job.result()
                except ClaudeError as e:
                    problem = problem or e
                else:
                    p, text = jobs[job], str(result["result"]).strip()
                    answers.put([(p, text)])
                    out[p.id] = text
                    usage = result.get("usage") or {}
                    measured.tokens_in += sum(
                        usage.get(k) or 0
                        for k in (
                            "input_tokens",
                            "cache_read_input_tokens",
                            "cache_creation_input_tokens",
                        )
                    )
                    measured.tokens_out += usage.get("output_tokens") or 0
                    measured.usd += result.get("total_cost_usd") or 0.0
                    if measured.usd > cfg.claude_max_usd:
                        problem = problem or ClaudeError(
                            f"used ${measured.usd:.2f}, over wiki.claude_max_usd"
                            f" (${cfg.claude_max_usd:.2f}); the answers so far are saved"
                        )
                if problem:  # what is running still finishes and is saved
                    for other in jobs:
                        other.cancel()
        measured.seconds += time.monotonic() - t0
        if problem:
            raise problem
        return out

    return generate
