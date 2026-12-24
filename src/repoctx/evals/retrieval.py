"""Retrieval-only metrics: does repoctx search find the files a question is about?

The question itself is the query, and the index is the repo at the task's commit. No agent and no
model are involved. A key file counts as found at k if one of the first k results is in it, so
several results in the same file use up places, as they do for an agent reading the list.

With `wordings`, each question is asked in its other wordings instead (see reword.py), and its score
is the average over them.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from repoctx.config import Config
from repoctx.evals.tasks import ResolvedTask
from repoctx.index import embed, store
from repoctx.search import hybrid
from repoctx.search.hits import Hit

RESULTS_PATH = Path("eval/retrieval.json")
CUTOFFS = (5, 10)
DEPTH = max(CUTOFFS)
REWORDED = " (reworded)"
# Every question ends with this line for the agent. It says nothing about what to look for.
INSTRUCTION = "Answer from the code in this repository."


@dataclass(frozen=True)
class TaskScore:
    task: str
    repo: str
    key_files: list[str]
    ranks: list[int | None]  # first result in each key file (1-based), None if not in the top 10

    def recall(self, k: int) -> float:
        return sum(r is not None and r <= k for r in self.ranks) / len(self.ranks)

    @property
    def reciprocal_rank(self) -> float:
        found = [r for r in self.ranks if r is not None]
        return 1 / min(found) if found else 0.0


def query_for(prompt: str) -> str:
    return prompt.replace(INSTRUCTION, "").strip()


def score_hits(rt: ResolvedTask, hits: list[Hit]) -> TaskScore:
    files = [h.path for h in hits[:DEPTH]]
    keys = list(rt.task.key.files)
    ranks = [files.index(f) + 1 if f in files else None for f in keys]
    return TaskScore(rt.id, rt.repo.name, keys, ranks)


def run(
    cfg: Config, resolved: list[ResolvedTask], wordings: dict[str, list[str]] | None = None
) -> list[TaskScore]:
    """One score per question, or one per wording if `wordings` is given."""
    scores = []
    encode_query = embed.QueryEncoder(cfg.embed)
    tasks = [rt for rt in resolved if rt.task.type == "qa" and rt.task.key.files]
    for repo, commit in dict.fromkeys((rt.repo.name, rt.checkout) for rt in tasks):
        group = [rt for rt in tasks if (rt.repo.name, rt.checkout) == (repo, commit)]
        path = store.index_path(group[0].repo, cfg.data_dir, commit)
        store.build_index(group[0].repo, path, commit=commit, full=False)
        with hybrid.open_search(cfg, group[0].repo, encode_query, commit) as search:
            if search.without_vector:
                raise store.IndexUnavailable(
                    f"{repo}: {search.without_vector} chunks at the cutoff have no embedding; "
                    f"run `repoctx embed {repo} --at {commit}` first"
                )
            for rt in group:
                queries = [query_for(rt.task.prompt)] if wordings is None else wordings[rt.id]
                scores += [score_hits(rt, search.run(q, DEPTH)) for q in queries]
    return scores


def summarize(scores: list[TaskScore]) -> dict[str, float]:
    by_task: dict[str, list[TaskScore]] = {}
    for s in scores:
        by_task.setdefault(s.task, []).append(s)

    def mean(value: Callable[[TaskScore], float]) -> float:
        return statistics.mean(statistics.mean(map(value, group)) for group in by_task.values())

    return {
        **{f"recall@{k}": mean(lambda s, k=k: s.recall(k)) for k in CUTOFFS},
        "mrr": mean(lambda s: s.reciprocal_rank),
        "tasks": len(by_task),
    }


def by_repo(scores: list[TaskScore]) -> dict[str, dict[str, float]]:
    repos = sorted({s.repo for s in scores})
    return {
        **{r: summarize([s for s in scores if s.repo == r]) for r in repos},
        "all": summarize(scores),
    }


def load_results(path: Path = RESULTS_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_results(
    cfg: Config, scores: list[TaskScore], path: Path = RESULTS_PATH, reworded: bool = False
) -> None:
    """One entry per search mode and wording; a new run of the same kind replaces the old one."""
    results = load_results(path)
    results[cfg.search.mode + (REWORDED if reworded else "")] = {
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "search": cfg.search.model_dump(),
        **(
            {}
            if cfg.search.mode == "bm25"
            else {"embed": cfg.embed.model_dump(exclude={"where", "query_url"})}
        ),
        "chunker_version": store.CHUNKER_VERSION,
        "summary": by_repo(scores),
        "tasks": [asdict(s) for s in scores],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8", newline="\n")
