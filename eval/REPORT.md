# Eval report

Generated 2026-12-22 23:36 UTC by `repoctx eval report`. Numbers are exactly as measured.

- Runs: 47 · conditions: A · repeats: 1
- Claude Code: 2.1.353 (Claude Code) · models: claude-sonnet-5 · effort: medium
- QA answers graded by: claude-opus-5-6 (medium) 25. No person has checked the judge's grades.

## Results by condition

| Cond | Runs | Bug-fix pass@1 | QA accuracy | QA file-hit | Convention pass | Median tokens | Median wall (s) | Median turns | Claude cost (reported) |
|---|---|---|---|---|---|---|---|---|---|
| A | 47 | 87% (13/15) | 88% (22/25 graded) | 96% (24/25) | 100% (7/7) | 574,086 | 51 | 12 | $19.97 |

Run status: A: agent_error 7, ok 40

## By repo

Bug-fix and convention: pass rate. QA: mean blind grade (graded answers only).

| Cond | Repo | Bug-fix | QA | Convention |
|---|---|---|---|---|
| A | beets | 100% (5/5) | 88% (7/8) | 100% (4/4) |
| A | hono | 80% (4/5) | 94% (7.5/8) | 100% (2/2) |
| A | task | 80% (4/5) | 83% (7.5/9) | 100% (1/1) |

## Retrieval (repoctx search only)

The question is the search query; no agent or model is involved. Recall@k is the share of a question's key files that the first k results point to, averaged over the questions. MRR is the average of 1 / the rank of the first result in a key file (top 10 only).

| Search | Repo | Questions | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | beets | 8 | 79% | 83% | 0.76 |
| bm25 | hono | 8 | 69% | 73% | 0.72 |
| bm25 | task | 9 | 39% | 70% | 0.57 |
| bm25 | all | 25 | 61% | 75% | 0.68 |
| dense | beets | 8 | 83% | 83% | 0.81 |
| dense | hono | 8 | 58% | 69% | 0.68 |
| dense | task | 9 | 41% | 48% | 0.61 |
| dense | all | 25 | 60% | 66% | 0.70 |
| hybrid | beets | 8 | 83% | 83% | 0.88 |
| hybrid | hono | 8 | 56% | 73% | 0.69 |
| hybrid | task | 9 | 39% | 59% | 0.66 |
| hybrid | all | 25 | 59% | 71% | 0.74 |

## Caveats

- The eval repos are open source (task, beets, hono). The model has probably seen older versions of them in training. Cutoffs and bug fixes are after its June 2026 training cutoff, but answers about older code may come partly from memory. Every condition shares this advantage.
- Claude models wrote the QA questions and keys, and graded the answers where noted above, so QA scores may be generous. Every condition gets the same questions and grader.
- With 25 QA items, differences under about 10 points are noise.
- Claude cost is the API-equivalent figure Claude Code reports. Runs use the Claude plan, not the cloud budget.

## Notes

<!-- NOTES:START (kept when the report is regenerated) -->
### Baseline (condition A)

**Where it lost points**

- Bug fixes: `hono-bf-5380` misses one case from the bug report, and `task-bf-3081` ran out of turns and left other includes broken.
- Questions: 20 answers got 1, 4 got 0.5 and 1 got 0.
- Convention tasks: none.

**What the numbers can show**

- Convention tasks are at 100%, so another condition can't improve on them. Bug fixes and questions have room for 2 bugs and 3 points.
- Tokens per task are therefore the main measure, and the pass rates and grades check that quality doesn't drop. About 97% of the tokens are cache reads, which are cheap, so compare the reported cost as well.
- Tokens vary a lot between runs. For the same bug, two runs differed by up to about 2.2 times (the setup also changed a little in between). With one run per task, only savings of roughly 25% or more on the 22 bug-fix and convention tasks are reliable; with two runs, about 19%.
- 7 of those 22 runs used all 50 turns. They count as attempts, and 6 of them passed.

**Changes made after seeing baseline results**

- The model was chosen with a trial of the 15 bug fixes (see README.md), partly because it solved the fewest. Its baseline was then run again from scratch.
- All 25 questions got the line "Answer from the code in this repository." and were run again, because 4 answers had been given without opening a file.
- `beets-conv-7116` now accepts a second project helper that does the same job. Its saved result was rescored from fail to pass.
- The grading by a separate Claude was added after the runs. It was tried on 5 discarded answers first, and it gave the one that was known to be wrong a 0. The keys of the 5 answers that lost points were checked against the code of the tested versions, and they hold.

### Search (BM25)

- The first 5 results include at least one key file for 21 of the 25 questions, and the first 10 for 24. Recall is lower because most questions have two or three key files, and all of them count.
- The settings were not tuned on these 25 questions. They were checked on 14 reserve questions and 103 bug fixes that are not in the eval (with the commit message as the query). There, recall@5 was 82% and 86%, so those were easier than the eval questions.
- On that data, the column weights hardly mattered. Ranking test files lower did: without it, recall@5 fell from 82% to 63% on the reserve questions and from 86% to 78% on the bug fixes.
- An agent can search several times with its own words, so these numbers don't predict how well it does with repoctx.

### Search by meaning (dense) and combined (hybrid)

- **Decision: BM25 stays the default and embeddings stay off.** The rule, set before measuring, was that hybrid must beat BM25 by at least 3 points of recall@5. It scored 59%, against 61% for BM25.
- With 25 questions the difference is within noise: hybrid was better on 2 questions, worse on 3 and the same on 20 (95% range of the difference: -10 to +4 points). So this shows no gain from embeddings, not that they hurt.
- Hybrid did put the first useful result higher (MRR 0.74 against 0.68), but it found fewer of the key files in the first 10 results (71% against 75%).
- The query instruction and the weight of test files were chosen on the same 14 reserve questions and 103 bug fixes as for BM25. There, hybrid was 3 to 4 points better than BM25, which did not carry over to the eval questions.
- Embeddings also cost more to run: a separate model (Qwen3-Embedding-0.6B) that takes about 20 seconds to load, and hours of CPU time or a GPU to embed a repo the first time.
<!-- NOTES:END -->
