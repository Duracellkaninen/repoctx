# Eval report

Generated 2026-12-23 20:16 UTC by `repoctx eval report`. Numbers are exactly as measured.

- Runs: 188 · conditions: A, B, C, D · repeats: 1
- Claude Code: 2.1.353 (Claude Code) · models: claude-sonnet-5 · effort: medium
- QA answers graded by: claude-opus-5-6 (medium) 94. No person has checked the judge's grades.

## Results by condition

| Cond | Runs | Bug-fix pass@1 | QA accuracy | QA file-hit | Convention pass | Median tokens | Median wall (s) | Loading (s) | Median wall without loading (s) | Median turns | Claude cost (reported) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 47 | 87% (13/15) | 88% (22/25 graded) | 96% (24/25) | 100% (7/7) | 574,086 | 51 | 0.7 (max 1) | 50 | 12 | $19.97 |
| B | 47 | 87% (13/15) | 85% (19.5/23 graded), 2 ungraded | 92% (23/25) | 71% (5/7) | 623,955 | 52 | 4.6 (max 11) | 47 | 15 | $20.06 |
| C | 47 | 87% (13/15) | 87% (20/23 graded), 2 ungraded | 100% (25/25) | 100% (7/7) | 481,688 | 45 | 8.1 (max 22) | 37 | 14 | $20.23 |
| D | 47 | 93% (14/15) | 93% (21.5/23 graded), 2 ungraded | 100% (25/25) | 86% (6/7) | 507,764 | 66 | 10.6 (max 33) | 54 | 12 | $19.92 |

Run status: A: agent_error 7, ok 40; B: agent_error 8, ok 39; C: agent_error 5, ok 42; D: agent_error 4, ok 43

Loading is the median (and longest) time a run waited for programs and models to load: until Claude Code and its MCP servers were up, plus the part of each MCP call over 3 seconds (once loaded, their calls are faster). Every run starts them again; in daily use that happens once per session.

- Added to the prompt in C: “Use the repoctx tools first when you need to find or understand code in this repository. Use grep, or read files directly, when you already know where to look or when those tools don't give you what you need.”
- Added to the prompt in D: “Use the repoctx and Serena tools first when you need to find or understand code in this repository. Use grep, or read files directly, when you already know where to look or when those tools don't give you what you need.”
- A and B got only the task. A difference from A or B is therefore the effect of the tools and the added sentence together.

## By repo

Bug-fix and convention: pass rate. QA: mean blind grade (graded answers only).

| Cond | Repo | Bug-fix | QA | Convention |
|---|---|---|---|---|
| A | beets | 100% (5/5) | 88% (7/8) | 100% (4/4) |
| A | hono | 80% (4/5) | 94% (7.5/8) | 100% (2/2) |
| A | task | 80% (4/5) | 83% (7.5/9) | 100% (1/1) |
| B | beets | 80% (4/5) | 93% (6.5/7) | 100% (4/4) |
| B | hono | 80% (4/5) | 79% (5.5/7) | 0% (0/2) |
| B | task | 100% (5/5) | 83% (7.5/9) | 100% (1/1) |
| C | beets | 100% (5/5) | 81% (6.5/8) | 100% (4/4) |
| C | hono | 80% (4/5) | 86% (6/7) | 100% (2/2) |
| C | task | 80% (4/5) | 94% (7.5/8) | 100% (1/1) |
| D | beets | 100% (5/5) | 81% (6.5/8) | 75% (3/4) |
| D | hono | 80% (4/5) | 100% (8/8) | 100% (2/2) |
| D | task | 100% (5/5) | 100% (7/7) | 100% (1/1) |

## Retrieval (repoctx search only)

The question is the search query; no agent or model is involved. Recall@k is the share of a question's key files that the first k results point to, averaged over the questions. MRR is the average of 1 / the rank of the first result in a key file (top 10 only). "Reworded" rows ask each question in three other wordings without exact names, and average them.

| Search | Repo | Questions | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| bm25 | beets | 8 | 79% | 83% | 0.76 |
| bm25 | hono | 8 | 69% | 73% | 0.72 |
| bm25 | task | 9 | 39% | 70% | 0.57 |
| bm25 | all | 25 | 61% | 75% | 0.68 |
| bm25 (reworded) | beets | 8 | 79% | 85% | 0.71 |
| bm25 (reworded) | hono | 8 | 56% | 66% | 0.60 |
| bm25 (reworded) | task | 9 | 28% | 51% | 0.45 |
| bm25 (reworded) | all | 25 | 53% | 67% | 0.58 |
| dense | beets | 8 | 83% | 83% | 0.81 |
| dense | hono | 8 | 58% | 69% | 0.68 |
| dense | task | 9 | 41% | 48% | 0.61 |
| dense | all | 25 | 60% | 66% | 0.70 |
| dense (reworded) | beets | 8 | 82% | 85% | 0.83 |
| dense (reworded) | hono | 8 | 65% | 72% | 0.70 |
| dense (reworded) | task | 9 | 44% | 57% | 0.50 |
| dense (reworded) | all | 25 | 63% | 70% | 0.67 |
| hybrid | beets | 8 | 83% | 83% | 0.88 |
| hybrid | hono | 8 | 56% | 73% | 0.69 |
| hybrid | task | 9 | 39% | 59% | 0.66 |
| hybrid | all | 25 | 59% | 71% | 0.74 |
| hybrid (reworded) | beets | 8 | 81% | 83% | 0.88 |
| hybrid (reworded) | hono | 8 | 56% | 65% | 0.72 |
| hybrid (reworded) | task | 9 | 42% | 55% | 0.53 |
| hybrid (reworded) | all | 25 | 59% | 67% | 0.70 |

## Caveats

- The eval repos are open source (task, beets, hono). The model has probably seen older versions of them in training. Cutoffs and bug fixes are after its June 2026 training cutoff, but answers about older code may come partly from memory. Every condition shares this advantage.
- Claude models wrote the QA questions and keys, and graded the answers where noted above, so QA scores may be generous. Every condition gets the same questions and grader.
- With 25 QA items, differences under about 10 points are noise.
- Claude cost is the API-equivalent figure Claude Code reports. Runs use the Claude plan, not the cloud budget.

## Notes

<!-- NOTES:START (kept when the report is regenerated) -->
### Comparison of A, B, C and D

One run per task and condition, so small differences are noise. Ranges are 95% bootstrap ranges over the tasks, against A.

| | A | B | C | D |
|---|---|---|---|---|
| Tokens, 15 bug fixes | 32.6M | 39.6M | 36.6M | 36.0M |
| Tokens, 7 convention tasks | 14.2M | 10.1M | 14.4M | 13.9M |
| Tokens, 25 questions | 8.3M | 8.7M | 6.6M | 7.5M |
| Tokens, all tasks | 55.1M | 58.4M | 57.6M | 57.4M |
| Average turns, all tasks | 20.6 | 20.1 | 20.7 | 18.7 |
| Points on the questions, open grades counted | 22 | 21 to 21.5 | 21.5 to 22 | 23.5 |

- **Bug fixes and convention tasks: no gain.** A, C and D each solved 20 of 22 and B solved 18. C used 12% more tokens than A on bug fixes (-9% to +49%) and D 10% more (-4% to +30%).
- **Questions: C used 21% fewer tokens (-32% to -8%)** and cost 11% less (-20% to -3%), with about the same grades. D used 10% fewer (-32% to +21%). One question, `hono-qa-13`, took 1.03M tokens in D and 0.28M in A. C and D together: 15% fewer (-31% to +5%), so a saving is likely but its size is uncertain.
- **All tasks together: no saving.** Questions are only 15% of A's tokens.
- **Why search helps so little on bug fixes:** in A, a file that the fix changes showed up in the first step in 9 of 15 bug fixes, and in C in 14. After that, agents in both made about 12 lookups before changing it, and more than half of what they did came after that change.
- **Serena was rarely used:** 24 calls in 6 of 47 runs in B, 6 calls in 2 runs in D, never on a question. Most were edits.
- **The wiki was rarely used:** 14 of 154 repoctx calls in C, 14 of 126 in D.
- 4 answers in B and C and 2 in D have no final grade. In 4 of these 6 both gradings gave full points, but one also filled in the field for important errors while saying it wasn't one. In the other 2 (`hono-qa-02` in B and C) they gave 0.5 and 1.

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

- **First result: no gain, so BM25 stayed the default at first.** The rule, set before measuring, was that hybrid must beat BM25 by at least 3 points of recall@5. It scored 59%, against 61% for BM25.
- With 25 questions the difference is within noise: hybrid was better on 2 questions, worse on 3 and the same on 20 (95% range of the difference: -10 to +4 points). So this shows no gain from embeddings, not that they hurt.
- Hybrid did put the first useful result higher (MRR 0.74 against 0.68), but it found fewer of the key files in the first 10 results (71% against 75%).
- The query instruction and the weight of test files were chosen on the same 14 reserve questions and 103 bug fixes as for BM25. There, hybrid was 3 to 4 points better than BM25, which did not carry over to the eval questions.
- Embeddings also cost more to run: a separate model (Qwen3-Embedding-0.6B) that takes about 20 seconds to load, and hours of CPU time or a GPU to embed a repo the first time.

### The same questions without exact names (reworded)

- **Why:** 24 of the 25 questions name an exact setting, command or function, which makes word search easy. People often just describe what they want. So a separate Claude, which saw only the question, reworded each one 3 times without such names. The key files, indexes, vectors and settings stayed the same.
- **Result: here embeddings do help.** Recall@5 is 53% for BM25, 59% for hybrid and 63% for dense. The rule, again set before measuring, was that hybrid must be at least 3 points better than BM25. It is 5.8 points better (95% range +1 to +11): better on 9 questions, worse on 4, the same on 12.
- BM25 is what changed: it fell from 61% to 53% without the names. Hybrid stayed at 59% and dense went from 60% to 63%.
- Hybrid also puts a key file first more often: in 61% of the cases, against 44% for BM25. In the first 10 results there is no real difference (67% for both).
- **Second look, 14 reserve questions reworded the same way:** recall@5 is the same for all three (71%, 72% and 71%), so the gain there is only in the order. Hybrid puts a key file first in 81% of the cases, against 52% for BM25. The search settings were chosen on the original wording of these questions, so they don't count for the rule.
- Dense beat hybrid on recall@5, but the rule was about hybrid, and dense did worse than BM25 in the first 10 results on the original questions (66% against 75%).
- An agent writes its own search queries, which may contain more or fewer exact names than these.
- **Decision:** search now defaults to hybrid in repos that have embeddings and to BM25 in the others (`search.mode: auto`).
<!-- NOTES:END -->
