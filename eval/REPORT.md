# Eval report

Generated 2026-12-22 22:40 UTC by `repoctx eval report`. Numbers are exactly as measured.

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

Not measured yet (Phase 2).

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
<!-- NOTES:END -->
