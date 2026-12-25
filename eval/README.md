# Eval

Measures whether repoctx helps coding agents: the same tasks are run by headless Claude Code under each condition, then scored. Conditions: **A** no MCP servers, **B** Serena only, **C** repoctx only, **D** Serena + repoctx (`eval/mcp/<cond>.json`).

| Path | What |
|---|---|
| `candidates/<repo>.yaml` | Bug-fix commits after each repo's cutoff C (`repoctx eval mine`) |
| `candidates/<repo>.features.yaml` | Small feature commits after C, sources for convention tasks (`repoctx eval mine --kind feature`) |
| `tasks/*.yaml` | The 47 curated tasks. `tasks/_templates/` has one template per type |
| `tasks/_drafts/` | Reserve tasks that weren't picked; some prompts are still TODO. Folders starting with `_` are skipped |
| `tasks/_gitea/`, `mcp/gitea/` | 34 bug fixes from a much larger repo, and the conditions for them |
| `preflight/<task>.json` | Pre-flight results (gitignored) |
| `mcp/<cond>.json` | MCP config per condition. `{repo}`, `{cutoff}` and the like are filled in for each run |
| `runs/<cond>/` | One JSON record, transcript and patch per run (gitignored) |
| `grades.jsonl` | Blind QA grades, with who gave each one |
| `judgements.jsonl` | The Claude grader's verdicts and reasons |
| `retrieval.json` | Results of `repoctx eval retrieval` |
| `spot_checks.jsonl` | Your own grades of answers that the Claude grader also graded |
| `REPORT.md` | Results (`repoctx eval report`) |

## Workflow
1. `repoctx eval mine`: regenerate the candidate lists.
2. Write tasks in `eval/tasks/`, then check them with `repoctx eval validate`.
3. `repoctx eval preflight`: for each bug-fix or convention task with a fix commit, run its check without an agent, twice. With only the fix's tests applied it must **fail**; on the fix commit it must **pass**. This costs local CPU only, so run it before spending Claude usage. Results are cached until the task or the repo's setup changes.
4. `repoctx eval run --cond A`: run the baseline (add `--repeat 2` to run each task twice). It stops when Claude Code can't make a real attempt (usage limit, sign-in, network) and doesn't save that run; run the same command again to continue. To save time, `--type qa` can run next to `--type bugfix` and `--type convention` in a second terminal. Use the same split for every condition, since it affects the measured times.
   - Conditions C and D need each repo's index, embeddings and wiki at its cutoff: `repoctx index <repo> --at <cutoff>`, then the same with `embed` and `wiki build`. The server then reads everything from that commit, never from the working tree, which has the later fixes. For a bug fix, the agent's checkout is a bit newer than that, like in daily use.
   - B and D need Serena ([how to install it](../docs/mcp.md#serena-for-comparison)). They use its separate tools (`--agent-interface tools`), not its default, a tool that runs any Python code: with that, an agent could get around the blocked commands and reach the later fixes. Its tools are loaded up front (`alwaysLoad`), as repoctx's are; otherwise Claude Code only lists their names and an agent has to search for them first. Serena's notes are off (`no-memories`), because it shares some between projects, so one run could leave hints for the next. `serena download-ls-dependencies python typescript go` beforehand keeps downloads out of the measured time.
   - A condition can add a sentence to every prompt (`eval/mcp/<cond>.prompt.txt`). C and D tell the agent to use the MCP tools first. A and B got only the task: B was run before this was added and wasn't repeated. In B the agent rarely chose Serena by itself, so comparing C with B doesn't show which of the two tools is better.
   - C and D were measured at commit `efa4462`. Since then, search shows the code of only the first 3 results instead of 8, the wiki tools need `--wiki` (which both pass), and there is a `find_tests` tool. To repeat C or D exactly, use that commit.
   - R and T are for trying things out on reserve tasks, not part of the comparison: `repoctx eval run --cond T --tasks-dir eval/tasks/_drafts --runs-dir eval/runs/_spare --task <id>`. R is A plus a rule: run only the right tests, once, at the end. T is the current repoctx with the same rule.
   - Measured with Sonnet 5 (medium) on the reserve tasks, not on the 47 eval tasks. 95% ranges in brackets.

     | | A | R | T |
     |---|---|---|---|
     | Bugs solved, 10 bugs x 2 runs | 17 | 18 | 19 |
     | Tokens on bugs | 35.5M | 27.2M, -23% (-46 to 0) | 20.1M, -43% (-61 to -19) |
     | Points on questions, 14 questions x 3 runs | 39.5 | not run | 35 |
     | Answers with 0 points | 0 | not run | 5 |
     | Tokens on questions | 13.5M | not run | 9.3M, -31% (-44 to -13) |

     T saves tokens on bugs without solving fewer. On questions it answers worse: it missed the bar set before rounds 2 and 3 (at most 0.05 points per question below A; it was 0.11 below). All 5 zeros are on the same 2 questions, where it read a few chunks and missed code elsewhere that changes the answer. Three of A's answers got full marks from both judge passes but no grade, because of filler text in the judge's error field; they count as 1 here.
   - T in this table is commit `0b560aa`. Two changes since then should help with questions. Advice to grep for the exact names of settings was not enough: 35.8 points with 10.5M tokens, where the bar is 37.5. So `search_code` now also lists the lines outside tests that set a name from the query. With that second change T got 37.5 points with 10.1M tokens, exactly on the bar. It was then checked once on the 25 eval questions, two runs each: T 45 of 50 points, A 44.5 (+0.01 per question, range -0.08 to +0.11), and T used 12% fewer tokens (range -28% to +5%). So T no longer answers questions worse, but the saving on questions isn't certain.
   - If an MCP server doesn't start, the run stops and isn't saved, because it would measure another condition.
5. `repoctx eval judge`: a separate Claude grades the QA answers. All the facts in `key.must_mention` give 1, some of them 0.5. It sees the question, the key and the answer, but not the model or condition, and it has no tools. It grades every answer twice, and an answer only gets a grade if both agree.
   - `repoctx eval grade` lets you grade whatever it left open.
   - `repoctx eval grade --check 5` lets you grade 5 random answers yourself without seeing its grades. The report shows how often you agreed. Keep `judge_model` and `judge_effort` the same for every condition.
6. `repoctx eval retrieval`: measure whether `repoctx search` finds the key files of each question. `--mode dense` and `--mode hybrid` measure the optional search by meaning; run `repoctx embed <repo> --at <cutoff>` first. It uses no model, so it's free and takes seconds. `--reworded` asks the questions without exact names instead, from `tasks/_reworded.yaml`; a separate Claude wrote those with `repoctx eval reword`, which sees only the questions. Don't tune the search on these questions; use the reserves in `tasks/_drafts/qa.yaml` or bug fixes from `candidates/` that aren't tasks.
   - Which embedding model is worth it depends on the codebase. On Gitea (500,000 lines of Go), 91 later fixes were reworded as bug reports without code names. Share of the changed files in the top 5: words only 41.3%, with Qwen3-Embedding-0.6B 48.5%, with Qwen3-Embedding-4B 52.9% (4.4 points more than 0.6B, 90% range 1.7 to 7.4). On the smaller repos, a gain from 4B wasn't confirmed.
7. `repoctx eval report`: write `REPORT.md`.

## Toolchains
Checks and agents run in fresh checkouts, so each repo's dependencies are installed by its `setup_cmd` in `repos.yaml`. When a repo's history switched tools, `setup_cmd` can be a list that picks a command by which file the checkout has:

```yaml
setup_cmd:
  - {when: pnpm-lock.yaml, cmd: "pnpm install --frozen-lockfile"}
  - {when: bun.lock, cmd: "bun install --frozen-lockfile"}
```

`eval.path_prepend` in `config.yaml` puts directories first on PATH for setup, checks and the agent, so an eval toolchain (e.g. a Node version installed with fnm) doesn't have to replace the system one. On Windows the agent also gets the bash that belongs to the first Git there, because bash puts its own Git first.

On Windows, `npx` can't start binaries that pnpm installed (it looks for them outside `node_modules`). In pnpm checkouts, write checks with `pnpm exec <tool>`; `npx` works for npm and bun installs.

The agent gets a few extra settings so that the usual test commands work: the checkout's `.venv` is active, `npx` runs through Git Bash (which avoids the pnpm problem), and `npx` can't download tools that the project didn't install.

## Task targets
- **15 bug fixes:** about 5 per repo. Write each prompt like a user's issue, with no hints about the fix.
- **25 understanding questions:** with answer keys (files and/or symbols, a short answer, and in `key.must_mention` the facts a full-score answer needs).
- **7 convention tasks:** a small change that should use a named internal helper, plus a test command. Each comes from a real commit that reused the helper; only 7 clean ones were found. One task (beets-conv-7116) accepts either of two helpers that do the same job. The second was added after the first baseline run, when the agent used it, and the saved result was rescored.

The cutoffs are after the eval model's training data cutoff (June 2026). For QA questions, favor code that changed between June 2026 and the cutoff, so the model can't answer from memory.

## Question templates (fill in X / Y)
- **Where:** Where is X implemented? Which file decides Y?
- **What calls:** What calls X? What happens to Y after Z returns?
- **Flow:** How does a request/command/item flow from X to Y? List the main functions involved.
- **Why:** Why does X do Y instead of Z? What breaks if Y is removed?
- **Config:** How is setting X read and where is its default defined?
- **Errors:** What happens when X fails? Where is that error handled and reported?
- **Extension:** How would you add a new X (plugin, middleware, task option)? Which existing one is the best model to copy?
- **Testing:** How do the tests for X build their fixtures? Which helper do they use?

## The Gitea bugs
Claude solves most bugs in the three smaller repos under every condition, so they can't show a difference in quality. `tasks/_gitea/` has 34 fixes made after 2026-08-31 in Gitea, about 500,000 lines of Go.

- **How they were picked.** The rule was set before any agent run: titles that start with `fix` and describe one clear problem, tests that don't use names made up in the fix, at most 5 bugs per part of Gitea, and none of the 100 fixes that the search was tuned on. First came fixes that change 3 or more source files, then 2-file fixes with the most changed lines. Every bug's tests gave the same result in two separate checks.
- **What counts as solved.** `check.must_pass` lists the (sub)tests that must pass, and only those decide. On Windows, Gitea's tests often can't delete their temporary files afterwards, so the exit code says little.
- **The code that repoctx searches** is the bug's own checkout (`{checkout}` in `mcp/gitea/C.json`), not the cutoff, because some bugs are months newer. Index and embed each one: `repoctx index gitea --at <commit>`, then one `repoctx embed gitea --at <commit> --at <commit> ...` for all of them. C searches with Qwen3-Embedding-4B, through `repoctx embed-server`.
- **Settings.** `eval.one_run_dir: true` uses the same folder for every run, because Go's build cache depends on the path. Run only one `eval run` or `preflight` at a time with it, also because Gitea's integration tests use fixed ports. Gitea needs Git 2.43 or newer.
- **Conditions.** A is plain Claude Code. C also has repoctx with its default tools, so without the wiki, which Gitea doesn't have. This is not the C of the table above. Both get the bug report and "fix the root cause. keep iterating and testing till everything above works." C also gets "use the repoctx tools first to find where to look in the code."
- **A first try, stopped.** A (only the bug report), R and T from above ran once on the first 9 bugs, at commit `c5a3726`. All 27 runs solved their bug. Tokens per run: A 4.23M, R 2.82M (-33%, 95% range -45 to 0), T 2.17M (-49%, -68 to +5). Then the rule of R and T was dropped, because an agent should be free to test its work well. That was decided before any run of C. `find_tests` no longer says to stop after one passing run either.
- **Command:** `repoctx eval run --cond C --repeat 2 --tasks-dir eval/tasks/_gitea --mcp-dir eval/mcp/gitea --runs-dir eval/runs/_gitea`.

### A against C with up to 100 steps, stopped early
39 of the planned 136 runs were done when it was stopped (A 21, C 18), and all 39 solved their bug, so it couldn't show a difference in quality. On the first 9 bugs, two runs each per condition:

| Per run | A | C | C against A (95% range) |
|---|---|---|---|
| Tokens | 4.48M | 4.57M | +2% (-21 to +40) |
| Tool calls + 1 (`num_turns`) | 55.3 | 56.2 | +2% (-20 to +29) |
| Minutes | 5.1 | 5.4 | +6% (-18 to +42) |
| Cost at API prices | $1.36 | $1.38 | +1% (-19 to +36) |

### The 30 hardest bugs with 40 steps
The rules were set before the first run of this test.

- **40 steps for both conditions.** A step is one message from Claude, however many tools it uses in it, which is what `--max-turns` counts. After each step a hook (`src/repoctx/evals/agent_hook.py`, `eval.countdown: true`) tells the agent how many are left. At 40 it is stopped and its code is tested as it is. Subagents are off, because their steps wouldn't count.
- **C can't search without repoctx** (`eval.no_search: [C]`): no Grep, Glob, or grep, rg, find, `git grep` and the like in the shell, also not to shorten test output. Reading files is allowed.
- **Which bugs.** From the 34 above and the 15 bug fixes of the three smaller repos: the 3 that Claude failed at least once in the comparison of A to D (A and C had failed two each), and the 27 others with the most changed source lines in the real fix, all from Gitea. The size of the fix says something about difficulty over all bugs, but not within Gitea.
- **Prompts** in `mcp/limit40/`: the same sentence as before plus the limit, and for C that searching is off and repoctx is there instead.
- **Tried out first** on 5 of the Gitea bugs that are not among the 30, one run each. Both conditions solved all 5, in 19 to 39 steps (A) and 23 to 40 (C); C was stopped at 40 twice, with a working fix. The block refused 5 commands and nothing got past it. The limit stayed at 40.
- **`make` is refused in both conditions**, like every command that isn't on the allowed list. `go test` works, also for the integration tests.

**Results**, 30 bugs, two runs per condition, 120 runs. The range is a 95% bootstrap over bugs and runs.

| Per run | A | C | C against A | 95% range |
|---|---|---|---|---|
| Solved, as measured | 49 of 60 | 54 of 60 | +8 points | -2 to +20 |
| Solved, corrected (see below) | 51 of 60 | 54 of 60 | +5 points | -7 to +17 |
| Tokens | 2.21M | 2.58M | +17% | +9% to +25% |
| Steps | 35.4 | 34.7 | -2% | -7% to +2% |
| Minutes | 4.0 | 4.5 | +14% | +3% to +25% |
| API-equivalent cost | $0.81 | $0.96 | +19% | +10% to +28% |

- **repoctx didn't save tokens or steps**, and the difference in solved bugs is small enough to be chance. It did replace grep: without any other search, C solved at least as many bugs as A.
- **Where the extra tokens come from.** One `search_code` answer is about 3,700 characters, one Grep answer of A about 600, and everything an agent has read is sent again with each step. By the end the context was 97k tokens in C and 79k in A. C did make its first change to the code earlier, at step 12.5 against 14.5.
- **The limit.** A was stopped at 40 in 17 runs (9 of them had a working fix), C in 15 (11).
- **Failures.** 8 of the 30 bugs were failed at least once, and one (gitea-bf-40991) in all four runs. Of the 17 failed runs, 12 ran out of steps, 8 of them with code that didn't build. In one C run (beets-bf-7009) the agent gave up after a refused command; it counts as failed.
- **The correction.** The hidden test of gitea-bf-39885 calls the handler functions directly. Three runs put the same check in the routing instead and failed. This was noticed during the test, from the failures. Afterwards all four fixes were tested with real web requests, which fail on the original code and pass with the real fix: all four work. Both runs of A are therefore counted as solved. The one of C stays failed, because it left a test file that doesn't compile, and that counts as a failure in every other run too. The other failures were checked from their test output, in both conditions; none of them looked unfair.
- **No run looked up the real fix**, checked over every command and search of all 120 runs.

## How the prompts were written
The bug-fix and convention prompts were drafted by Claude in a separate session that saw only the original issue and the tests, never the fix. They were then checked for hints, compared with how the code behaves before the fix, and reviewed by a person. Two tasks (task-bf-3155, beets-bf-6821) skip one test each that depended on the maintainers' exact implementation.

The Gitea bug reports were written by Claude from the public issue or change description and the tests, without the code of the fix. A second Claude compared each one with the tests and repaired what was missing, wrong or a hint. Claude, not a person, did the last check.

The understanding questions and their answer keys were also drafted by Claude, in a separate session that saw only the code at the cutoff. Another session checked every answer against that code and, where possible, by running it; each task's `notes` says how. Of 40 drafts, one was dropped and four were corrected, and a person picked the final 25. Every question ends with "Answer from the code in this repository." That line was added after a first baseline run, in which Claude Sonnet 5 answered four of the `task` questions from memory without opening a file; all 25 were then run again. Questions written by a Claude model may suit a Claude agent, but every condition gets the same ones, so the comparison between conditions still holds.

## Fairness
The model was picked with a trial of the 15 bug fixes, one run each without repoctx: Sonnet 5.5 solved 15, Haiku 5.5 solved 13 and Sonnet 5 solved 11. Sonnet 5 leaves the most room to see a difference. With this few tasks, tokens per task is the main measure and the pass rate is a check that quality doesn't drop.

Every condition gets the same prompt text, the same `--max-turns` and a fresh checkout per run. The agent is Claude Sonnet 5 at medium effort (`eval.model` and `eval.effort`). Each run file records both, plus the Claude Code version, and `repoctx eval run` refuses to mix runs made with different settings. Runs can't see git history after their checkout commit, and web tools are disabled.
