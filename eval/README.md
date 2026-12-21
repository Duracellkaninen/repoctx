# Eval

Measures whether repoctx helps coding agents: the same tasks are run by headless Claude Code under each condition, then scored. Conditions: **A** no MCP servers, **B** Serena only, **C** repoctx only, **D** Serena + repoctx (`eval/mcp/<cond>.json`).

| Path | What |
|---|---|
| `candidates/<repo>.yaml` | Bug-fix commits after each repo's cutoff C (`repoctx eval mine`) |
| `candidates/<repo>.features.yaml` | Small feature commits after C, sources for convention tasks (`repoctx eval mine --kind feature`) |
| `tasks/*.yaml` | The 50 curated tasks (you write these). `tasks/_templates/` has one template per type |
| `tasks/_drafts/` | Shortlisted drafts with checks filled in and the prompt left as a TODO. Folders starting with `_` are skipped |
| `preflight/<task>.json` | Pre-flight results (gitignored) |
| `mcp/<cond>.json` | MCP config per condition (A = none; B, C, D come in Phase 5) |
| `runs/<cond>/` | One JSON record, transcript and patch per run (gitignored) |
| `grades.jsonl` | Your blind QA grades |
| `REPORT.md` | Results (`repoctx eval report`) |

## Workflow
1. `repoctx eval mine`: regenerate the candidate lists.
2. Write tasks in `eval/tasks/`, then check them with `repoctx eval validate`.
3. `repoctx eval preflight`: for each bug-fix or convention task with a fix commit, run its check without an agent, twice. With only the fix's tests applied it must **fail**; on the fix commit it must **pass**. This costs local CPU only, so run it before spending Claude usage. Results are cached until the task or the repo's setup changes.
4. `repoctx eval run --cond A`: run the baseline (add `--repeat 2` to run each task twice).
5. `repoctx eval grade`: blind-grade the QA answers.
6. `repoctx eval report`: write `REPORT.md`.

## Toolchains
Checks and agents run in fresh checkouts, so each repo's dependencies are installed by its `setup_cmd` in `repos.yaml`. When a repo's history switched tools, `setup_cmd` can be a list that picks a command by which file the checkout has:

```yaml
setup_cmd:
  - {when: pnpm-lock.yaml, cmd: "pnpm install --frozen-lockfile"}
  - {when: bun.lock, cmd: "bun install --frozen-lockfile"}
```

`eval.path_prepend` in `config.yaml` puts directories first on PATH for setup, checks and the agent, so an eval toolchain (e.g. a Node version installed with fnm) doesn't have to replace the system one.

On Windows, `npx` can't start binaries that pnpm installed (it looks for them outside `node_modules`). In pnpm checkouts, write checks with `pnpm exec <tool>`; `npx` works for npm and bun installs.

## Task targets
- **15 bug fixes:** about 5 per repo. Write each prompt like a user's issue, with no hints about the fix.
- **25 understanding questions:** with answer keys (files and/or symbols, plus a 1–3 sentence answer).
- **10 convention tasks:** a small change that should use a named internal helper, plus a test command.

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

## Fairness
Every condition gets the same prompt text, the same `--max-turns` and a fresh checkout per run. Each run file records the Claude Code version and model. Runs can't see git history after their checkout commit, and web tools are disabled.
