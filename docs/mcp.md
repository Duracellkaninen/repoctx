# Using repoctx from a coding agent

`repoctx serve` is an MCP server: a small program that your coding agent starts by itself and asks for things. It runs on your computer, only reads, and answers from the indexes and wikis you made before.

| Tool | What the agent gets |
|---|---|
| `search_code` | The pieces of code that match a question or a name, best first |
| `find_symbol` | Where a function, class or type is defined |
| `read_chunk` | The exact source of a search result or of a range of lines |
| `find_tests` | The tests that cover the files it changes, and the command that runs only those |
| `repo_overview` | What the repo does, how it's organised and where to look |
| `package_summary` | Notes on one folder or file |
| `conventions` | How code is written in this repo |
| `internal_api` | The helpers that the repo uses most, with examples |
| `list_repos` | Which repos there are |

`repo_overview`, `package_summary`, `conventions` and `internal_api` read the wiki, and are only there if you start the server with `--wiki`. They're off by default, because agents rarely used them in the eval, while their descriptions are part of every request. The other tools only need an index.

## 1. Prepare a repo

Add the repo to `repos.yaml` and mark it `privacy: shareable` if your agent may see its code. Then, in the folder of that file:

```
repoctx index my-repo
repoctx embed my-repo          # optional: also search by meaning
repoctx wiki build my-repo     # optional, for --wiki: written by Claude, shows the cost first
```

Run `repoctx update my-repo` after bigger changes; it only reads files that changed. If you use embeddings, run `repoctx embed my-repo` again too; it only embeds the new code.

## 2. Register the server

Use a full path, because the agent starts the server in its own folder. Replace `<settings>` with the folder that has your `repos.yaml`.

This assumes that you installed repoctx with `uv tool install`, as in the [README](../README.md#quick-start). If you work in a clone of the repo, use the full path of the program there instead of `repoctx`: `.venv\Scripts\repoctx.exe`, or `.venv/bin/repoctx` on macOS and Linux.

### Claude Code

```
claude mcp add --scope user repoctx -- repoctx serve --profile agents --repos <settings>/repos.yaml
```

`--scope user` makes it available in all your projects. `claude mcp list` should then show `repoctx` as connected. In a session, `/mcp` lists its tools. Claude Code asks before it uses a tool for the first time; to allow them all, add `mcp__repoctx` to `permissions.allow` in `~/.claude/settings.json`.

To remove it: `claude mcp remove --scope user repoctx`.

### Cursor

Put this in `~/.cursor/mcp.json` (all projects) or `.cursor/mcp.json` (one project). In JSON, write `\\` for each `\` in a Windows path.

```json
{
  "mcpServers": {
    "repoctx": {
      "type": "stdio",
      "command": "repoctx",
      "args": ["serve", "--profile", "agents", "--repos", "<settings>/repos.yaml"]
    }
  }
}
```

## Good to know

- **Which repo:** if you work inside an indexed repo (or a git worktree of it), the tools use that one. Elsewhere, search covers all repos.
- **Tests:** `find_tests` knows pytest, `go test`, Vitest and Jest. For anything else, or for other options, set `test_cmd` in `repos.yaml` with `{files}` or `{folders}` in it, such as `bazel test {folders}`.
- **Settings:** the server uses the `config.yaml` next to the `repos.yaml` you pass.
- **The first search is slow** in a repo with embeddings: usually 10 to 20 seconds, sometimes a minute, while the model loads. It then takes about 2.5 GB of memory until the session ends. To avoid both, set `search: {mode: bm25}` in `config.yaml`; search then only matches words.
- **A bigger embedding model** may not fit on your computer. You can rent a GPU for the searches instead: set `embed.model_id`, `embed.revision` and `embed.query_url` (see `config.example.yaml`), run `repoctx embed <repo> --where modal`, and keep `repoctx embed-server --minutes 60` running while you work. It shows the cost first (`--dry-run` shows only that) and stops by itself. Your search questions are then sent to Modal.
- **Age:** the index and wiki describe the code at the moment you made them. The tools tell the agent so, and which commit that was.

## Private repos

With `--profile agents`, repos that aren't marked `shareable` don't exist: they aren't listed, searched or read, and asking for one by name gives the same answer as asking for a repo that was never there. This holds whatever `config.yaml` says.

What a tool returns becomes part of the agent's conversation, so it goes to the company behind the model. **Never register `--profile local` with Claude Code, Cursor or Codex.** That profile shows private repos and is only for a model that runs on your own computer. It also needs `mcp: {expose_private: true}` in `config.yaml`.

## Serena, for comparison

[Serena](https://github.com/oraios/serena) is another MCP server for code. It finds definitions and uses through language servers, and has no search by meaning and no written notes. The eval compares both. To install it (needs [uv](https://docs.astral.sh/uv/)):

```
uv tool install -p 3.13 serena-agent
serena init
claude mcp add --scope user serena -- serena start-mcp-server --context claude-code --project-from-cwd
```

- It downloads a language server the first time you use a language. TypeScript also needs Node.js, and Go needs `gopls`. If Go lookups find nothing, `gopls` is probably older than the Go version in `go.mod`; update it.
- It opens a dashboard in your browser at every start. Add `--open-web-dashboard false` to stop that.
- It sends anonymous usage statistics. Set the environment variable `SERENA_USAGE_REPORTING=false` to stop that.
- Since version 2, it gives the agent one tool that runs Python code, and that code can do anything your user account can, also what you blocked in Claude Code. Add `--agent-interface tools` for separate tools without a shell instead.
- It creates a `.serena` folder in each project.
