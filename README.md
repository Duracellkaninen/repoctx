# repoctx

<!-- mcp-name: io.github.masengj/repoctx -->

repoctx helps coding agents such as Claude Code and Cursor find their way in your code. It makes a search index of your repos on your own computer, and an [MCP](https://modelcontextprotocol.io) server that lets the agent search it. It can also write a wiki of a repo, and it comes with a test setup that measures whether any of this helps.

It indexes Python, Go, TypeScript and JavaScript. Its tests pass on Windows, Linux and macOS, but so far it has only been used on Windows.

## Does it help?

Not clearly, so far. In the last test, Claude Code (Sonnet 5, medium effort) fixed 30 bugs with at most 40 steps per run, twice with its normal tools and twice with repoctx instead of grep and find:

| Per run | Plain Claude Code | With repoctx | Difference (95% range) |
|---|---|---|---|
| Bugs solved | 51 of 60 | 54 of 60 | +5 points (-7 to +17) |
| Tokens | 2.21M | 2.58M | +17% (+9 to +25) |
| Steps | 35.4 | 34.7 | -2% (-7 to +2) |

repoctx can replace grep, but it didn't save tokens or steps, and the difference in solved bugs may be chance. One hidden test turned out to be unfair; before correcting for that, plain Claude Code had 49 of 60. [eval/README.md](https://github.com/masengj/repoctx/blob/main/eval/README.md) has the details, and [eval/REPORT.md](https://github.com/masengj/repoctx/blob/main/eval/REPORT.md) an earlier test with 47 smaller tasks.

## Quick start

You need [uv](https://docs.astral.sh/uv/) and Git. Install repoctx:

```
uv tool install --python 3.12 repoctx-search
```

The package has a longer name because PyPI already has a `repo-ctx`, which is another project. The command is `repoctx`.

Make a folder for your settings, and in it a file `repos.yaml` that lists your repos ([repos.example.yaml](https://github.com/masengj/repoctx/blob/main/repos.example.yaml) shows every option):

```yaml
repos:
  - name: my-repo
    path: ~/code/my-repo
    privacy: shareable        # coding agents may see it; the other choice is private
    languages: [python]       # python | ts | js | go
```

Then, in that folder, make the index and try a search:

```
repoctx index my-repo
repoctx search "where are failed uploads retried?"
```

To use it from a coding agent, follow [docs/mcp.md](https://github.com/masengj/repoctx/blob/main/docs/mcp.md).

## What the agent gets

| Tool | What it does |
|---|---|
| `search_code` | Finds the code that matches a question or a name |
| `find_symbol` | Finds where a function, class or type is defined |
| `read_chunk` | Shows the exact source of a search result or a range of lines |
| `find_tests` | Finds the tests for the files it changes, and the command that runs only those |
| `list_repos` | Lists the repos it can search |

With `serve --wiki` there are four more, which read the wiki. They are off by default, because agents rarely used them.

## Commands

| Command | What it does |
|---|---|
| `repoctx index <repo>` | Makes the index from scratch |
| `repoctx update <repo>` | Reads only new and changed files again |
| `repoctx embed <repo>` | Optional: search also by meaning, not only by words |
| `repoctx wiki build <repo>` | Optional: writes the wiki and a draft for `AGENTS.md` |
| `repoctx search "<question>"` | Searches from the command line |
| `repoctx check-config` | Checks `config.yaml` and `repos.yaml` |
| `repoctx costs` | Lists what rented GPUs have cost |

`embed` on your own computer needs an extra package: `uv tool install --managed-python --python 3.12 "repoctx-search[embed]"`. Settings go in `config.yaml`, which is optional; [config.example.yaml](https://github.com/masengj/repoctx/blob/main/config.example.yaml) lists them all with their defaults.

## What leaves your computer

The index is made and kept on your computer, in `~/.repoctx`. Your code goes elsewhere only in these cases:

- **Your coding agent uses repoctx.** What a tool returns becomes part of the conversation, so it goes to the company behind the model. Through repoctx, agents only reach repos marked `shareable`; a private repo looks the same to them as one that doesn't exist. repoctx can't stop an agent from opening files by itself, so also block the folders of private repos in the agent's own settings.
- **You build a wiki.** The code is sent to Claude, or with `--writer modal` to a model on a GPU that you rent from [Modal](https://modal.com). Claude is refused for private repos.
- **You rent a GPU for the embeddings.** `embed --where modal` sends the code to Modal, and `embed-server` your search questions. Both also work for private repos, if you start them yourself.
- **You run the eval.** `repoctx eval` lets Claude work on the repos, and only on shareable ones.

Never register `serve --profile local` with an agent that uses a model in the cloud. That profile shows private repos.

## Costs

Indexing and searching are free, and so is embedding on your own computer. A wiki written by Claude uses your Claude plan. Every job on a rented GPU first shows an estimate, and is refused if it could go over the limits in `config.yaml`: by default $10 per job and $50 in total.

## Development

In a clone of this repo, `uv sync` installs everything and `uv run repoctx` runs your version.

```
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

## License

[MIT](https://github.com/masengj/repoctx/blob/main/LICENSE)
