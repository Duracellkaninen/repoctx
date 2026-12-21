# Task shortlist

Every task below passed pre-flight (`repoctx eval preflight`): its hidden tests fail on the code before the change and pass on the real change. Drafts with checks filled in are in this folder. Only the prompts are left to write.

★ = suggested for the model pilot (2 per repo; condition A only, Opus 5.5 vs Sonnet 5.5).

## Bug fixes: pick 15 of these 25 (about 5 per repo)

Ranked toward bugs where finding the right code is the hard part: the symptom shows up far from the cause, or the fix spans several files.

### task (`bugfix-task.yaml`)
| Task | What the user sees | Fix | Why it's a good test |
|---|---|---|---|
| ★ [task-bf-3109](https://github.com/go-task/task/pull/3109) | `task --list --json` silently updates fingerprints, so the next real run skips work | 2 files | Symptom in a later run; cause in listing code |
| ★ [task-bf-3155](https://github.com/go-task/task/pull/3155) | A secret variable is printed in plain text when it's overridden from the CLI | 2 files | Spans the compiler and the variable model |
| [task-bf-3070](https://github.com/go-task/task/pull/3070) | Interactive prompts don't offer the choices of an enum that comes from a variable ref | 1 file, 23 lines | Needs the prompt and variable code together |
| [task-bf-3081](https://github.com/go-task/task/pull/3081) | An optional remote include breaks offline runs when it isn't cached | 1 file | Remote-taskfile reader, easy to look in the wrong place |
| [task-bf-3112](https://github.com/go-task/task/pull/3112) | `--list --json` says tasks aren't up to date when Task runs from another directory (`-d`, a subdirectory) | 1 file | Path resolution, far from the listing code |
| [task-bf-3074](https://github.com/go-task/task/pull/3074) | When several dependencies fail, only the first error is reported | 2 files | Error type plus executor |
| [task-bf-3121](https://github.com/go-task/task/pull/3121) | Tasks fail when their working directory contains an apostrophe | 2 files | Two separate places quote paths |
| [task-bf-3041](https://github.com/go-task/task/pull/3041) | `task` exits with the wrong exit code when a nested task fails | 4 lines | Tiny fix, but finding the error wrapping is the work |

Reserves: task-bf-2916 (wildcard task names with regex characters), task-bf-3157 (`if:` ignored on `defer:`), task-bf-3122 (inverted `TASK_COREUTILS`; one grep finds it).
Left out: task-bf-3091 and task-bf-3108. Their tests call new or changed functions, so the agent would have to guess an exact new API.

### beets (`bugfix-beets.yaml`)
| Task | What the user sees | Fix | Why it's a good test |
|---|---|---|---|
| ★ [beets-bf-7156](https://github.com/beetbox/beets/pull/7156) | Duplicate detection misses duplicates after applying a match | 1 file, 15 lines | Importer internals, not where a user would look |
| ★ [beets-bf-6844](https://github.com/beetbox/beets/pull/6844) | Long colored lines in the UI get a word split or merged wrongly | 1 file, 21 lines | Text layout utility, far from the visible symptom |
| [beets-bf-6846](https://github.com/beetbox/beets/pull/6846) | A path format with an empty `${}` inside a function call loses arguments | 1 file | Template engine |
| [beets-bf-7076](https://github.com/beetbox/beets/pull/7076) | `beet update` stops entirely when one file can't be moved | 1 file, 21 lines | Command code plus error handling |
| [beets-bf-7009](https://github.com/beetbox/beets/pull/7009) | An empty leading path field can put files outside the library directory | 5 lines | Path building in the library model |
| [beets-bf-7120](https://github.com/beetbox/beets/pull/7120) | The bareasc plugin crashes on items with an empty field | 1 file | Symptom in a plugin, fix in the database core |
| [beets-bf-7245](https://github.com/beetbox/beets/pull/7245) | Importing can delete existing `.mp3` files | 3 lines | File-extension utility, not the importer |
| [beets-bf-6821](https://github.com/beetbox/beets/pull/6821) | The playlist plugin doesn't find items with relative library paths | 1 file | Path handling |

Reserves: beets-bf-7171 (empty database migration backup), beets-bf-7185 (`--from-logfile` with semicolons), beets-bf-7077 (zero plugin `keep_fields`), beets-bf-7052 (titlecase), beets-bf-7095 (lyrics). In the last three, the plugin name points straight at the file.
Left out: beets-bf-6992 (its tests pass without the fix). beets #7116 became a convention task.

### hono (`bugfix-hono.yaml`)
| Task | What the user sees | Fix | Why it's a good test |
|---|---|---|---|
| ★ [hono-bf-5311](https://github.com/honojs/hono/pull/5311) | Accept and language negotiation picks an entry the client marked `q=0` | 2 files | Shared helper plus a middleware |
| ★ [hono-bf-5423](https://github.com/honojs/hono/pull/5423) | A route with the same param name twice returns the wrong value | 1 file | Router internals |
| [hono-bf-5590](https://github.com/honojs/hono/pull/5590) | A realm containing a backslash breaks the `WWW-Authenticate` header | 4 files | Must find every auth middleware |
| [hono-bf-5366](https://github.com/honojs/hono/pull/5366) | The request content type is lost after reading the body twice | 1 file | Body caching in the request class |
| [hono-bf-5380](https://github.com/honojs/hono/pull/5380) | Streaming Suspense and ErrorBoundary content breaks when it spans lines | 2 files | JSX streaming internals |
| [hono-bf-5373](https://github.com/honojs/hono/pull/5373) | LinearRouter matches an empty path segment as a param | 1 file | One of several routers; must find which |
| [hono-bf-5430](https://github.com/honojs/hono/pull/5430) | Some scripts from ErrorBoundary are missing the CSP nonce | 1 file | JSX components |
| [hono-bf-5353](https://github.com/honojs/hono/pull/5353) | ETag matching fails for tags that contain commas | 1 file | Header parsing |
| [hono-bf-5615](https://github.com/honojs/hono/pull/5615) | A `ref` object is rendered as an HTML attribute | 1 file | JSX base renderer |

Reserves: hono-bf-5514 (serve-static answers POST), hono-bf-5391, hono-bf-5377, hono-bf-5379, hono-bf-5363, hono-bf-5607. The last two are 2-line fixes.

## Convention tasks: 7 of 10 found (`convention.yaml`)
Each comes from a real commit that reused an existing helper. The commit's tests check the behavior; the grader also checks that the agent's change calls the helper.

| Task | The change | Helper the real change used |
|---|---|---|
| [task-conv-3156](https://github.com/go-task/task/pull/3156) | Dependencies honor `if:` like commands do | `execext.RunCommand` |
| [beets-conv-7087](https://github.com/beetbox/beets/pull/7087) | A `subsonicupdate` command to trigger a scan | `ui.Subcommand` |
| [beets-conv-7053](https://github.com/beetbox/beets/pull/7053) | A Back option in the edit plugin's candidate prompt | `ui.input_options` |
| [beets-conv-7065](https://github.com/beetbox/beets/pull/7065) | lastgenre fails clearly on an empty whitelist | `UserError` |
| [beets-conv-7116](https://github.com/beetbox/beets/pull/7116) | The web plugin resolves relative paths | `set_music_dir` |
| [hono-conv-5269](https://github.com/honojs/hono/pull/5269) | bearer-auth's message function can return a Response | `HTTPException` |
| [hono-conv-5436](https://github.com/honojs/hono/pull/5436) | serve-static respects q-values in Accept-Encoding | `parseAccept` |

## Writing the prompts
- **Bug fixes:** write it like a user's issue. Say what you did, what you expected and what happened, plus a small example if a user would include one. Name no files, functions or fixes. `repoctx eval validate` warns if a prompt names a file the fix changed.
- **Convention tasks:** describe the change you want, the way a maintainer would ask for it. Don't name the helper: whether the agent finds it is the test.
- The PR links show what the real bug was. The agent never sees them or the fix.
