"""The hook that counts an eval agent's rounds and can switch off searching."""

import json
import subprocess
import sys

import pytest

from repoctx.evals import agent_hook


def ask(state, event, *flags, limit=3):
    out = subprocess.run(
        [sys.executable, "-I", agent_hook.__file__, "--limit", str(limit), "--state", str(state)]
        + list(flags),
        input=json.dumps(event).encode(),
        capture_output=True,
        check=True,
    ).stdout
    return json.loads(out)


def use(tool, **tool_input):
    return {"hook_event_name": "PreToolUse", "tool_name": tool, "tool_input": tool_input}


BATCH = {"hook_event_name": "PostToolBatch", "tool_calls": [{}, {}]}


def test_counts_rounds_and_stops_at_the_limit(tmp_path):
    state = tmp_path / "rounds.txt"
    texts = []
    for _ in range(3):
        assert ask(state, use("Read", file_path="a.go"), "--countdown") == {}
        answer = ask(state, BATCH, "--countdown")
        texts.append(answer["hookSpecificOutput"]["additionalContext"])
    assert texts[0].startswith("Step 1 of 3 done, 2 left. Finish now")
    assert texts[2] == "Step 3 of 3 done. Time is up."
    refused = ask(state, use("Read", file_path="a.go"), "--countdown")["hookSpecificOutput"]
    assert refused["permissionDecision"] == "deny"
    assert ask(state, BATCH, "--countdown")["continue"] is False
    assert agent_hook.load_state(state) == {"rounds": 4, "refused": 0}


def test_countdown_gets_more_urgent():
    texts = [agent_hook.countdown(n, 40) for n in (1, 29, 30, 36, 37, 40)]
    assert texts[0] == "Step 1 of 40 done, 39 left."
    assert texts[1] == "Step 29 of 40 done, 11 left."
    assert "working fix" in texts[2] and "working fix" in texts[3]
    assert "Finish now" in texts[4]
    assert "Time is up" in texts[5]


def test_no_search(tmp_path):
    state = tmp_path / "rounds.txt"
    for event in (use("Grep", pattern="x"), use("Glob"), use("Bash", command="grep -rn x .")):
        assert ask(state, event) == {}  # allowed without the flag
        answer = ask(state, event, "--no-search")["hookSpecificOutput"]
        assert answer["permissionDecision"] == "deny"
        assert "repoctx" in answer["permissionDecisionReason"]
    assert ask(state, use("Read", file_path="grep.go"), "--no-search") == {}
    assert ask(state, use("Edit", new_string="grep x"), "--no-search") == {}
    assert agent_hook.load_state(state) == {"rounds": 0, "refused": 3}


@pytest.mark.parametrize(
    "command",
    [
        "grep -n x a.go",
        "cd /c/work && grep -rn 'x' .",
        "go test ./... 2>&1 | grep FAIL",
        "cat a.go|grep x",
        "/usr/bin/grep x a",
        "rg x",
        "RG.exe x",
        "LC_ALL=C egrep x a",
        "find . -name '*.go'",
        "find . | xargs -n 1 grep x",
        "ls | xargs grep x",
        "git grep x",
        "git -C . grep x",
        "git log -S'x' --oneline",
        "git log --grep=x",
        "for f in *.go; do grep x $f; done",
        'echo "$(grep x a.go)"',
        "bash -c 'grep x a.go'",
        "powershell -c \"Get-ChildItem | Select-String x\"",
        "awk '/func Foo/,/^}/' a.go",
        "awk -v n=\"a\" '$0 ~ n' a.yml",
        "sed -n '/func Foo/,/^}/p' a.go",
        "python -c \"import re; print(re.findall('x', open('a').read()))\"",
        "python - <<'EOF'\nimport os\nfor d in os.walk('.'): print(d)\nEOF",
    ],
)  # fmt: skip
def test_is_search(command):
    assert agent_hook.is_search(command)


@pytest.mark.parametrize(
    "command",
    [
        "go test -run 'TestA|Find' ./services/find",
        'go test -v -run "^(TestGrep|find)$" ./modules/git/grep 2>&1 | tail -40',
        "sed -n '10,60p' models/issues/pull/page.go",
        "sed -i 's/a/print/' a.go",
        "cat models/find.go | head -50",
        "git log --oneline -5 -- modules/grep",
        "git diff --stat",
        "ls modules/find",
        "cat > a.txt <<'EOF'\nfind the user\ngrep x\nEOF",
        "echo 'please find x'",
        "python -c \"print('x'.replace('a', 'b'))\"",
        "awk 'NR>=10 && NR<=20' models/issues/a.go",
    ],
)
def test_is_not_search(command):
    assert not agent_hook.is_search(command)
