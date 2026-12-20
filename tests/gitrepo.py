"""A tiny git repo builder for tests (one commit per day, starting 2026-07-01)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

GIT_ENV = {
    "GIT_AUTHOR_NAME": "Dev",
    "GIT_AUTHOR_EMAIL": "dev@example.com",
    "GIT_COMMITTER_NAME": "Dev",
    "GIT_COMMITTER_EMAIL": "dev@example.com",
}


class Repo:
    def __init__(self, path: Path):
        self.path = path
        self.day = 0
        path.mkdir()
        self.git("init", "-q", "-b", "main")

    def git(self, *args: str, author: str = "Dev") -> str:
        env = {**os.environ, **GIT_ENV, "GIT_AUTHOR_NAME": author}
        date = f"2026-07-{1 + self.day:02d}T12:00:00+00:00"
        env["GIT_AUTHOR_DATE"] = env["GIT_COMMITTER_DATE"] = date
        proc = subprocess.run(
            ["git", "-c", "core.autocrlf=false", "-C", str(self.path), *args],
            capture_output=True,
            text=True,
            env=env,
            check=True,
        )
        return proc.stdout.strip()

    def write(self, rel: str, content: int | str) -> None:
        p = self.path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        text = (
            content if isinstance(content, str) else "".join(f"line {i}\n" for i in range(content))
        )
        p.write_text(text, encoding="utf-8", newline="\n")

    def commit(self, message: str, files: dict[str, int | str], author: str = "Dev") -> str:
        for rel, content in files.items():
            self.write(rel, content)
        self.git("add", "-A")
        self.git("commit", "-q", "-m", message, author=author)
        self.day += 1
        return self.git("rev-parse", "HEAD")
