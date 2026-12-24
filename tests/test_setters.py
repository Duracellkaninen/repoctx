import pytest

from repoctx.config import RepoConfig
from repoctx.search import setters
from tests.gitrepo import Repo
from tests.test_mcp import Agent, add_index


@pytest.mark.parametrize(
    ("line", "found"),
    [
        ('config["resume"] = False', True),
        ("config['Resume'] = False", True),
        ("self.resume = None", True),
        ("opts.Resume |= x", True),
        ('if config["resume"] == False:', False),  # compares it
        ("if opts.resume >= 2:", False),
        ("resume = ask()", False),  # a local variable
        ("opts.want_resume = 1", False),  # another name
        ('# config["resume"] = False', False),
    ],
)
def test_only_lines_that_set_the_name(line, found):
    code = line.strip()
    hit = any(p.search(code) for p in setters._sets("resume"))
    assert (hit and not code.startswith(setters._COMMENT)) is found


def test_line_numbers():
    # A method's text can start with its class line, which isn't one of its own lines.
    assert setters._lines(7, 8, "class A:\n    def f(self):\n        x()") == [
        (7, "    def f(self):"),
        (8, "        x()"),
    ]
    assert setters._lines(1, 9, "class A:\n    ...") == []  # shown without its methods


def test_search_shows_where_a_setting_is_changed(cfg, tmp_path):
    repo = Repo(tmp_path / "app")
    session = (
        "class Session:\n"
        "    def configure(self, config):\n"
        '        if config["incremental"]:\n'
        '            config["resume"] = False\n'
    )
    files = {
        "app/session.py": session,
        "app/progress.py": "def resume_import(path):\n    return load_progress(path)\n",
        "tests/test_session.py": 'def test_it(config):\n    config["resume"] = True\n',
    }
    repo.commit("start", files)
    config = RepoConfig(name="app", path=repo.path, privacy="shareable")
    add_index(cfg, config)
    agent = Agent(cfg, [config])
    out = agent.ask("search_code", query="does it resume the import", k=1)
    where = '- app/session.py:4 | Session.configure | config["resume"] = False'
    assert f"set or changed here:\n{where}\n\n[Best matches" in out  # and not the test's line
    assert "set or changed here" not in agent.ask("search_code", query="load progress")
    other = agent.ask("search_code", query="resume", path_prefix="app/progress.py")
    assert "set or changed here" not in other
