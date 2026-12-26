"""The files that describe the package to PyPI and the MCP registry have to agree."""

import json
import tomllib

import repoctx

from .conftest import PROJECT_ROOT

PROJECT = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
SERVER = json.loads((PROJECT_ROOT / "server.json").read_text(encoding="utf-8"))
README = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")


def test_one_version_everywhere():
    [package] = SERVER["packages"]
    assert PROJECT["version"] == repoctx.__version__ == SERVER["version"] == package["version"]


def test_registry_entry_points_at_the_package():
    [package] = SERVER["packages"]
    assert package["identifier"] == PROJECT["name"]
    # `uvx <package>` runs the command that has the package's name.
    assert PROJECT["scripts"][PROJECT["name"]] == PROJECT["scripts"]["repoctx"]
    assert len(SERVER["description"]) <= 100  # the registry refuses more


def test_readme_proves_who_owns_the_registry_name():
    assert f"<!-- mcp-name: {SERVER['name']} -->" in README


def test_readme_links_also_work_on_pypi():
    # PyPI shows the README without the repo around it, so a link to a file needs the full address.
    links = [part.split(")")[0] for part in README.split("](")[1:]]
    assert links
    assert [link for link in links if not link.startswith("https://")] == []
