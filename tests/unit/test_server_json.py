"""server.json, the entry of the MCP Registry (docs/guides/mcp.md, Section 6)."""

import json
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def _released() -> str:
    """The last release: `pyproject.toml` has a development version after it (#763)."""
    return str(yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))["version"])


def test_server_json_matches_the_readme_and_the_registry_rules() -> None:
    entry = json.loads((ROOT / "server.json").read_text(encoding="utf-8"))
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    names = re.findall(r"mcp-name: (\S+) -->", readme)
    assert names == [entry["name"]]
    assert entry["name"].startswith("io.github.tysirai/")
    assert len(entry["description"]) <= 100  # longer descriptions fail the registry check
    (package,) = entry["packages"]
    assert package["registryType"] == "pypi" and package["identifier"] == "tysirai"
    assert package["version"] == entry["version"]
    # the release workflow sets the version only in its own checkout, so the file must follow
    assert entry["version"] == _released()
    assert package["packageArguments"][0] == {"type": "positional", "value": "mcp"}
    root = package["packageArguments"][1]
    assert root["name"] == "--root" and root["isRequired"]  # tysirai mcp needs a root


def test_the_pins_of_the_docs_follow_the_last_release() -> None:
    version = _released()
    for rel, pattern in (
        ("action.yml", r"tysirai/tysirai@v([0-9.]+)"),
        ("docs/guides/github-action.md", r"@v([0-9][0-9.]*[0-9])"),
        ("docs/start/installation.md", r"tysirai-([0-9.]+)-py3-none-any\.whl"),
    ):
        found = set(re.findall(pattern, (ROOT / rel).read_text(encoding="utf-8")))
        assert found == {version}, f"{rel} pins {sorted(found)}, the last release is {version}"
