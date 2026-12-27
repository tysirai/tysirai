"""CITATION.cff names the released version, for GitHub's citation box and Zenodo."""

import re
import tomllib
from pathlib import Path

import yaml
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[2]


def test_citation_names_the_last_release_and_its_changelog_date() -> None:
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = str(citation["version"])
    # between two releases the code has a development version of a later release (#763)
    code = Version(project["project"]["version"])
    released = Version(version)
    assert not released.is_devrelease
    assert code.release > released.release if code.is_devrelease else code == released
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    dates = re.findall(
        rf"^## \[{re.escape(version)}\] - (\d{{4}}-\d{{2}}-\d{{2}})$", changelog, re.M
    )
    assert dates == [str(citation["date-released"])]
    # the concept DOI, the same for all versions
    assert citation["doi"] == "10.5281/zenodo.24922611"
