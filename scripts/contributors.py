"""Draw the contributors of all public repositories of the organization as one SVG picture.

A contributor is a person with a merged pull request in one of the repositories; bots are left
out. The order is the number of merged pull requests. The pictures of the accounts are inside the
file, because GitHub does not load other files from an SVG. Needs the command line tool `gh`.

    python scripts/contributors.py contributors.svg
"""

import base64
import json
import subprocess
import sys
import urllib.request
from collections import Counter
from collections.abc import Iterable
from html import escape
from pathlib import Path
from typing import Any

ORG = "tysirai"
SIZE, GAP, COLUMNS = 64, 8, 12
QUERY = """query($org: String!, $repo: String!, $endCursor: String) {
  repository(owner: $org, name: $repo) {
    pullRequests(states: MERGED, first: 100, after: $endCursor) {
      nodes { author { __typename login avatarUrl(size: 128) } }
      pageInfo { hasNextPage endCursor }
    }
  }
}"""


def gh(*args: str) -> str:
    return subprocess.run(
        ["gh", *args], check=True, stdout=subprocess.PIPE, encoding="utf-8"
    ).stdout


def merged_authors() -> list[dict[str, Any] | None]:
    """The author of each merged pull request; None for a deleted account."""
    listed = gh("repo", "list", ORG, "--visibility=public", "--source", "--limit=1000",
                "--json=name", "--jq=.[].name")  # fmt: skip
    return [
        json.loads(line)
        for repo in listed.split()
        for line in gh(
            "api", "graphql", "--paginate", "-f", f"query={QUERY}", "-f", f"org={ORG}",
            "-f", f"repo={repo}", "--jq=.data.repository.pullRequests.nodes[].author | tojson",
        ).splitlines()
    ]  # fmt: skip


def ranked(authors: Iterable[dict[str, Any] | None]) -> list[tuple[str, str, int]]:
    """Login, address of the picture and merged pull requests of each person, most first."""
    people = [a for a in authors if a and a["__typename"] == "User"]
    pictures = {a["login"]: a["avatarUrl"] for a in people}
    counts = Counter(a["login"] for a in people)
    order = sorted(counts, key=lambda login: (-counts[login], login.lower()))
    return [(login, pictures[login], counts[login]) for login in order]


def data_uri(url: str) -> str:
    with urllib.request.urlopen(url, timeout=30) as answer:
        kind, body = answer.headers.get_content_type(), answer.read()
    return f"data:{kind};base64,{base64.b64encode(body).decode()}"


def draw(people: list[tuple[str, str, int]]) -> str:
    """The SVG of (login, picture, merged pull requests), one circle for each person."""
    step, r = SIZE + GAP, SIZE // 2
    width = min(len(people), COLUMNS) * step - GAP
    height = -(-len(people) // COLUMNS) * step - GAP
    circles = "".join(
        f'<g transform="translate({i % COLUMNS * step} {i // COLUMNS * step})">'
        f"<title>{escape(login)}: {n} merged pull request{'s' * (n != 1)}</title>"
        f'<image href="{escape(picture)}" width="{SIZE}" height="{SIZE}" clip-path="url(#c)"/></g>'
        for i, (login, picture, n) in enumerate(people)
    )
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img" '
        f'aria-label="Contributors: {escape(", ".join(p[0] for p in people))}">'
        f'<clipPath id="c"><circle cx="{r}" cy="{r}" r="{r}"/></clipPath>{circles}</svg>\n'
    )


if __name__ == "__main__":
    people = ranked(merged_authors())
    if not people:
        sys.exit("no merged pull request found, the picture is not written")
    svg = draw([(login, data_uri(url), n) for login, url, n in people])
    Path(sys.argv[1]).write_text(svg, encoding="utf-8")
    print("\n".join(f"{login} {n}" for login, _, n in people))
