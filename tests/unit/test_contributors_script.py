import importlib.util
import xml.etree.ElementTree as ET
from pathlib import Path

SCRIPT = Path(__file__).parents[2] / "scripts" / "contributors.py"
spec = importlib.util.spec_from_file_location("contributors", SCRIPT)
contributors = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contributors)


def author(login, kind="User"):
    return {"__typename": kind, "login": login, "avatarUrl": f"https://x/{login}?a=1&b=2"}


def test_people_are_ranked_and_bots_and_deleted_accounts_left_out():
    authors = [
        author("b"),
        author("dependabot", "Bot"),
        None,
        author("c"),
        author("a"),
        author("c"),
    ]
    assert contributors.ranked(authors) == [
        ("c", "https://x/c?a=1&b=2", 2),
        ("a", "https://x/a?a=1&b=2", 1),
        ("b", "https://x/b?a=1&b=2", 1),
    ]


def test_picture_wraps_after_a_full_row():
    people = [(f"p{i}", "data:image/png;base64,AA&", i) for i in range(13)]
    root = ET.fromstring(contributors.draw(people))
    ns = "{http://www.w3.org/2000/svg}"
    assert (root.get("width"), root.get("height")) == ("856", "136")
    groups = root.findall(f"{ns}g")
    assert len(groups) == 13
    assert groups[12].get("transform") == "translate(0 72)"
    assert groups[1].find(f"{ns}title").text == "p1: 1 merged pull request"
    assert groups[2].find(f"{ns}title").text == "p2: 2 merged pull requests"
