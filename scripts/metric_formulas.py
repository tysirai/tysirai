"""Write the formulas of the metric cards into docs/reference/metrics.md.

    python scripts/metric_formulas.py [--check]

The lines between `<!-- formulas -->` and `<!-- /formulas -->` are replaced by the title, the
equation and the symbols of every card. `--check` exits with 1 when the page differs from the
cards; tests/unit/test_metric_cards.py runs it in CI.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tysirai.eval.metrics.card import metric_cards  # noqa: E402

PAGE = ROOT / "docs/reference/metrics.md"
BLOCK = re.compile(r"(?<=<!-- formulas -->\n).*?(?=<!-- /formulas -->)", re.S)


def render(page: str) -> str:
    """The page with the formulas written from the cards."""
    parts = []
    for name, card in sorted(metric_cards().items()):
        if card.formula is None:
            continue
        symbols = "\n".join(f"- ${symbol}$: {text}" for symbol, text in card.symbols.items())
        parts.append(
            f"### `{name}`\n\n{card.title}.\n\n```math\n{card.formula}\n```\n\n{symbols}\n"
        )
    new, found = BLOCK.subn(lambda _: "\n" + "\n".join(parts) + "\n", page)
    if found != 1:
        raise SystemExit("metrics.md: expected one pair of <!-- formulas --> markers")
    return new


def main() -> int:
    old = PAGE.read_text(encoding="utf-8")
    new = render(old)
    if "--check" in sys.argv[1:]:
        if old != new:
            print("docs/reference/metrics.md: run scripts/metric_formulas.py", file=sys.stderr)
        return int(old != new)
    PAGE.write_text(new, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
