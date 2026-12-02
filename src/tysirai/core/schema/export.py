"""Write the JSON Schema of `graph/1` to `docs/schema/graph-1.json`.

Usage: `python -m tysirai.core.schema.export [output-path]`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from tysirai.core.schema.graph import json_schema


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0]) if args else Path("docs/schema/graph-1.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(json_schema(), indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"written: {out}")


if __name__ == "__main__":
    main()
