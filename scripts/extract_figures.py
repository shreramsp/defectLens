"""Save the images embedded in a notebook's outputs as PNG files.

Usage:  python scripts/extract_figures.py notebooks/01_data.ipynb results/figures/01_data
Each figure is named after the first `fig.savefig(OUT / "<name>.png")` call in its cell,
or `cell<N>.png` if the cell has none.
"""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path


def main(notebook: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nb = json.loads(Path(notebook).read_text())
    for i, cell in enumerate(nb["cells"]):
        pngs = [o["data"]["image/png"] for o in cell.get("outputs", []) if "image/png" in o.get("data", {})]
        if not pngs:
            continue
        m = re.search(r'savefig\(OUT\s*/\s*"([\w\-]+)\.png"', "".join(cell["source"]))
        stem = m.group(1) if m else f"cell{i}"
        for k, data in enumerate(pngs):
            name = f"{stem}.png" if len(pngs) == 1 else f"{stem}_{k}.png"
            (out / name).write_bytes(base64.b64decode("".join(data)))
            print("wrote", out / name)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
