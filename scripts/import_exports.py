"""Write the files exported by a notebook (see defectlens.utils.export) into the repo.

Usage:  python scripts/import_exports.py notebooks/01_data.ipynb
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from defectlens.utils.export import decode_block, extract_block

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(notebook: str) -> None:
    nb = json.loads(Path(notebook).read_text())
    found = False
    for cell in nb.get("cells", []):
        for out in cell.get("outputs", []):
            text = "".join(out.get("text", "")) if out.get("output_type") == "stream" else ""
            data = decode_block(text)
            if data:
                found = True
                for name in extract_block(data, REPO_ROOT):
                    print("wrote", name)
    if not found:
        sys.exit(f"No export block found in {notebook}. Was the export cell run and the notebook saved?")


if __name__ == "__main__":
    main(sys.argv[1])
