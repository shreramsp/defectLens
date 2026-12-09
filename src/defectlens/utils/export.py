"""Move small result files from a Colab runtime into the git repo.

The Colab runtime cannot write to the laptop, but the notebook file (with its outputs)
*is* saved on the laptop. ``export_files`` prints small files (CSV/JSON) as one
compressed, base64-encoded block between marker lines; ``scripts/import_exports.py``
then finds that block in the saved notebook and writes the files into the repo.
Only for small text results; figures are recovered from the notebook's embedded images.
"""

from __future__ import annotations

import base64
import io
import tarfile
from collections.abc import Iterable
from pathlib import Path

BEGIN = "=====DEFECTLENS-EXPORT-BEGIN====="
END = "=====DEFECTLENS-EXPORT-END====="
MAX_BYTES = 2_000_000  # keep notebook outputs small


def export_files(files: Iterable[tuple[str | Path, str]]) -> str:
    """Print ``(local_path, repo_path)`` pairs as one export block. Returns the block."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for local, repo_path in files:
            tar.add(str(local), arcname=str(repo_path))
    data = buf.getvalue()
    if len(data) > MAX_BYTES:
        raise ValueError(f"Export is {len(data)} bytes; keep it under {MAX_BYTES} (export text files only).")
    block = f"{BEGIN}\n{base64.b64encode(data).decode()}\n{END}"
    print(block)
    return block


def decode_block(text: str) -> bytes | None:
    """Return the tar.gz bytes from the last export block in ``text``, or None."""
    if BEGIN not in text:
        return None
    payload = text.rsplit(BEGIN, 1)[1].split(END, 1)[0]
    return base64.b64decode("".join(payload.split()))


def extract_block(data: bytes, repo_root: Path) -> list[str]:
    """Unpack an export block into ``repo_root``; refuses paths that escape it."""
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        names = [m.name for m in tar.getmembers() if m.isfile()]
        tar.extractall(repo_root, filter="data")
    return names
