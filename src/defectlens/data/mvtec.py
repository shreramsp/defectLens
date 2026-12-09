"""Get our MVTec AD categories onto the Colab server's local disk.

MVTec asks every user to fill in a short form on its website before downloading
(https://www.mvtec.com/company/research/datasets/mvtec-ad), and its download server
refuses automated requests. So a team member downloads the per-category archives once
in a browser (``bottle.tar.xz``, ``carpet.tar.xz``, ...) and uploads them to Google Drive
(``MyDrive/defectlens/raw/``). Every notebook then extracts them from Drive to the fast
local disk, which takes about a minute. The full archive (``mvtec_anomaly_detection.tar.xz``)
also works; only our categories are extracted from it.

Each archive's SHA-256 fingerprint is recorded, so the exact files we used are documented
in the data card.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
from collections.abc import Iterable
from pathlib import Path

CHUNK = 8 * 1024 * 1024  # 8 MB read size: fast, with low memory use
FULL_ARCHIVE = "mvtec_anomaly_detection.tar.xz"


def sha256_of(path: Path) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _target_path(member_name: str, categories: set[str]) -> str | None:
    """Map an archive member to its output path, or None to skip it.

    Works whether the archive stores ``bottle/...`` at the top level or under one
    wrapper folder such as ``mvtec_anomaly_detection/bottle/...``.
    """
    parts = Path(member_name).parts
    for i, part in enumerate(parts[:2]):
        if part in categories:
            return str(Path(*parts[i:]))
    # Keep top-level text files (license.txt, readme.txt) for attribution.
    if parts and parts[-1].lower().endswith(".txt") and len(parts) <= 2:
        return parts[-1]
    return None


def extract_categories(archive: Path, out_dir: Path, categories: Iterable[str]) -> int:
    """Stream-extract only ``categories`` (and top-level .txt files) from a .tar.xz archive."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(categories)
    n_files = 0
    with tarfile.open(archive, mode="r|*") as tar:  # "r|" = streaming read, any compression
        for member in tar:
            if not member.isfile():
                continue
            target = _target_path(member.name, wanted)
            if target is None:
                continue
            dest = out_dir / target
            dest.parent.mkdir(parents=True, exist_ok=True)
            src = tar.extractfile(member)
            if src is None:
                continue
            with src, open(dest, "wb") as f:
                shutil.copyfileobj(src, f)
            n_files += 1
    return n_files


def prepare_mvtec_subset(categories: Iterable[str], data_dir: Path, raw_dir: Path) -> dict[str, str]:
    """Extract our categories from the archives in ``raw_dir`` into ``data_dir``.

    Uses ``<category>.tar.xz`` per category if present, else the full MVTec archive.
    Returns ``{archive file name: sha256}`` for the archives used.
    """
    categories = list(categories)
    data_dir, raw_dir = Path(data_dir), Path(raw_dir)
    fingerprints: dict[str, str] = {}
    todo = [c for c in categories if not (data_dir / c / "train").is_dir()]
    if not todo:
        print(f"Data already on local disk: {data_dir}")

    full = raw_dir / FULL_ARCHIVE
    for cat in todo:
        archive = raw_dir / f"{cat}.tar.xz"
        if not archive.exists():
            if full.exists():
                archive = full
            else:
                raise FileNotFoundError(
                    f"{archive} not found. Download '{cat}.tar.xz' from "
                    "https://www.mvtec.com/company/research/datasets/mvtec-ad (fill in the form), "
                    f"then upload it to Google Drive at {raw_dir}."
                )
        if archive.name not in fingerprints:
            fingerprints[archive.name] = sha256_of(archive)
        wanted = todo if archive == full else [cat]
        n = extract_categories(archive, data_dir, wanted)
        print(f"Extracted {n} files from {archive.name}")
        if archive == full:
            break  # the full archive contained every remaining category

    missing = [c for c in categories if not (data_dir / c / "train").is_dir()]
    if missing:
        raise FileNotFoundError(f"Categories missing after extraction: {missing}")
    return fingerprints
