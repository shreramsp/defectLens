"""Download MVTec AD once and keep only the categories we use.

The official archive holds all 15 categories (~5 GB). We stream it, check its SHA-256
fingerprint while downloading (so a corrupted or tampered file is caught), and extract
only our categories plus the license/readme files. A plain .tar of that subset is
cached on Google Drive, so later Colab sessions restore it in about a minute instead of
downloading 5 GB again.
"""

from __future__ import annotations

import hashlib
import shutil
import tarfile
import urllib.request
from collections.abc import Iterable
from pathlib import Path

CHUNK = 8 * 1024 * 1024  # 8 MB read size: large enough to be fast, small enough for low memory


def download_with_sha256(url: str, dest: Path, expected_sha256: str) -> Path:
    """Download ``url`` to ``dest`` and verify its SHA-256. Skips the download if a verified file exists."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256_of(dest) == expected_sha256:
        print(f"Archive already present and verified: {dest}")
        return dest

    digest = hashlib.sha256()
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done, next_report = 0, 0.0
        while chunk := resp.read(CHUNK):
            out.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                print(f"  downloaded {done / 1e9:.2f} / {total / 1e9:.2f} GB")
                next_report += 0.1
    if digest.hexdigest() != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise ValueError("SHA-256 mismatch: the download is incomplete or not the official archive.")
    tmp.rename(dest)
    print(f"Download verified (SHA-256 OK): {dest}")
    return dest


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


def extract_categories(archive: Path, out_dir: Path, categories: Iterable[str]) -> Path:
    """Stream-extract only ``categories`` (and top-level .txt files) from the .tar.xz archive."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = set(categories)
    n_files = 0
    with tarfile.open(archive, mode="r|xz") as tar:  # "r|" = streaming, no random access needed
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
    print(f"Extracted {n_files} files for {sorted(wanted)} into {out_dir}")
    return out_dir


def save_subset_cache(data_dir: Path, cache_tar: Path, categories: Iterable[str]) -> Path:
    """Pack the extracted categories into one uncompressed .tar (PNG is already compressed)."""
    cache_tar = Path(cache_tar)
    cache_tar.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_tar.with_suffix(".tar.part")
    with tarfile.open(tmp, "w") as tar:
        for name in [*sorted(categories), "license.txt", "readme.txt"]:
            path = Path(data_dir) / name
            if path.exists():
                tar.add(path, arcname=name)
    tmp.rename(cache_tar)
    print(f"Cached subset to {cache_tar} ({cache_tar.stat().st_size / 1e9:.2f} GB)")
    return cache_tar


def restore_subset_cache(cache_tar: Path, data_dir: Path) -> Path:
    """Unpack the cached subset onto the fast local Colab disk."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(cache_tar, "r") as tar:
        tar.extractall(data_dir, filter="data")  # "data" filter blocks unsafe paths
    print(f"Restored cached subset from {cache_tar} into {data_dir}")
    return data_dir


def prepare_mvtec_subset(
    categories: Iterable[str],
    data_dir: Path,
    cache_tar: Path,
    url: str,
    sha256: str,
    download_dir: Path,
) -> Path:
    """Make ``data_dir/<category>`` available (Drive cache first, else the official URL)."""
    categories = list(categories)
    data_dir = Path(data_dir)
    if all((data_dir / c / "train").is_dir() for c in categories):
        print(f"Data already on local disk: {data_dir}")
        return data_dir
    if Path(cache_tar).exists():
        restore_subset_cache(cache_tar, data_dir)
    else:
        archive = download_with_sha256(url, Path(download_dir) / "mvtec_anomaly_detection.tar.xz", sha256)
        extract_categories(archive, data_dir, categories)
        save_subset_cache(data_dir, cache_tar, categories)
        archive.unlink()  # free ~5 GB of Colab disk; the subset cache is all we need
    missing = [c for c in categories if not (data_dir / c / "train").is_dir()]
    if missing:
        raise FileNotFoundError(f"Categories missing after preparation: {missing}")
    return data_dir
