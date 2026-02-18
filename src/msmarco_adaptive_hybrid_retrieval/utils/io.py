from __future__ import annotations

import gzip
import hashlib
import json
import os
import tarfile
from pathlib import Path
from typing import Any, Dict, Iterable


def compute_hash(path: str | Path, algorithm: str = "sha256", chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.new(algorithm)
    file_path = Path(path)
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def ensure_parent(path: str | Path) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def write_json(data: Dict[str, Any], path: str | Path) -> None:
    file_path = ensure_parent(path)
    with file_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def read_json(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def file_size_bytes(path: str | Path) -> int:
    return Path(path).stat().st_size


def dir_size_bytes(path: str | Path) -> int:
    root = Path(path)
    total = 0
    for p in root.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def verify_archive_integrity(path: str | Path) -> bool:
    file_path = Path(path)
    suffixes = "".join(file_path.suffixes)

    if suffixes.endswith(".tar.gz"):
        with tarfile.open(file_path, mode="r:gz") as tf:
            members = tf.getmembers()
            if not members:
                raise ValueError(f"Archive {file_path} is empty.")
            return True

    if suffixes.endswith(".gz"):
        with gzip.open(file_path, mode="rb") as f:
            _ = f.read(1024)
        return True

    return file_path.exists() and file_path.stat().st_size > 0


def chunks(values: Iterable[Any], n: int) -> Iterable[list[Any]]:
    batch: list[Any] = []
    for v in values:
        batch.append(v)
        if len(batch) == n:
            yield batch
            batch = []
    if batch:
        yield batch


def safe_symlink_or_copy(src: str | Path, dst: str | Path) -> None:
    src_path = Path(src)
    dst_path = ensure_parent(dst)
    if dst_path.exists():
        return
    try:
        os.symlink(src_path, dst_path)
    except OSError:
        dst_path.write_bytes(src_path.read_bytes())
