"""Shared cross-container-safe atomic evidence writes."""
from __future__ import annotations

import os
from pathlib import Path
import tempfile


def atomic_replace(path: Path, payload, *, binary: bool = False) -> None:
    """Atomically replace ``path`` and make the result writable by sibling containers."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if binary else "w"
    with tempfile.NamedTemporaryFile(
        mode=mode, dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as stream:
        stream.write(payload)
        temporary = Path(stream.name)
    try:
        os.chmod(temporary, 0o666)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
