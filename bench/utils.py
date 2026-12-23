"""Petits utilitaires partagés : graines stables, git, horodatage."""
from __future__ import annotations

import hashlib
import os
import subprocess
from datetime import datetime, timezone


def stable_int(*parts: object, modulo: int = 2**31 - 1) -> int:
    """Entier déterministe à partir d'une clé (contrairement à hash(), stable entre processus)."""
    key = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % modulo


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git_info() -> dict:
    """Commit courant et état du dépôt (N5 : traçabilité des mesures)."""
    def _run(*cmd: str) -> str:
        try:
            return subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        except Exception:
            return ""

    commit = _run("git", "rev-parse", "HEAD")
    if not commit:  # dans Docker, .git est exclu : commit transmis par variable d'environnement
        return {"commit": os.getenv("GIT_COMMIT") or "inconnu", "dirty": None}
    dirty = bool(_run("git", "status", "--porcelain"))
    return {"commit": commit, "dirty": dirty}
