"""Receipt identity for checkouts that may not have integration remote refs."""
from __future__ import annotations

from pathlib import Path
import subprocess


def _resolve(ref: str, root: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--verify", f"{ref}^{{commit}}"],
            cwd=root, capture_output=True, text=True, timeout=5, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    commit = result.stdout.strip()
    return commit or None


DEFAULT_INTEGRATION_REF = "origin/main"


def integration_identity(ref: str | Path = DEFAULT_INTEGRATION_REF, root: Path | None = None) -> dict[str, str | bool]:
    """Record the integration ref when present, otherwise identify checkout HEAD."""
    if isinstance(ref, Path):
        root = ref
        ref = DEFAULT_INTEGRATION_REF
    if root is None:
        root = Path(__file__).resolve().parents[3]
    source_commit = _resolve("HEAD", root)
    if source_commit is None:
        raise RuntimeError(f"cannot resolve checkout HEAD in {root}")
    integration_commit = _resolve(ref, root)
    available = integration_commit is not None
    return {
        "source_commit": source_commit,
        "integration_ref": ref,
        "integration_commit": integration_commit or source_commit,
        "integration_ref_available": available,
        "integration_commit_source": "integration_ref" if available else "checkout_head_fallback",
    }
