"""Fetch the authors' code at a pinned commit and import it (protocol section 5).

Third-party code is never copied into this repository: each adapter fetches only the
files it needs with a sparse, blob-less git checkout, and reuses it while the commit
matches.
"""

from __future__ import annotations

import importlib
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

from ..utils import get_logger


def _git(*args: str) -> None:
    result = subprocess.run(["git", *args], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{result.stderr}")


def fetch_repo(url: str, commit: str, paths: list[str], dest: str | Path) -> Path:
    """Check out ``paths`` (files or ``dir/``) of ``url`` at ``commit`` into ``dest``."""
    dest = Path(dest)
    marker = dest / ".sdzs_checkout"
    wanted = "\n".join([commit, *sorted(paths)])
    if marker.exists() and marker.read_text(encoding="utf-8") == wanted:
        return dest
    get_logger().info("Fetching %s at %s", url, commit[:10])
    shutil.rmtree(dest, ignore_errors=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _git("clone", "--quiet", "--filter=blob:none", "--no-checkout", url, str(dest))
    _git("-C", str(dest), "config", "core.sparseCheckout", "true")
    patterns = [f"/{p.strip('/')}/" if p.endswith("/") else f"/{p}" for p in paths]
    (dest / ".git" / "info").mkdir(parents=True, exist_ok=True)
    (dest / ".git" / "info" / "sparse-checkout").write_text("\n".join(patterns) + "\n", encoding="utf-8")
    _git("-C", str(dest), "checkout", "--quiet", commit)
    missing = [p for p in paths if not (dest / p).exists()]
    if missing:
        raise FileNotFoundError(f"{url}@{commit[:10]} has no {missing}")
    marker.write_text(wanted, encoding="utf-8")
    return dest


def ensure_packages(packages: dict[str, str]) -> None:
    """``pip install`` the missing ones of ``{import name: pip requirement}``."""
    missing = [req for name, req in packages.items() if importlib.util.find_spec(name) is None]
    if missing:
        get_logger().info("Installing %s", missing)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()


def import_from(root: str | Path, *names: str) -> list[ModuleType]:
    """Import top-level modules of a fetched repository.

    ``root`` stays first on ``sys.path`` (the authors' code uses absolute imports). A module
    of the same name loaded from elsewhere (another method's repository) is dropped first.
    """
    root = str(Path(root).resolve())
    if root in sys.path:
        sys.path.remove(root)
    sys.path.insert(0, root)
    for name in names:
        loaded = sys.modules.get(name)
        origin = getattr(loaded, "__file__", None) or ""
        if loaded is not None and not str(Path(origin).resolve()).startswith(root):
            for key in [k for k in sys.modules if k == name or k.startswith(f"{name}.")]:
                del sys.modules[key]
    return [importlib.import_module(name) for name in names]
