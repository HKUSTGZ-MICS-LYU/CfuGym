"""Safe cleanup helpers for disposable generated run trees."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import stat


EVALUATION_ID = re.compile(r"bench_[0-9a-f]{32}")


def rmtree(path: Path) -> None:
    """Remove a disposable tree even when a container left read-only files."""
    path = Path(path)
    if not path.exists() and not path.is_symlink():
        return
    if path.is_symlink() or not path.is_dir():
        try:
            path.unlink()
        except OSError:
            pass
        return
    try:
        info = os.lstat(path)
        os.chmod(path, stat.S_IMODE(info.st_mode) | stat.S_IWUSR | stat.S_IXUSR)
    except OSError:
        pass
    for base, dirs, files in os.walk(path, topdown=True, followlinks=False):
        for name in dirs:
            item = Path(base) / name
            try:
                info = os.lstat(item)
                if not stat.S_ISLNK(info.st_mode):
                    os.chmod(item, stat.S_IMODE(info.st_mode) | stat.S_IWUSR | stat.S_IXUSR)
            except OSError:
                pass
        for name in files:
            item = Path(base) / name
            try:
                info = os.lstat(item)
                if not stat.S_ISLNK(info.st_mode):
                    os.chmod(item, stat.S_IMODE(info.st_mode) | stat.S_IWUSR)
            except OSError:
                pass
    shutil.rmtree(path, ignore_errors=True)


def clean_heavy(root: Path) -> None:
    """Drop the large disposable parts of a run workspace."""
    root = Path(root)
    for name in ("scratch", "home"):
        rmtree(root / name)
    for rel in ("opencode-proxy.json", "codex-proxy.toml"):
        try:
            (root / rel).unlink()
        except OSError:
            pass


def remove_evaluation_workspace(runs_root: Path, evaluation_id, *, cost_backend: str) -> bool:
    """Remove a Yosys evaluation workspace, but keep Vivado PPA evidence."""
    if cost_backend == "vivado":
        return False
    if not isinstance(evaluation_id, str) or not EVALUATION_ID.fullmatch(evaluation_id):
        return False
    target = Path(runs_root) / evaluation_id
    if target.exists() or target.is_symlink():
        rmtree(target)
        return True
    return False
