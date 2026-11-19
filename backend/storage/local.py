"""Local persistent storage: availability checks, folder creation and error translation.

Every persistent read or write calls :func:`require_storage` first. It makes sure the project root exists and is
writable, and raises :class:`StorageUnavailableError` with a clear explanation otherwise (e.g. the folder is on an
unplugged external disk, or permissions are wrong). :func:`storage_guard` turns low-level disk errors (disk full,
read-only file system, permission denied) into the same error type with the action that failed.
"""

from __future__ import annotations

import contextlib
import errno
import functools
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterator, TypeVar

from ..config import ENV_PROJECT_ROOT, PROJECT_DIRS, StorageConfig, get_config

if TYPE_CHECKING:
    from .paths import ProjectPaths

T = TypeVar("T")
log = logging.getLogger("qadt.storage")

STORAGE_HELP = f"""\
The project's local storage folder is not usable, so nothing can be downloaded, trained or saved.

Check that the folder exists and is writable, or point the project at another folder:

    export {ENV_PROJECT_ROOT}=/path/to/a/writable/folder      # default: the repository folder
    python scripts/setup_environment.py"""

_DISK_ERRNOS = {errno.ENOSPC: "the disk is full", errno.EROFS: "the file system is read-only",
                errno.EACCES: "permission denied", errno.EPERM: "operation not permitted",
                errno.EIO: "input/output error (disk problem)"}


class StorageUnavailableError(RuntimeError):
    def __init__(self, detail: str = "", instructions: str = STORAGE_HELP):
        super().__init__(f"{detail}\n\n{instructions}" if detail else instructions)


def storage_available(config: StorageConfig | None = None) -> bool:
    config = config or get_config()
    try:
        root = config.project_root
        return root.is_dir() and os.access(root, os.W_OK)
    except OSError:
        return False


def require_storage(config: StorageConfig | None = None) -> StorageConfig:
    """Create the project root if needed and check it is writable."""
    config = config or get_config()
    root = config.project_root
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise StorageUnavailableError(f"cannot create the project folder {root}: {exc}") from exc
    if not os.access(root, os.W_OK):
        raise StorageUnavailableError(f"the project folder {root} is not writable")
    return config


@contextlib.contextmanager
def storage_guard(action: str = "storage operation") -> Iterator[None]:
    """Translate disk-level failures into :class:`StorageUnavailableError` naming the failed action."""
    try:
        yield
    except StorageUnavailableError:
        raise
    except OSError as exc:
        if exc.errno in _DISK_ERRNOS:
            raise StorageUnavailableError(f"{action} failed: {_DISK_ERRNOS[exc.errno]} ({exc})") from exc
        raise


def guarded(func: Callable[..., T]) -> Callable[..., T]:
    """Decorator form of :func:`storage_guard` that also calls :func:`require_storage`."""

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        require_storage()
        with storage_guard(func.__name__):
            return func(*args, **kwargs)

    return wrapper


def ensure_project_structure(config: StorageConfig | None = None) -> Path:
    """Create the full project folder tree. Returns the project root."""
    config = require_storage(config)
    with storage_guard("Creating project folders"):
        for rel in PROJECT_DIRS:
            (config.project_root / rel).mkdir(parents=True, exist_ok=True)
    return config.project_root


def setup_storage() -> "ProjectPaths":
    """Create the folder tree and return the project paths."""
    from .paths import ProjectPaths

    config = get_config()
    ensure_project_structure(config)
    return ProjectPaths(config)


def local_scratch_dir(*parts: str) -> Path:
    """Temporary working directory (``<project>/.scratch``). Never use it for anything that must persist."""
    path = get_config().local_scratch.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return path
