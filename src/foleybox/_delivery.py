"""Stage related outputs and restore earlier files if publishing one fails."""

from __future__ import annotations

import shutil
import stat
import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path


def separate(first: Path, second: Path) -> None:
    a, b = first.resolve(), second.resolve()
    if (
        a == b
        or a in b.parents
        or b in a.parents
        or (first.exists() and second.exists() and first.samefile(second))
    ):
        raise ValueError(f"Choose separate paths for {first} and {second}")


def _state(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Choose a regular output file: {path}")
    return info.st_dev, info.st_ino, info.st_mtime_ns, info.st_size, info.st_mode


@contextmanager
def staged_set(targets: Sequence[Path]) -> Iterator[dict[Path, Path]]:
    """Encode everything first, then replace each destination in the supplied order."""
    for i, path in enumerate(targets):
        for other in targets[:i]:
            separate(path, other)
    initial = {path: _state(path) for path in targets}
    pending: dict[Path, Path] = {}
    backups: dict[Path, Path] = {}
    published: dict[Path, tuple[int, ...]] = {}
    keep: set[Path] = set()
    try:
        for path in targets:
            path.parent.mkdir(parents=True, exist_ok=True)
            folder = Path(tempfile.mkdtemp(dir=path.parent, prefix=".foleybox-"))
            pending[path] = folder / ("new" + path.suffix)
        yield pending
        expected = {}
        for path, temporary in pending.items():
            if not _state(temporary) or not temporary.stat().st_size:
                raise OSError(f"No output produced for {path}")
            if _state(path) != initial[path]:
                raise OSError(f"Output changed while encoding: {path}")
            if initial[path] is not None:
                temporary.chmod(initial[path][-1] & 0o777)
                if path != targets[-1]:
                    backups[path] = temporary.parent / "previous"
                    shutil.copy2(path, backups[path])
            expected[path] = _state(temporary)
        try:
            for path, temporary in pending.items():
                if _state(path) != initial[path]:
                    raise OSError(f"Output changed during publication: {path}")
                temporary.replace(path)
                published[path] = expected[path]
        except BaseException as error:
            unresolved = []
            for path in reversed(published):
                try:
                    if _state(path) != published[path]:
                        raise OSError(f"Another writer changed {path}")
                    if initial[path] is None:
                        path.unlink()
                    else:
                        backups[path].replace(path)
                except (ValueError, OSError) as restore_error:
                    copy = backups.get(path)
                    if copy is not None:
                        keep.add(copy.parent)
                    unresolved.append(f"{path} ({restore_error}). Recovery copy: {copy}")
            if unresolved:
                raise OSError("Failed to restore " + ", ".join(unresolved)) from error
            raise
    finally:
        for temporary in pending.values():
            if temporary.parent not in keep:
                shutil.rmtree(temporary.parent, ignore_errors=True)
