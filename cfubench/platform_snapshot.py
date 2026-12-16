"""Build and verify an allowlisted, read-only platform snapshot for Zone A.

The snapshot is built by inclusion from the pinned checkout. It deliberately
never walks the private benchmark source tree or the solver/grader directories.
"""

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import shutil


ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = ROOT / 'agents/generated/platform'
MANIFEST_NAME = 'platform.manifest.json'
LEGACY_MANIFEST_NAME = 'manifest.json'

FILES = (
    'build.sbt',
    '.jvmopts',
    'sw/Makefile',
    'benchmarks/embench-iot/support/beebsc.c',
    'benchmarks/embench-iot/support/beebsc.h',
    'benchmarks/embench-iot/support/support.h',
)
DIRS = (
    'project',
    'src/main/scala',
    'src/main/python/amaranth_cfu',
    'ext/SpinalHDL',
    'ext/rvls/bindings/jni',
    'ext/rvls/bindings/spinal',
    'sw/MiCo-Lib',
    'sw/embench',
)
SKIP_PARTS = frozenset({'.git', 'target', 'simWorkspace', '__pycache__', '.bsp', '.metals', 'out'})


def _sha256(path):
    digest = hashlib.sha256()
    size = 0
    with path.open('rb') as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
            size += len(chunk)
    return 'sha256:' + digest.hexdigest(), size


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def _digest_payload(payload):
    """Hash platform content, not the unrelated repository HEAD commit."""
    return {key: value for key, value in payload.items() if key != 'source_commit'}


def _git_metadata(root):
    def git(*args):
        return subprocess.check_output(
            ['git', '-C', str(root), *args], text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        commit = git('rev-parse', 'HEAD')
        gitlinks = {}
        for line in git('submodule', 'status', '--recursive').splitlines():
            fields = line.strip().lstrip('-+U').strip().split()
            if len(fields) >= 2 and len(fields[0]) == 40:
                gitlinks[fields[1]] = fields[0]
    except (OSError, subprocess.CalledProcessError):
        return {'commit': None, 'gitlinks': {}}
    return {'commit': commit, 'gitlinks': gitlinks}


def _relevant_gitlinks(gitlinks, files, dirs):
    allowed = (*files, *dirs)

    def relevant(path):
        return any(path == item or path.startswith(item + '/') or item.startswith(path + '/')
                   for item in allowed)

    return {path: revision for path, revision in gitlinks.items() if relevant(path)}


def _check_path_components(root, rel, label):
    """Reject relative escapes and symlinks in every component of an allowlisted path."""
    candidate = Path(rel)
    if candidate.is_absolute():
        raise ValueError(f'platform snapshot rejects absolute path: {label}/{rel}')
    current = root
    for part in candidate.parts:
        if part in ('', '.'):
            continue
        if part == '..':
            raise ValueError(f'platform snapshot rejects path traversal: {label}/{rel}')
        current = current / part
        try:
            info = os.lstat(current)
        except OSError as exc:
            raise ValueError(f'required platform path is missing: {rel}') from exc
        if stat.S_ISLNK(info.st_mode):
            raise ValueError(f'platform snapshot rejects symlink: {label}/{rel}')


def _walk(root, rel, label, files):
    path = root / rel
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise ValueError(f'required platform path is missing: {rel}') from exc
    if stat.S_ISLNK(info.st_mode):
        raise ValueError(f'platform snapshot rejects symlink: {label}/{rel}')
    if stat.S_ISREG(info.st_mode):
        files.append((rel, path))
        return
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f'platform snapshot rejects special file: {label}/{rel}')
    for entry in sorted(os.scandir(path), key=lambda item: item.name):
        name = entry.name
        if name in SKIP_PARTS:
            continue
        child = f'{rel}/{name}' if rel else name
        item = os.lstat(entry.path)
        if stat.S_ISLNK(item.st_mode):
            raise ValueError(f'platform snapshot rejects symlink: {label}/{child}')
        if stat.S_ISDIR(item.st_mode):
            _walk(root, child, label, files)
        elif stat.S_ISREG(item.st_mode):
            files.append((child, Path(entry.path)))
        else:
            raise ValueError(f'platform snapshot rejects special file: {label}/{child}')


def _collect(root, files, dirs):
    entries = {}
    for rel in files:
        _check_path_components(root, rel, 'file')
        path = root / rel
        info = os.lstat(path)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise ValueError(f'platform file is not a regular file: {rel}')
        entries[rel] = path
    for rel in dirs:
        _check_path_components(root, rel, 'dir')
        found = []
        _walk(root, rel, 'dir', found)
        for item, path in found:
            entries[item] = path
    return sorted(entries.items())


def _manifest(root, files, dirs):
    entries = []
    for rel, path in _collect(root, files, dirs):
        digest, size = _sha256(path)
        entries.append({'path': rel, 'size': size, 'sha256': digest})
    git = _git_metadata(root)
    payload = {
        'schema': 'platform/1',
        'source_commit': git['commit'],
        'gitlinks': _relevant_gitlinks(git['gitlinks'], files, dirs),
        'files': entries,
        'allowlist': {'files': list(files), 'dirs': list(dirs)},
        'excluded_parts': sorted(SKIP_PARTS),
    }
    digest = 'sha256:' + hashlib.sha256(_canonical(_digest_payload(payload))).hexdigest()
    return payload, digest


def _chmod_tree(path, *, writable):
    """Adjust write bits for a snapshot tree while preserving its other modes."""
    path = Path(path)
    if not path.exists():
        return
    items = [path]
    for base, dirs, files in os.walk(path):
        items.extend(Path(base) / name for name in dirs)
        items.extend(Path(base) / name for name in files)
    for item in items:
        mode = stat.S_IMODE(os.lstat(item).st_mode)
        if writable:
            mode |= stat.S_IWUSR
        else:
            mode &= ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)
        os.chmod(item, mode)


def _remove_tree(path):
    path = Path(path)
    if not path.exists():
        return
    _chmod_tree(path, writable=True)
    shutil.rmtree(path, ignore_errors=True)


def _manifest_path(target):
    for name in (MANIFEST_NAME, LEGACY_MANIFEST_NAME):
        path = target / name
        if path.is_file():
            return path
    return target / MANIFEST_NAME


@dataclass(frozen=True)
class PlatformSnapshot:
    digest: str
    root: Path
    manifest_path: Path
    manifest: dict


def _load(target, expected_digest):
    manifest_path = _manifest_path(target)
    repo = target / 'repo'
    if not manifest_path.is_file() or not repo.is_dir():
        raise ValueError(f'incomplete platform snapshot: {target}')
    data = json.loads(manifest_path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('platform manifest is not an object')
    digest = data.get('manifest_digest')
    payload = {key: value for key, value in data.items() if key != 'manifest_digest'}
    actual = 'sha256:' + hashlib.sha256(_canonical(_digest_payload(payload))).hexdigest()
    if digest != actual or digest != expected_digest:
        raise ValueError('platform manifest digest mismatch')
    if target.name != digest.split(':', 1)[1]:
        raise ValueError('platform snapshot directory name does not match its digest')
    for item in data.get('files', []):
        rel = item.get('path')
        if not isinstance(rel, str) or Path(rel).is_absolute() or '..' in Path(rel).parts:
            raise ValueError('platform manifest contains an invalid file path')
        path = repo / rel
        try:
            info = os.lstat(path)
        except OSError as exc:
            raise ValueError(f'platform snapshot file is missing: {rel}') from exc
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f'platform snapshot file is not regular: {rel}')
        content_digest, size = _sha256(path)
        if size != item.get('size') or content_digest != item.get('sha256'):
            raise ValueError(f'platform snapshot content mismatch: {rel}')
    return PlatformSnapshot(digest=digest, root=repo, manifest_path=manifest_path, manifest=data)


def ensure_snapshot(repo=None, cache=None, *, files=FILES, dirs=DIRS):
    """Return a content-addressed, allowlisted platform snapshot.

    Building uses a staging directory and an atomic rename, so a partial
    snapshot is never mounted. Existing snapshots are validated by manifest
    digest before reuse.
    """
    raw_root = Path(repo) if repo is not None else ROOT
    try:
        raw_info = os.lstat(raw_root)
    except OSError as exc:
        raise ValueError(f'platform source root is missing: {raw_root}') from exc
    if stat.S_ISLNK(raw_info.st_mode):
        raise ValueError('platform source root must not be a symlink')
    root = raw_root.resolve()
    if not root.is_dir():
        raise ValueError(f'platform source root is missing: {root}')
    payload, digest = _manifest(root, files, dirs)
    cache_root = Path(cache) if cache is not None else CACHE_ROOT
    cache_root.mkdir(parents=True, exist_ok=True)
    target = cache_root / digest.split(':', 1)[1]
    if target.exists():
        return _load(target, digest)

    temp = Path(tempfile.mkdtemp(prefix='.build-', dir=cache_root))
    try:
        dest = temp / 'repo'
        expected = {item['path']: item['sha256'] for item in payload['files']}
        for rel, source in _collect(root, files, dirs):
            output = dest / rel
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, output)
            copied_digest, _size = _sha256(output)
            if copied_digest != expected[rel]:
                raise ValueError(f'platform source changed while snapshotting: {rel}')
        manifest = {**payload, 'manifest_digest': digest}
        (temp / MANIFEST_NAME).write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
        )
        _chmod_tree(temp, writable=False)
        try:
            os.rename(temp, target)
        except OSError:
            if not target.exists():
                raise
            _remove_tree(temp)
        return _load(target, digest)
    finally:
        if temp.exists():
            _remove_tree(temp)
