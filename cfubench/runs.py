"""Local file handoff. Receipts bind source bytes, not a leaderboard attestation."""

import hashlib
import json
import os
from pathlib import Path
import re
import stat
from dataclasses import asdict
from uuid import uuid4

from . import embench as suite

RUNS = suite.ROOT / 'agents/generated/cfubench'
MAX_BYTES = 1_000_000


def digest(data):
    return 'sha256:' + hashlib.sha256(data).hexdigest()


def fingerprint(value):
    return digest(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode())


def manifest(files):
    result = []
    for name, text in sorted(files.items()):
        data = text.encode()
        result.append({'path': name, 'size': len(data), 'sha256': digest(data)})
    return result


def publish(path, data):
    # Link, rather than replace: two collectors cannot overwrite one another.
    temp = path.with_name(uuid4().hex + '.tmp')
    with temp.open('x') as f:
        json.dump(data, f, sort_keys=True, indent=2)
        f.write('\n')
    try:
        os.link(temp, path)
    finally:
        temp.unlink()


def run_dir(run_id):
    if not re.fullmatch('[a-zA-Z0-9_-]{1,80}', run_id):
        raise ValueError('invalid run ID')
    path = RUNS / run_id
    if path.resolve() != path:
        raise ValueError('refusing symlinked run directory')
    return path


def network_metadata(root):
    """Return network/taint metadata recorded in recipe.json and agent.json."""
    root = Path(root)
    recipe = {}
    agent = {}
    try:
        recipe = json.loads((root / 'recipe.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        pass
    try:
        agent = json.loads((root / 'agent.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        pass
    if not isinstance(recipe, dict):
        recipe = {}
    if not isinstance(agent, dict):
        agent = {}
    agent_recipe = recipe.get('agent') if isinstance(recipe.get('agent'), dict) else {}
    network_mode = (
        agent_recipe.get('network_mode')
        if isinstance(agent_recipe.get('network_mode'), str)
        else (recipe.get('network_mode') if isinstance(recipe.get('network_mode'), str) else None)
    )
    network_track = (
        agent_recipe.get('network_track')
        if isinstance(agent_recipe.get('network_track'), str)
        else (recipe.get('network_track') if isinstance(recipe.get('network_track'), str) else None)
    )
    auth_mode = (
        agent_recipe.get('auth_mode')
        if isinstance(agent_recipe.get('auth_mode'), str)
        else (recipe.get('auth_mode') if isinstance(recipe.get('auth_mode'), str) else None)
    )
    if auth_mode is None and isinstance(agent.get('auth_mode'), str):
        auth_mode = agent['auth_mode']
    if network_mode is None and isinstance(agent.get('network_mode'), str):
        network_mode = agent['network_mode']
    web_tools = agent.get('web_tools_used')
    if not isinstance(web_tools, list):
        web_tools = []
    reasons = agent.get('taint_reasons')
    if not isinstance(reasons, list):
        reasons = []
    if network_mode == 'host' and 'open_network' not in reasons:
        reasons.append('open_network')
    if network_track == 'open' and 'open_network' not in reasons:
        reasons.append('open_network')
    if auth_mode == 'host_login' and 'host_login' not in reasons:
        reasons.append('host_login')
    if web_tools and 'web_tool_used' not in reasons:
        reasons.append('web_tool_used')
    tainted = bool(agent.get('tainted')) or bool(reasons)
    metadata = {
        'network_mode': network_mode,
        'network_track': network_track,
        'web_tools_used': web_tools,
        'taint_reasons': reasons,
        'tainted': tainted,
    }
    if auth_mode is not None:
        metadata['auth_mode'] = auth_mode
    return metadata


def task_record(task, originals, references, platform=None):
    record = {'schema': 'embench/1', 'task': asdict(task),
              'measurement': suite.embench.measurement_parameters(),
              'inputs': manifest({**originals, **references}), 'editable': sorted(originals)}
    if platform is not None:
        record['platform'] = platform
    return record


def prepare(task, run_id, *, extra='', recipe=None, platform=None, scratch='/tmp', self_test=None,
            round_number=None, max_rounds=None):
    originals, references = task.sources()
    record = task_record(task, originals, references, platform)
    instruction = task.instruction(
        originals, scratch=scratch, self_test=self_test,
        round_number=round_number, max_rounds=max_rounds,
    ) + ('\n\n' + extra if extra else '')
    root = run_dir(run_id)
    root.mkdir(parents=True, mode=0o700)
    publish(root / 'task.json', record)
    publish(root / 'recipe.json', {'instruction': instruction, 'agent': recipe,
                                    **({'platform': platform} if platform is not None else {})})
    for name, text in suite.public_view({**references, **originals}).items():
        path = root / 'work' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode())
    return root, instruction


def _read_tree(root, expected):
    """Read exactly the declared two-level tree after the solver has exited."""
    dirs = {p.split('/')[0] for p in expected}
    files = {}
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_DIRECTORY
    fd = os.open(root, flags)
    try:
        if set(os.listdir(fd)) != dirs:
            raise ValueError('unexpected or missing workspace directory')
        for folder in dirs:
            sub = os.open(folder, flags, dir_fd=fd)
            try:
                for name in os.listdir(sub):
                    key = folder + '/' + name
                    if key not in expected:
                        raise ValueError(f'undeclared file: {key}')
                    source = os.open(name, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW, dir_fd=sub)
                    try:
                        info = os.fstat(source)
                        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size > MAX_BYTES:
                            raise ValueError(f'invalid file: {key}')
                        with os.fdopen(source, 'rb', closefd=False) as stream:
                            data = stream.read(MAX_BYTES + 1)
                        if len(data) != info.st_size or b'\0' in data:
                            raise ValueError(f'invalid source bytes: {key}')
                        files[key] = data.decode()
                    finally:
                        os.close(source)
            finally:
                os.close(sub)
    finally:
        os.close(fd)
    if files.keys() != expected.keys():
        raise ValueError('missing workspace file')
    return files


def _load(root):
    record = json.loads((root / 'task.json').read_text())
    task = suite.Task(**record['task'])
    originals, references = task.sources()
    if record != task_record(task, originals, references, record.get('platform')):
        raise ValueError('task or baseline changed; prepare a new run')
    return task, record, originals, references


def _validate(originals, candidate):
    if candidate.keys() != originals.keys():
        raise ValueError('wrong deliverables')
    view = suite.public_view(originals)
    for prefix in ('design/', 'src/'):
        if not any(k.startswith(prefix) and candidate[k] != view[k] for k in view):
            raise ValueError('co-design requires both hardware and workload changes')
    for name, text in candidate.items():
        if not text.strip() or len(text.encode()) > MAX_BYTES or '\0' in text:
            raise ValueError(f'invalid deliverable: {name}')
    return {k: suite.restore_source(originals[k], v) if k.endswith('.c') else v
            for k, v in candidate.items()}


def _receipt(root, record, candidate):
    files = manifest(candidate)
    return {'schema': 'local-receipt/1', 'task_digest': fingerprint(record),
            'recipe_digest': digest((root / 'recipe.json').read_bytes()),
            'candidate_digest': fingerprint(files), 'files': files}


def _work_candidate(root, originals, references):
    fixed = suite.public_view(references)
    tree = _read_tree(root / 'work', {**originals, **fixed})
    if any(tree[k] != v for k, v in fixed.items()):
        raise ValueError('protected input changed')
    return {k: tree[k] for k in originals}


def preview(root):
    """Validate the live workspace and return its frozen view without sealing."""
    task, record, originals, references = _load(root)
    candidate = _work_candidate(root, originals, references)
    receipt = _receipt(root, record, candidate)
    return task, receipt, _validate(originals, candidate)


def seal(root, *, require_agent=True):
    _, record, originals, references = _load(root)
    recipe = json.loads((root / 'recipe.json').read_text())
    if (require_agent and recipe['agent']
            and json.loads((root / 'agent.json').read_text())['status'] != 'completed'):
        raise ValueError('agent did not finish successfully')
    candidate = _work_candidate(root, originals, references)
    _validate(originals, candidate)
    receipt = _receipt(root, record, candidate)
    path = root / 'submission.json'
    payload = {'receipt': receipt, 'sources': candidate}
    try:
        publish(path, payload)
    except FileExistsError:
        if json.loads(path.read_text()) != payload:
            raise ValueError('run already sealed with different content') from None
    return receipt


def replay(root):
    task, record, originals, _ = _load(root)
    payload = json.loads((root / 'submission.json').read_text())
    candidate = payload['sources']
    receipt = _receipt(root, record, candidate)
    if payload['receipt'] != receipt:
        raise ValueError('submission digest mismatch')
    return task, receipt, _validate(originals, candidate)
