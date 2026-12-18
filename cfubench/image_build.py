"""Build the immutable solver toolchain image from the allowlisted platform snapshot.

The image contains the public platform sources, pinned toolchains, prewarmed
sbt/Coursier/Ivy caches and the public self-test helpers. It never contains
the private grading tree, hidden verifier bodies or Vivado.
"""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from . import platform_snapshot


ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = ROOT / 'containers/cfubench/Dockerfile'
CLIENT = Path(__file__).resolve().parent / 'client'
DEFAULT_TAG = 'cfubench/solver:local'


def _copy_client(context):
    target = context / 'client'
    target.mkdir()
    for name in ('bench', 'selftest', 'llm-relay', 'entrypoint'):
        source = CLIENT / name
        if not source.is_file():
            raise ValueError(f'missing client helper: {source}')
        destination = target / name
        shutil.copy2(source, destination)
        destination.chmod(0o755)


def build_image(tag=DEFAULT_TAG, *, docker='docker', snapshot=None):
    docker_bin = shutil.which(docker)
    if not docker_bin:
        raise ValueError('Docker CLI is required to build the solver image')
    if not DOCKERFILE.is_file():
        raise ValueError(f'missing Dockerfile: {DOCKERFILE}')
    platform = snapshot or platform_snapshot.ensure_snapshot()
    with tempfile.TemporaryDirectory(prefix='cfubench-image-') as temporary:
        temporary = Path(temporary)
        context = temporary / 'context'
        context.mkdir()
        shutil.copy2(DOCKERFILE, context / 'Dockerfile')
        shutil.copytree(platform.root, context / 'platform/repo')
        _copy_client(context)
        iidfile = temporary / 'image.iid'
        subprocess.run([
            docker_bin, 'build',
            '--file', str(context / 'Dockerfile'),
            '--tag', tag,
            '--iidfile', str(iidfile),
            '--build-arg', f'PLATFORM_MANIFEST_DIGEST={platform.digest}',
            str(context),
        ], check=True)
        if not iidfile.is_file():
            raise ValueError('Docker build did not produce an image ID')
        image_id = iidfile.read_text(encoding='utf-8').strip()
    if not image_id:
        raise ValueError('Docker build did not produce an image ID')
    data = json.loads(subprocess.check_output(
        [docker_bin, 'image', 'inspect', '--format', '{{json .}}', image_id],
        text=True,
    ))
    if not isinstance(data, dict):
        raise ValueError('Docker image inspect did not return an image object')
    label = ((data.get('Config') or {}).get('Labels') or {}).get(
        'cfubench.platform.manifest_digest')
    if label != platform.digest:
        raise ValueError('built image platform digest does not match the snapshot')
    return {'image': tag, 'image_id': image_id,
            'platform_manifest_digest': platform.digest}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default=DEFAULT_TAG)
    parser.add_argument('--docker', default='docker')
    args = parser.parse_args(argv)
    try:
        result = build_image(args.tag, docker=args.docker)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        print(f'cfubench image: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
