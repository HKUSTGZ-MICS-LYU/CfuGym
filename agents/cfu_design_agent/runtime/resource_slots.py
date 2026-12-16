"""Independent, process-shared simulator and Vivado limits per checkout."""
from contextlib import contextmanager
import fcntl
import os
import subprocess
import time

from . import processes, sbt_guard


def vivado_slots():
    try:
        count = int(os.getenv('CFU_VIVADO_SLOTS', '1'))
    except ValueError:
        count = 0
    if not 1 <= count <= 16:
        raise OSError('CFU_VIVADO_SLOTS must be in 1..16')
    return count


@contextmanager
def acquire(root, resource, timeout, slots, timing):
    """Never hold the Scala workspace lock while waiting for a slot."""
    if resource not in ('sim', 'vivado') or not 1 <= slots <= 16:
        raise ValueError('invalid resource pool')
    directory = root / 'agents/generated'
    directory.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    deadline = start + timeout
    while True:
        processes.check_cancelled()
        for i in range(slots):
            fd = os.open(directory / f'.{resource}-slot-{i}.lock',
                         os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
            try:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                processes.check_cancelled()
                timing.update(slot=i, slot_wait_seconds=round(time.monotonic() - start, 6))
                yield
                return
            finally:
                os.close(fd)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            timing['slot_wait_seconds'] = round(time.monotonic() - start, 6)
            exc = subprocess.TimeoutExpired([resource], timeout, stderr=f'{resource} slot queue expired')
            exc.phase = 'slot_wait' if resource == 'sim' else 'vivado_slot_wait'
            exc.timing = timing
            raise exc
        time.sleep(min(sbt_guard.POLL_SECONDS, remaining))


@contextmanager
def command_guard(command_id, args, root, timeout, timing):
    if command_id == 'vivado_cost':
        with acquire(root, 'vivado', timeout, vivado_slots(), timing), sbt_guard.phase(timing, 'vivado'):
            yield None
    else:
        with sbt_guard.command_guard(args, root, timeout, timing=timing) as env:
            yield env
