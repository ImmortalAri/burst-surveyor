"""Memory-aware scheduling. Only the coordinator commits completed worker output."""

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from contextlib import contextmanager
import multiprocessing
from multiprocessing.connection import wait as wait_for_sentinel
import os
from pathlib import Path
import tempfile
import time
from threading import Lock

import psutil

from . import _cgroups
from ._storage import read, write

MIB = 1024**2
RESERVE_MIB = 512
RESERVE_FRACTION = 0.10
MEMORY_WAIT_SECONDS = 30
EVENT_WATCHDOG_SECONDS = 600


def _write_worker_result(result_path, work, args):
    configure_worker()
    write(result_path, work(*args))


def _close_worker(process, grace=0):
    if not wait_for_sentinel([process.sentinel], grace):
        process.terminate()
        if not wait_for_sentinel([process.sentinel], 2):
            process.kill()
            wait_for_sentinel([process.sentinel])
    # Process.start() polls all multiprocessing children. Serialize the POSIX
    # waitpid calls with startup and leave the blocking watchdog wait outside.
    with _SPAWN_LOCK:
        process.join()
        process.close()


def run_isolated(work, args, *, scratch, timeout=EVENT_WATCHDOG_SECONDS):
    """Run one event in a killable process. Never return a partial result."""
    with tempfile.TemporaryDirectory(dir=scratch) as temporary:
        result_path = Path(temporary) / "result.json"
        ctx = multiprocessing.get_context("spawn")
        process = ctx.Process(target=_write_worker_result, args=(result_path, work, args))
        with _spawn_environment():
            process.start()
        try:
            if not wait_for_sentinel([process.sentinel], timeout):
                raise TimeoutError(f"Emergency event watchdog exceeded {timeout:g} seconds")
            with _SPAWN_LOCK:
                process.join()
                exitcode = process.exitcode
            if exitcode != 0:
                raise RuntimeError(f"Event worker exited with code {exitcode}")
            return read(result_path)
        finally:
            _close_worker(process)


def _serve_worker(connection):
    configure_worker()
    with connection:
        while True:
            try:
                result_path, work, args = connection.recv()
            except EOFError:
                return
            write(result_path, work(*args))
            connection.send(None)


class IsolatedWorker:
    """Keep one killable interpreter warm between sequential jobs."""

    def __init__(self):
        self.process = None
        self.connection = None

    def _start(self):
        ctx = multiprocessing.get_context("spawn")
        connection, child = ctx.Pipe()
        process = ctx.Process(target=_serve_worker, args=(child,))
        try:
            with _spawn_environment():
                process.start()
        except BaseException:
            connection.close()
            process.close()
            raise
        finally:
            child.close()
        self.process, self.connection = process, connection

    def run(self, work, args, *, scratch, timeout=EVENT_WATCHDOG_SECONDS):
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            result_path = Path(temporary) / "result.json"
            try:
                if self.process is None:
                    self._start()
                self.connection.send((result_path, work, args))
                if not self.connection.poll(timeout):
                    raise TimeoutError(f"Emergency event watchdog exceeded {timeout:g} seconds")
                self.connection.recv()
                return read(result_path)
            except (EOFError, BrokenPipeError) as exc:
                self.close()
                raise RuntimeError("Isolated event worker exited without a result") from exc
            except BaseException:
                self.close()
                raise

    def close(self):
        if self.process is None:
            return False
        self.connection.close()
        _close_worker(self.process, grace=0.2)
        self.process = self.connection = None
        return True


def estimate_bytes(event):
    return MIB * max(
        384, 192 + 6 * max(event["input_bytes"], event["expanded_bytes"]) / MIB
    )


_THREAD_ENV = dict.fromkeys(
    ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
     "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"), "1"
)
_WORKER_ENV = {**_THREAD_ENV, "MPLBACKEND": "Agg"}
_SPAWN_LOCK = Lock()


@contextmanager
def _spawn_environment():
    # Spawn imports the caller's main module before the worker initializer runs.
    with _SPAWN_LOCK:
        saved = {key: os.environ.get(key) for key in _WORKER_ENV}
        os.environ.update(_WORKER_ENV)
        try:
            yield
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def configure_worker():
    from threadpoolctl import threadpool_limits

    os.environ.update(_WORKER_ENV)
    threadpool_limits(limits=1)


def worker_setting(value):
    if isinstance(value, str):
        if value == "auto":
            return value
        if value.isdecimal():
            value = int(value)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("workers must be auto or a positive integer")
    return value


def cpu_capacity():
    try:
        logical = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        process_count = getattr(os, "process_cpu_count", None)
        logical = (process_count() if process_count else None) or os.cpu_count() or 1
    return max(1, _cgroups.cpu_limit(logical))


def available_bytes(pairs=None):
    if pairs is None:
        pairs = _cgroups.memory_files()
    return _cgroups.available_memory(psutil.virtual_memory().available, pairs)


def reserve_bytes(free):
    return max(RESERVE_MIB * MIB, int(free * RESERVE_FRACTION))


def memory_budget():
    free = available_bytes()
    return free - reserve_bytes(free)


def worker_count(pending, setting, free):
    """Largest admissible group of pending observations."""
    if len(pending) <= 1:
        return 1
    cap = cpu_capacity() if setting == "auto" else setting
    remaining = free - reserve_bytes(free)
    count = 0
    for size in sorted(map(estimate_bytes, pending)):
        if count >= cap or size > remaining:
            break
        remaining -= size
        count += 1
    return max(1, count)


def dispatch(events, workers, make_task, work, commit, *, defer=None, isolated=False):
    """Return stage telemetry. Completed results are committed by the caller."""
    pending = sorted(events, key=estimate_bytes, reverse=True)
    memory_files = _cgroups.memory_files()
    initial_free = available_bytes(memory_files)
    initial_budget = initial_free - reserve_bytes(initial_free)
    workers = worker_count(pending, workers, initial_free)
    active = {}
    reserved = 0
    peak = 0
    smallest_available = initial_free
    idle_start = None
    pool = None
    warm = []
    if os.name == "nt" and (isolated or workers > 1):
        warm = [IsolatedWorker() for _ in range(workers)]
    idle_workers = warm.copy()
    try:
        while pending or active:
            free = available_bytes(memory_files)
            reserve = reserve_bytes(free)
            smallest_available = min(smallest_available, free)
            # Reserve concurrent estimates even before children allocate their arrays.
            if not active:
                initial_budget = free - reserve
            budget = min(free - reserve, initial_budget - reserved)
            if pending and len(active) < workers:
                index = next(
                    (
                        i
                        for i, event in enumerate(pending)
                        if estimate_bytes(event) <= budget
                    ),
                    None,
                )
                if index is not None:
                    event = pending.pop(index)
                    task = make_task(event)
                    idle_start = None
                    child = idle_workers.pop() if warm else None
                    if workers == 1:
                        peak = 1
                        result = work(task, run=child.run) if child else work(task)
                        commit(event, task, result)
                        if child:
                            idle_workers.append(child)
                    else:
                        if pool is None:
                            # The bounded worker already supervises a child process per event.
                            pool = (
                                ThreadPoolExecutor(max_workers=workers)
                                if isolated or warm else ProcessPoolExecutor(
                                    max_workers=workers,
                                    initializer=configure_worker,
                                    mp_context=multiprocessing.get_context("spawn"),
                                )
                            )
                        if child and not isolated:
                            # A thread supervises each Windows child, without the
                            # platform's 61-process ProcessPoolExecutor limit.
                            future = pool.submit(child.run, work, (task,), scratch=None, timeout=None)
                        elif isolated:
                            options = {"run": child.run} if child else {}
                            future = pool.submit(work, task, **options)
                        else:
                            with _spawn_environment():
                                future = pool.submit(work, task)
                        reserved += estimate_bytes(event)
                        active[future] = (event, task, child)
                        peak = max(peak, len(active))
                    continue
            if active:
                done, _ = wait(active, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in done:
                    event, task, child = active.pop(future)
                    reserved -= estimate_bytes(event)
                    commit(event, task, future.result())
                    if child:
                        idle_workers.append(child)
                continue
            if pool is not None:
                # Idle imported workers can prevent even the smallest remaining event from fitting.
                pool.shutdown(wait=True)
                pool = None
                for child in warm:
                    child.close()
                continue
            if warm and warm[0].close():
                continue
            idle_start = idle_start if idle_start is not None else time.monotonic()
            if time.monotonic() - idle_start >= MEMORY_WAIT_SECONDS:
                need = (reserve + min(estimate_bytes(e) for e in pending)) / MIB
                if defer is not None:
                    for event in pending:
                        defer(
                            event, (reserve + estimate_bytes(event)) / MIB, free / MIB
                        )
                    pending.clear()
                    continue
                raise RuntimeError(
                    f"Memory budget requires at least {need:.0f} MiB available; "
                    f"currently {free / MIB:.0f} MiB. Resume this output when memory is available."
                )
            time.sleep(1)
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        for child in warm:
            child.close()
    return {"worker_limit": workers, "peak_active": peak, "minimum_available_mib": smallest_available / MIB}
