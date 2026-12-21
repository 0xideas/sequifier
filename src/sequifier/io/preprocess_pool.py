"""Spawn preprocessing workers without oversubscribing native thread pools."""

import multiprocessing
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack, contextmanager
from threading import Lock

import torch

_THREAD_LIMITS = {
    "POLARS_MAX_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
_SPAWN_LOCK = Lock()


@contextmanager
def _spawn_environment():
    # Children must inherit the limits before they import Polars or Torch.
    with _SPAWN_LOCK:
        previous = {name: os.environ.get(name) for name in _THREAD_LIMITS}
        os.environ.update(_THREAD_LIMITS)
        try:
            yield
        finally:
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def _initialize_worker(initializer=None, args=()):
    torch.set_num_threads(1)
    if initializer is not None:
        initializer(*args)


def create_preprocess_pool(processes):
    with _spawn_environment():
        return multiprocessing.get_context("spawn").Pool(
            processes, initializer=_initialize_worker
        )


def ordered_worker_results(processes, function, jobs, *, initializer=None, args=()):
    """Bound outstanding work and propagate a worker exit to the coordinator."""
    with _executor(processes, initializer, args) as pool:
        yield from _ordered_results([pool], processes, function, jobs)


def ordered_slot_results(initializer, slot_args, function, jobs, *, job_index=None):
    """Pin each slot to its own initialized process and assign jobs round-robin."""
    with ExitStack() as stack:
        pools = [
            stack.enter_context(_executor(1, initializer, args)) for args in slot_args
        ]
        yield from _ordered_results(pools, len(pools), function, jobs, job_index)


@contextmanager
def _executor(processes, initializer, args):
    pool = ProcessPoolExecutor(
        processes,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_initialize_worker,
        initargs=(initializer, args),
    )
    try:
        yield pool
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def _ordered_results(pools, processes, function, jobs, job_index=None):
    pending = deque()
    for index, job in enumerate(jobs):
        slot = (job_index(job) if job_index else index) % len(pools)
        # ProcessPoolExecutor starts children lazily in submit().
        with _spawn_environment():
            pending.append(pools[slot].submit(function, job))
        if len(pending) == 2 * processes:
            yield pending.popleft().result()
    for result in pending:
        yield result.result()
