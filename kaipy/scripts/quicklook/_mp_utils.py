"""
Shared multiprocessing helpers for the quicklook video scripts (mixpic.py,
voltpic.py, ...), which all follow the same pattern: a
multiprocessing.Pool(maxtasksperchild=1) rendering one frame per task at
high -ncpus counts on shared HPC nodes.

Three failure modes motivated this module:
  - Too many workers for the *job's actual CPU allocation*: psutil.cpu_count()
    reports the whole physical node's core count, not what a scheduler
    (PBS, SLURM, ...) actually granted this job via a cgroup/cpuset -- on a
    shared or partially-allocated node those can differ hugely. Requesting
    more workers than the job's real CPU budget causes severe
    oversubscription (every worker's own numpy/BLAS calls, plus
    matplotlib/h5py overhead, fighting over far fewer real execution
    contexts than processes), which can make a run many times slower than
    fewer workers, not faster. `allocated_cpu_count` asks the OS directly
    what this process may run on instead of guessing from the node's specs.
  - Too many workers for the node's memory: the OS/cgroup OOM-killer
    SIGKILLs a worker, which multiprocessing.Pool does not always detect
    cleanly, and imap_unordered's iterator has no timeout -- so the whole
    run can hang forever waiting on that worker's never-arriving result,
    rather than failing loudly. `estimate_safe_ncpus` reduces how often
    this happens in the first place; `imap_unordered_with_timeout` turns
    it into a clear error instead of a silent hang if it happens anyway.
"""

import os

import h5py
import numpy as np
import psutil


def allocated_cpu_count():
    """
    Number of CPUs this process may actually run on, per the OS scheduler's
    affinity mask -- which reflects a batch scheduler's real allocation
    (e.g. PBS `select=1:ncpus=N`, enforced via a cgroup/cpuset) on whatever
    compute node the job happens to land on, unlike psutil.cpu_count()
    (which reports the whole physical node's core count regardless of what
    this job was actually granted, and can badly overcount on a shared or
    partially-allocated node).

    Falls back to the logical CPU count on platforms without
    os.sched_getaffinity (e.g. macOS), since there is no portable
    equivalent there.
    """
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return psutil.cpu_count(logical=True) or psutil.cpu_count(logical=False) or 1


def estimate_safe_ncpus_for_grid(requested_ncpus, n_elements, n_arrays=16,
                                  base_overhead_bytes=300 * 1024 ** 2,
                                  safety_factor=0.8):
    """
    Clamp `requested_ncpus` so that running that many worker processes
    concurrently is unlikely to exceed available system memory, given a
    known grid element count (e.g. from an already-open pipe's grid
    dimensions, rather than re-reading a file).

    Each worker is assumed to hold roughly `n_arrays` grid-sized arrays at
    once (one Step's worth of loaded grid/variables), plus a fixed
    per-process baseline overhead (Python/numpy/matplotlib/h5py) that
    typically dominates for the grid sizes these runs use.

    Args:
        requested_ncpus (int): The -ncpus value requested on the CLI.
        n_elements (int): Number of elements in one grid-sized array.
        n_arrays (int): Rough count of grid-sized arrays held per worker.
        base_overhead_bytes (int): Fixed per-process memory floor.
        safety_factor (float): Fraction of *available* memory to budget for
            all workers combined (leaves headroom for the main process,
            filesystem cache, other jobs on a shared node, etc.).

    Returns:
        int: `requested_ncpus`, or a smaller value if that would risk
        exceeding available memory (a warning is printed in that case).
    """
    try:
        available = psutil.virtual_memory().available
    except Exception:
        return requested_ncpus

    per_worker_bytes = base_overhead_bytes + n_arrays * n_elements * 8
    max_workers = max(1, int(safety_factor * available / per_worker_bytes))
    if requested_ncpus > max_workers:
        print(
            "Warning: -ncpus %d would need ~%.1f GB total (~%.2f GB/worker); only "
            "~%.1f GB available. Capping to %d thread(s)." % (
                requested_ncpus, requested_ncpus * per_worker_bytes / 1024 ** 3,
                per_worker_bytes / 1024 ** 3, available / 1024 ** 3, max_workers,
            )
        )
        return max_workers
    return requested_ncpus


def estimate_safe_ncpus(requested_ncpus, h5file, root_grid_key='X', **kwargs):
    """
    Like `estimate_safe_ncpus_for_grid`, but sizes the grid from a root-level
    dataset's shape in `h5file` (metadata only, not the data itself) instead
    of a caller-supplied element count. Falls back to `requested_ncpus`
    unchanged if the estimate can't be made (e.g. unreadable file).

    Args:
        requested_ncpus (int): The -ncpus value requested on the CLI.
        h5file (str): Path to a results file to size the grid from.
        root_grid_key (str): Name of a root-level dataset to read the grid
            shape from.
        **kwargs: Passed through to `estimate_safe_ncpus_for_grid`.
    """
    try:
        with h5py.File(h5file, 'r') as f:
            n_elements = int(np.prod(f[root_grid_key].shape))
    except Exception:
        return requested_ncpus
    return estimate_safe_ncpus_for_grid(requested_ncpus, n_elements, **kwargs)


def imap_unordered_with_timeout(pool, func, iterable, task_timeout=1200):
    """
    Like `pool.imap_unordered(func, iterable, chunksize=1)`, but raises
    `multiprocessing.TimeoutError` instead of hanging forever if any single
    task doesn't complete within `task_timeout` seconds -- e.g. because its
    worker was silently killed (OOM) partway through.

    Args:
        pool (multiprocessing.pool.Pool): An already-open pool.
        func: The function each task calls (as in imap_unordered).
        iterable: One argument tuple per task (as in imap_unordered).
        task_timeout (float): Seconds to wait for any one task's result
            before giving up. Should comfortably exceed how long a single
            frame ever legitimately takes to render.

    Yields:
        Each task's return value, as they complete (unordered).
    """
    results = pool.imap_unordered(func, iterable, chunksize=1)
    while True:
        try:
            yield results.next(timeout=task_timeout)
        except StopIteration:
            return
