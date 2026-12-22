"""
MPI between processes, OpenMP inside each one.

Every mode runs this same function: sequential is 1 process with 1 thread, MPI-only is P with 1,
OpenMP-only is 1 with T, hybrid is P with T.
"""

from dataclasses import fields
from typing import Optional

import numpy as np
from mpi4py import MPI

from .batch import Batch
from .kernel import classify


def _scatter(comm: MPI.Comm, batch: Optional[Batch]) -> Batch:
    parts = batch.split(comm.size) if comm.rank == 0 else None
    received = {}
    for name in (field.name for field in fields(Batch)):
        arrays = [getattr(part, name) for part in parts] if parts else None
        size, dtype = comm.scatter([(len(a), a.dtype.str) for a in arrays] if arrays else None)
        mine = np.empty(size, dtype=dtype)
        if arrays:
            sizes = [len(a) for a in arrays]
            comm.Scatterv([np.concatenate(arrays), sizes], mine)
        else:
            comm.Scatterv(None, mine)
        received[name] = mine
    return Batch(**received)


def classify_batch(comm: MPI.Comm, batch: Optional[Batch], threads: int) -> Optional[np.ndarray]:
    """Called by every process; process 0 passes the batch and gets the scores, in file order."""
    if comm.size == 1:
        return classify(batch, threads)
    scores = classify(_scatter(comm, batch), threads)
    sizes = comm.gather(scores.size)
    if comm.rank != 0:
        comm.Gatherv(scores, None)
        return None
    gathered = np.empty((sum(sizes) // scores.shape[1], scores.shape[1]))
    comm.Gatherv(scores, [gathered, sizes])
    return gathered
