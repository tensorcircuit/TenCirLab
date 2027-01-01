"""Host archive for the many MPS cuts that alternating circuit sweeps revisit."""

import math
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from tempfile import mkstemp

import jax
import numpy as np

Sites = tuple[jax.Array, ...]


class _Spooled:
    # Arrays of one cut in a file that is removed with the last reference.
    def __init__(self, arrays, directory):
        self._dtype, self._shapes = arrays[0].dtype, [x.shape for x in arrays]
        descriptor, self._path = mkstemp(dir=directory, suffix=".cut")
        weakref.finalize(self, os.unlink, self._path)
        with open(descriptor, "wb") as file:
            for array in arrays:
                array.tofile(file)

    def __iter__(self):
        with open(self._path, "rb") as file:
            for shape in self._shapes:
                flat = np.fromfile(file, self._dtype, math.prod(shape))
                yield flat.reshape(shape)


class MPSArchive:
    """
    MPS cuts with their log norms, indexed like a list and kept on the host.

    Each cut is cast to the storage dtype on the device and copied by a
    background thread, so a sweep overlaps its transfers with the contractions.
    At most one cut waits to be written. By default the cuts stay in host
    memory. With a directory, each one is a file there, and the process holds
    only the cut being written and the site being read. A replaced cut is freed
    with its last reference.
    """

    def __init__(self, dtype=np.float32, directory: str | None = None, cuts=()):
        self._dtype, self._directory = np.dtype(dtype), directory
        self._cuts, self._ahead, self._last = list(cuts), {}, None
        self._writer, self._reader = ThreadPoolExecutor(1), ThreadPoolExecutor(1)

    def __len__(self):
        return len(self._cuts)

    def _write(self, sites, log_norm):
        host = jax.device_get(sites)
        if self._directory is not None:
            host = _Spooled(host, self._directory)
        return host, float(log_norm)

    def _storage(self, dtype):
        # Reduce a complex dtype to the complex counterpart of the storage type.
        if np.issubdtype(dtype, np.complexfloating) and not np.issubdtype(
            self._dtype, np.complexfloating
        ):
            return np.dtype(
                np.complex64 if self._dtype.itemsize <= 4 else np.complex128
            )
        return self._dtype

    def _cut(self, sites, log_norm):
        if self._last is not None:
            self._last.result()
        storage = self._storage(sites[0].dtype)
        reduced = [site.astype(storage) for site in sites]
        self._last = self._writer.submit(self._write, reduced, log_norm)
        return self._last, sites[0].dtype

    def append(self, sites: Sites, log_norm: jax.Array | float):
        """Add a cut after the last one."""
        self._cuts.append(self._cut(sites, log_norm))

    def __setitem__(self, index: int, cut: tuple[Sites, jax.Array | float]):
        self._cuts[index] = self._cut(*cut)

    @staticmethod
    def _read(cut):
        future, dtype = cut
        host, log_norm = future.result()
        return tuple(jax.device_put(x).astype(dtype) for x in host), log_norm

    def prefetch(self, index: int):
        """Start loading the cut that the sweep needs next."""
        if 0 <= index < len(self._cuts):
            self._ahead[index] = self._reader.submit(self._read, self._cuts[index])

    def __getitem__(self, index: int) -> tuple[Sites, float]:
        """Return a cut on the device in the dtype it was computed in."""
        ahead = self._ahead.pop(index, None)
        return self._read(self._cuts[index]) if ahead is None else ahead.result()

    def tail(self, start: int) -> "MPSArchive":
        """Archive that shares the stored cuts from index start onwards."""
        return MPSArchive(self._dtype, self._directory, self._cuts[start:])
