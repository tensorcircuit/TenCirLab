"""
Profile the Gaussian Ising transfer on resident float64 couplings.

Run python scripts/profile_ising.py [--trace NEW_DIRECTORY] on one device.
The trace records an extra synchronized batch per case, outside the timings.
"""

import argparse
import gzip
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.ising import ising_boundary_correlation, sample_ising_spins, stripe_edges


def transfer_hours(rates, fields, records=200_000):
    """Extrapolate transfer time by QR interval, including every field."""
    return sum(count * records / rates[w] for w, count in fields.items()) / 3600


def covered(intervals):
    """Union length in microseconds, accounting for concurrent streams."""
    end = total = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def device_times(events, start, stop, *, cpu=False):
    """Device and QR-labelled intervals in microseconds for a synchronized call."""
    devices = {
        e["pid"]
        for e in events
        if e.get("name") == "process_name" and "gpu" in e["args"]["name"].lower()
    }
    all_work, qr = [], []
    for event in events:
        if event.get("ph") != "X":
            continue
        if cpu:
            if event.get("args", {}).get("hlo_module") != "jit_strip":
                continue
            if event["name"].startswith("end:"):
                continue
        elif event.get("pid") not in devices:
            continue
        t = event["ts"]
        interval = max(t, start), min(t + event["dur"], stop)
        if interval[0] >= interval[1]:
            continue
        all_work.append(interval)
        label = (event["name"] + str(event.get("args", {}))).lower()
        tags = ("ising_qr", "geqrf", "orgqr", "ungqr", "householder_product")
        if any(tag in label for tag in tags):
            qr.append(interval)
    return covered(all_work), covered(qr)


def trace_batches(directory, jobs):
    """Record warmed calls only. Keep the raw XProf trace for kernel inspection."""
    with jax.profiler.trace(str(directory), create_perfetto_trace=True):
        for name, run, args in jobs:
            with jax.profiler.TraceAnnotation(name):
                run(*args).block_until_ready()

    (path,) = directory.rglob("perfetto_trace.json.gz")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    cpu = jax.default_backend() == "cpu"
    names = {name for name, _, _ in jobs}
    for event in events:
        if event.get("name") in names and event.get("ph") == "X":
            t, duration = event["ts"], event["dur"]
            busy, qr = device_times(events, t, t + duration, cpu=cpu)
            print(event["name"], f"trace {duration:g} us")
            if not cpu:
                print("GPU coverage", f"{busy:g} us" if busy else "unavailable")
            share = f"{100 * qr / duration:.2f}%" if qr else "unavailable"
            print("QR-labelled share", share)


def couplings(size, count):
    """Prepare paired binary-channel inputs outside the measured transfer."""
    beta = np.arcsinh(1.0) / 2
    with jax.default_device(jax.devices("cpu")[0]):
        h, v = stripe_edges(size)
        edges = jnp.concatenate([h.reshape(-1, 2), v.reshape(-1, 2)])
        spins = sample_ising_spins(
            jax.random.key(size),
            beta,
            edges,
            nodes=size * (size - 1) + 2,
            chains=count,
            draws=1,
            burn=40,
            thin=4,
        )[0]
        rng = np.random.default_rng(size)
        pairs = []
        for bonds in (h, v):
            signs = np.asarray(spins[:, bonds]).prod(axis=-1)
            pairs.append((signs, rng.random(signs.shape)))

    def inputs(batch, gamma):
        def posterior(signs, uniform):
            factor = np.where(uniform[:batch] < (1 - gamma) / 2, -1, 1)
            return jax.device_put(beta + np.arctanh(gamma) * signs[:batch] * factor)

        return tuple(posterior(*pair) for pair in pairs)

    return inputs


def profile(size, batches, fields):
    inputs = couplings(size, max(batches))
    jobs = []

    def strip(h, v, w):
        return ising_boundary_correlation(h, v, window=w)

    run = jax.jit(jax.vmap(strip, in_axes=(0, 0, None)))
    for batch in batches:
        rates = {}
        for window, gamma in ((4, 0.598), (1, 0.82)):
            name = f"strip_d{size}_b{batch}_w{window}"
            args = (*inputs(batch, gamma), jax.device_put(window))
            run(*args).block_until_ready()
            elapsed = []
            for _ in range(2):
                start = perf_counter()
                output = run(*args).block_until_ready()
                elapsed.append(perf_counter() - start)
            rates[window] = batch / median(elapsed)
            print(name, rates[window], "records/s", (size - 2) // window, "QRs/record")
            print("max |correlation|", float(jnp.max(jnp.abs(output))))
            jobs.append((name, run, args))
        print(size, batch, transfer_hours(rates, fields), "Fig. 2 transfer hours")
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path)
    args = parser.parse_args()
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        print(jax.__version__, jax.devices()[0].device_kind)
        jobs = profile(64, (16, 64), {4: 43, 1: 32})
        jobs += profile(128, (8, 32), {4: 44, 1: 31})
        if args.trace:
            trace_batches(args.trace, jobs)


if __name__ == "__main__":
    main()
