"""
Profile the Gaussian Ising transfer on resident float64 couplings.

Run python scripts/profile_ising.py [--trace NEW_DIRECTORY] on one device.
The trace records an extra synchronized batch per case, outside the timings.
Use --report TRACE.json.gz on a CPU host to summarize the saved XProf events.
"""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import tensorcircuit as tc

from tencirlab.ising import ising_boundary_correlation, sample_ising_spins, stripe_edges

# Fields in the archived grids after applying both QR guards, and records per field.
# Each row is (cut, fields at interval 4, fields at interval 1, records).
PUBLISHED = {
    64: (
        ("Fig. 2", 43, 32, 200_000),
        ("Fig. 3 focused", 50, 0, 50_000),
        ("Fig. 3 wide", 74, 15, 10_000),
        ("Nishimori", 2, 48, 50_000),
    ),
    128: (("Fig. 2", 44, 31, 200_000),),
}


def transfer_hours(size, rates):
    """Estimate transfer hours by cut and QR interval at this width."""
    return {
        cut: (n4 * records / rates[4] / 3600, n1 * records / rates[1] / 3600)
        for cut, n4, n1, records in PUBLISHED[size]
    }


def covered(intervals):
    """Union length in microseconds, accounting for concurrent streams."""
    end = total = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


class Timings(NamedTuple):
    """Stream and host interval unions in microseconds, followed by event counts."""

    busy: float
    qr: float
    geqrf: float
    launch: float | None
    sync: float | None
    predicates: int
    waits: int
    kernels: int = 0
    median_us: float | None = None
    pairs: int = 0


def correlation(event):
    args = event.get("args", {})
    return args.get("context_id"), args.get("correlation_id")


def scope(event):
    args = event.get("args", {})
    return args.get("context_id"), args.get("scope_range_id")


def device_times(events, start, stop, *, cpu=False):
    """Union times for device work, QR, exposed launch and synchronization (us)."""
    devices = {
        e["pid"]
        for e in events
        if e.get("name") == "process_name" and "gpu" in e["args"]["name"].lower()
    }
    streams = {
        (e["pid"], e["tid"])
        for e in events
        if e.get("name") == "thread_name"
        and e["pid"] in devices
        and e["args"]["name"].lower().startswith("stream")
    }
    all_work, qr, geqrf, host = [], [], [], []
    kernel_ids = set()
    predicates = 0
    durations = []
    copies, synchronizations = Counter(), Counter()
    for event in events:
        if event.get("ph") != "X":
            continue
        t = event["ts"]
        interval = max(t, start), min(t + event["dur"], stop)
        if interval[0] >= interval[1]:
            continue
        if cpu:
            if event.get("args", {}).get("hlo_module") != "jit_strip":
                continue
            if event["name"].startswith("end:"):
                continue
        elif event.get("pid") not in devices:
            host.append((event, interval))
            continue
        elif (event["pid"], event["tid"]) not in streams:
            continue
        elif event["name"].startswith("MemcpyD2H"):
            if event.get("args", {}).get("hlo_op", "").startswith("conditional"):
                predicates += 1
                details = event["args"].get("memcpy_details", "")
                if "size:4" in details.split() and None not in scope(event):
                    copies[scope(event)] += 1
        elif not event["name"].startswith(("Memcpy", "Memset")):
            if "geqr2_batch_kernel" in event["name"]:
                durations.append(event["dur"])
            key = correlation(event)
            if key[1] is not None:
                kernel_ids.add(key)
        all_work.append(interval)
        label = (event["name"] + str(event.get("args", {}))).lower()
        tags = ("ising_qr", "geqrf", "orgqr", "ungqr", "householder_product")
        if any(tag in label for tag in tags):
            qr.append(interval)
        if "geqrf" in label:
            geqrf.append(interval)

    # XProf often names a host launch after its kernel. Match after seeing all streams.
    launches, waits = [], []
    for event, interval in host:
        name = event["name"].lower()
        runtime = name.startswith(("cu", "hip"))
        if correlation(event) in kernel_ids or (runtime and "launch" in name):
            launches.append(interval)
        if runtime and "synchronize" in name:
            waits.append(interval)
            if event["name"] == "cuStreamSynchronize":
                synchronizations[scope(event)] += 1
    busy = covered(all_work)

    def exposed(calls):
        if not calls or not busy:
            return None
        return covered(all_work + calls) - busy

    return Timings(
        busy,
        covered(qr),
        covered(geqrf),
        exposed(launches),
        exposed(waits),
        predicates,
        len(waits),
        len(durations),
        median(durations) if durations else None,
        sum((copies & synchronizations).values()),
    )


def trace_batches(directory, jobs):
    """Record warmed calls only. Defer JSON analysis until the device is free."""
    backend = jax.default_backend()
    with jax.profiler.trace(str(directory)):
        for name, run, args in jobs:
            with jax.profiler.TraceAnnotation(name, backend=backend):
                run(*args).block_until_ready()

    (path,) = directory.rglob("*.trace.json.gz")
    print("Analyze the saved trace with --report", path)


def report_trace(path):
    """Summarize XProf or Perfetto events without initializing an accelerator."""
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        events = json.load(stream)["traceEvents"]
    for event in events:
        if event.get("ph") != "X" or not event["name"].startswith("strip_d"):
            continue
        t, duration = event["ts"], event["dur"]
        cpu = event.get("args", {}).get("backend") == "cpu"
        times = device_times(events, t, t + duration, cpu=cpu)
        print(event["name"], f"trace {duration:g} us")

        def share(us, total=duration):
            return f"{100 * us / total:.2f}%" if us is not None else "unavailable"

        if not cpu:
            print("GPU coverage", share(times.busy or None))
            print("conditional D2H copies", times.predicates, "host waits", times.waits)
            print("4-byte predicate/wait pairs", times.pairs)
            if times.kernels:
                print(
                    "geqr2_batch_kernel",
                    times.kernels,
                    f"median {times.median_us:g} us",
                )
            for label, us in (("launch", times.launch), ("synchronize", times.sync)):
                print(label, "outside recorded GPU work", share(us))
        print("QR-labelled share", share(times.qr or None))
        print("geqrf share", share(times.geqrf or None))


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


def profile(size, batches):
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
        for cut, (h4, h1) in transfer_hours(size, rates).items():
            print(
                size,
                batch,
                cut,
                f"{h4:.2f} + {h1:.2f} = {h4+h1:.2f} transfer hours (w4 + w1)",
            )
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trace", type=Path)
    mode.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.report:
        report_trace(args.report)
        return
    with tc.runtime_backend("jax"), tc.runtime_dtype("complex128"):
        print(jax.__version__, jax.devices()[0].device_kind)
        jobs = profile(64, (16, 64))
        jobs += profile(128, (8, 32))
        if args.trace:
            trace_batches(args.trace, jobs)


if __name__ == "__main__":
    main()
