"""Time accounting for Ising transfer traces and full field counts."""

import pytest

from profile_ising import device_times, transfer_hours


def test_concurrent_streams():
    def kernel(name, start, duration, pid=1):
        return {
            "name": name,
            "ts": start,
            "dur": duration,
            "pid": pid,
            "tid": 3,
            "ph": "X",
        }

    events = [
        {"name": "process_name", "pid": 1, "args": {"name": "/device:GPU:0"}},
        kernel("host", 0, 100, pid=2),
        kernel("geqrf", 0, 7),
        kernel("orgqr", 6, 4),
        kernel("solve", 12, 6),
    ]
    assert device_times(events, 2, 16) == (12, 8, None, None)
    events.extend(
        [
            {"name": "thread_name", "pid": 1, "tid": 3, "args": {"name": "Stream #3"}},
            {**kernel("XLA summary", 0, 20), "tid": 4},
            kernel("cuLaunchKernel", 9, 3, pid=2),
            kernel("cudaStreamSynchronize", 13, 8, pid=2),
        ]
    )
    assert device_times(events, 2, 20) == (14, 8, 2, 2)
    hlo = {"hlo_module": "jit_strip"}
    events.extend(
        [
            {**kernel("geqrf.6", 2, 3, pid=2), "args": hlo},
            {**kernel("householder_product.2", 5, 4, pid=2), "args": hlo},
            {**kernel("end: geqrf.6", 9, 3, pid=2), "args": hlo},
        ]
    )
    assert device_times(events, 2, 16, cpu=True) == (7, 7, None, None)


def test_published_width_128_cost():
    fields = {4: 44, 1: 31}
    hours = transfer_hours({4: 43.13, 1: 10.79}, fields)
    assert hours == pytest.approx(216, abs=1)
