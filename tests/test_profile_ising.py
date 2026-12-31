"""Time accounting for Ising transfer traces and full field counts."""

import gzip
import json

import pytest

from profile_ising import Timings, device_times, report_trace, transfer_hours


def test_concurrent_streams(tmp_path, capsys):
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
        {**kernel("orgqr", 6, 4), "tid": 5},
        kernel("solve", 12, 6),
    ]
    # GPU process metadata alone cannot distinguish stream work from summaries.
    assert device_times(events, 2, 16) == Timings(0, 0, 0, None, None, 0, 0)
    events.extend(
        [
            {"name": "thread_name", "pid": 1, "tid": 3, "args": {"name": "Stream #3"}},
            {"name": "thread_name", "pid": 1, "tid": 5, "args": {"name": "Stream #5"}},
            {**kernel("XLA summary", 0, 20), "tid": 4},
            kernel("cuLaunchKernel", 9, 3, pid=2),
            kernel("cudaStreamSynchronize", 13, 8, pid=2),
        ]
    )
    assert device_times(events, 2, 20) == Timings(14, 8, 5, 2, 2, 0, 1)
    hlo = {"hlo_module": "jit_strip"}
    events.extend(
        [
            {**kernel("geqrf.6", 2, 3, pid=2), "args": hlo},
            {**kernel("householder_product.2", 5, 4, pid=2), "args": hlo},
            {**kernel("end: geqrf.6", 9, 3, pid=2), "args": hlo},
        ]
    )
    assert device_times(events, 2, 16, cpu=True) == Timings(7, 7, 3, None, None, 0, 0)

    trace = tmp_path / "strip.trace.json.gz"
    events.append(
        {**kernel("strip_d64_b16_w4", 2, 18, pid=2), "args": {"backend": "gpu"}}
    )
    with gzip.open(trace, "wt", encoding="utf-8") as stream:
        json.dump({"traceEvents": events}, stream)
    report_trace(trace)
    report = capsys.readouterr().out
    assert "GPU coverage 77.78%" in report
    assert "QR-labelled share 44.44%" in report


def test_xprof_named_launch_and_conditional_copy():
    def event(pid, name, start, duration, link, context=1, **args):
        return {
            "ph": "X",
            "pid": pid,
            "tid": 5,
            "name": name,
            "ts": start,
            "dur": duration,
            "args": dict(args, context_id=context, correlation_id=link),
        }

    events = [
        {"name": "process_name", "pid": 1, "args": {"name": "/device:GPU:0"}},
        {"name": "thread_name", "pid": 1, "tid": 5, "args": {"name": "Stream #5"}},
        event(2, "factor", 0, 2, 10),
        event(2, "factor", 2, 1, 10, context=2),
        event(2, "MemcpyD2H", 3, 1, 11),
        event(2, "cuStreamSynchronize", 4, 8, 12),
        event(1, "factor", 5, 5, 10, hlo_op="ising_qr/geqrf"),
        event(1, "MemcpyD2H", 10, 1, 11, hlo_op="conditional.0.clone"),
    ]
    assert device_times(events, 0, 12) == Timings(6, 5, 5, 2, 2, 1, 1)

    predicate = {
        "hlo_op": "conditional.0",
        "scope_range_id": "a",
        "memcpy_details": "size:4",
    }
    events.extend(
        [
            event(1, "MemcpyD2H", 6, 1, 14, **predicate),
            event(1, "MemcpyD2H", 7, 1, 15, **predicate),
            event(2, "cuStreamSynchronize", 5, 2, 16, scope_range_id="a"),
            event(2, "cuStreamSynchronize", 6, 2, 17, context=2, scope_range_id="a"),
            event(1, "void geqr2_batch_kernel<double>", 1, 2, 18),
            event(1, "void geqr2_batch_kernel<double>", 3, 4, 19),
            event(2, "void geqr2_batch_kernel<double>", 2, 8, 19),
        ]
    )
    times = device_times(events, 0, 12)
    assert (times.pairs, times.kernels, times.median_us) == (1, 2, 3)


def test_published_width_128_cost():
    hours = transfer_hours(128, {4: 43.13, 1: 10.79})
    assert hours["Fig. 2"] == pytest.approx((56.68, 159.61), abs=0.01)


def test_width_64_field_counts():
    # At one record per hour the estimated hours equal the archived record counts.
    hours = transfer_hours(64, {4: 1 / 3600, 1: 1 / 3600})
    assert hours["Fig. 2"] == pytest.approx((8_600_000, 6_400_000))
    assert hours["Fig. 3 focused"] == pytest.approx((2_500_000, 0))
    assert hours["Fig. 3 wide"] == pytest.approx((740_000, 150_000))
    assert hours["Nishimori"] == pytest.approx((100_000, 2_400_000))
