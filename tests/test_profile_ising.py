"""Time accounting for Ising transfer traces and full field counts."""

import gzip
import json

import pytest

from profile_ising import device_times, report_trace, transfer_hours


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
    assert device_times(events, 2, 16) == (0, 0, None, None)
    events.extend(
        [
            {"name": "thread_name", "pid": 1, "tid": 3, "args": {"name": "Stream #3"}},
            {"name": "thread_name", "pid": 1, "tid": 5, "args": {"name": "Stream #5"}},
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
