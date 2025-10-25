"""tests for extended profiler behaviour"""

# pylint: disable=redefined-outer-name
import math

import pandas as pd
import pytest
import torch

from benchmark.profiler import TorchProfiler


@pytest.fixture(params=[(100, 10, 200)])
def mm_profiler(request):
    """Fixture for a activity running with the profiler
    params is list of tripels (n, p, m), the fixture will perform a profiled matrix multiplication with two matrices of shape (n, p) and (p, m)
    """
    n, p, m = request.param
    a = torch.rand((n, p))
    b = torch.rand((p, m))
    with TorchProfiler() as prof:
        torch.mm(a, b).detach()
    return prof, (n, p, m)


@pytest.fixture(params=[(100, 10, 200)])
def mm_profiler_record_contexts(request):
    """Fixture for a activity running with the profiler
    params is list of tripels (n, p, m), the fixture will perform a profiled matrix multiplication with two matrices of shape (n, p) and (p, m)
    """
    n, p, m = request.param
    a = torch.rand((n, p))
    b = torch.rand((p, m))
    with TorchProfiler() as prof:
        with prof.record_context("step_1"):
            torch.mm(a, b).detach()
        with prof.record_context("step_2"):
            torch.mm(a, b).detach()
        torch.mm(a, b).detach()
    return prof, (n, p, m)


@pytest.fixture(params=[(100, 10, 200, 10)])
def mm_profiler_with_steps(request):
    """Fixture for a activity running with the profiler
    params is list of tripels (n, p, m), the fixture will perform a profiled matrix multiplication with two matrices of shape (n, p) and (p, m)
    """
    n, p, m, no_of_steps = request.param
    a = torch.rand((n, p))
    b = torch.rand((p, m))
    with TorchProfiler() as prof:
        for i in range(no_of_steps):
            prof.record_step(f"step_{i}")
            torch.mm(a, b).detach()
    return prof, (n, p, m, no_of_steps)


@pytest.fixture(params=[(100, 10, 200)])
def mm_profiler_gpu(request):
    """Fixture for a activity running with the profiler profling a torch.mm operations with matrices on gpu
    params is list of triples (n, p, m), the fixture will perform a profiled matrix multiplication with two matrices of shape (n, p) and (p, m)
    """
    n, p, m = request.param
    a = torch.rand((n, p)).to("cuda")
    b = torch.rand((p, m)).to("cuda")
    with TorchProfiler() as prof:
        torch.mm(a, b).detach()
    return prof, (n, p, m)


def test_to_pandas(mm_profiler):
    """Tests profiler.to_pandas()"""
    prof, _ = mm_profiler
    df = prof.to_pandas()
    assert isinstance(df, pd.DataFrame)
    assert "name" in df.columns


def test_summary_flops(mm_profiler):
    """Tests profiler.summary() and the summed flops"""
    prof, (n, p, m) = mm_profiler
    df = prof.summary()
    assert isinstance(df, pd.DataFrame)
    assert df.at["aten::mm", "flops"] == 2 * p * n * m


def test_total_flops(mm_profiler):
    """Tests profiler.totals() and the summed flops"""
    prof, (n, p, m) = mm_profiler
    df = prof.totals()
    assert isinstance(df, pd.Series)
    assert df["flops"] == 2 * p * n * m


def test_get_total_flops(mm_profiler):
    """Tests profiler.get_total_flops() and the summed flops"""
    prof, (n, p, m) = mm_profiler
    total_flops = prof.get_total_flops()
    assert isinstance(total_flops, int)
    assert total_flops == 2 * p * n * m


def test_record_contexts(mm_profiler_record_contexts):
    """Tests the with profiler.record_context() context manager for record steps"""
    # pylint: disable=protected-access
    prof, _ = mm_profiler_record_contexts
    events_by_step = prof._get_profiler_events_by_record_step()
    assert isinstance(events_by_step, dict)
    assert "step_1" in events_by_step
    assert "step_2" in events_by_step
    assert "__other__" in events_by_step
    assert "__init__" in events_by_step


def test_get_events_by_step(mm_profiler_with_steps):
    """Tests profiler._get_profiler_events_by_record_step()"""
    # pylint: disable=protected-access
    prof, (_, _, _, no_of_steps) = mm_profiler_with_steps
    events_by_step = prof._get_profiler_events_by_record_step()
    assert isinstance(events_by_step, dict)
    assert len(events_by_step) == no_of_steps + 1


def test_get_flops_by_step(mm_profiler_with_steps):
    """Tests profiler.get_flops_by_step() and the split into categories"""
    prof, (p, n, m, no_of_steps) = mm_profiler_with_steps
    flops_by_step = prof.get_flops_by_step()
    assert isinstance(flops_by_step, pd.DataFrame)
    assert "flops" in flops_by_step.columns
    assert len(flops_by_step) == no_of_steps + 1
    assert no_of_steps * (2 * p * n * m) == flops_by_step["flops"].sum()
    assert (flops_by_step.iloc[1:]["flops"] == 2 * p * n * m).all()


def test_get_time_by_step(mm_profiler_with_steps):
    """Tests profiler.get_time_by_step() and the split into categories"""
    prof, (_, _, _, no_of_steps) = mm_profiler_with_steps
    time_by_step = prof.get_time_by_step()
    assert isinstance(time_by_step, pd.DataFrame)
    assert "cpu_time" in time_by_step.columns
    assert len(time_by_step) == no_of_steps + 1
    assert math.isclose(
        time_by_step["cpu_time"].sum(),
        prof.get_total_time(device="CPU"),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires cuda")
def test_total_time(mm_profiler_gpu):
    """Tests total time sum for device and CPU against the profiler implementation to check whether our event aggregations are correct"""

    def get_time_measurement_us(string):
        """Extracts the float measurement of time out of the string and converts it to us
        Args:
            string (str): the string to extract the time from, should have the format "some string: 0.123[/us/ms/s]"
        Returns:
            float: the measurement in us
        """
        measurement = float("".join(filter(lambda x: x.isdigit() or x == ".", string)))
        unit = "".join(filter(lambda x: x.isalpha(), string[-2:]))
        if unit == "ms":
            return measurement * 1000
        if unit == "s":
            return measurement * 1e6
        return measurement

    prof, _ = mm_profiler_gpu

    df = prof.to_pandas()
    df_totals = prof.totals()
    user_annotation_time = df[df["is_annotation"]]["self_cpu_time_total"].sum()
    # Get the total time of the last rows of the table, which are the total times of the profiler
    # The self total cpu time includes overhead of the profiler, so we need to subtract the time of the user annotations
    prof_total_device_time = get_time_measurement_us(
        prof.key_averages().table().split("\n")[-2],
    )
    prof_total_cpu_time = (
        get_time_measurement_us(prof.key_averages().table().split("\n")[-3])
        - user_annotation_time
    )

    assert math.isclose(
        prof_total_device_time,
        df_totals["self_device_time_total"],
        rel_tol=1e-3,
    )
    assert math.isclose(
        prof_total_cpu_time,
        df_totals["self_cpu_time_total"],
        rel_tol=1e-3,
    )
    assert math.isclose(
        prof_total_device_time,
        prof.get_total_time(device="CUDA"),
        rel_tol=1e-3,
    )
    assert math.isclose(
        prof_total_cpu_time,
        prof.get_total_time(device="CPU"),
        rel_tol=1e-3,
    )
