"""test behaviour of nvidiasmi profiler using mock data"""

# pylint: disable=redefined-outer-name
from datetime import datetime

import pandas as pd
import pytest

from benchmark.profiler import NvidiaProfiler


@pytest.fixture
def mocked_nvidia_profiler():
    """Fixture for a mocked NvidiaProfiler"""
    prof = NvidiaProfiler()
    prof.data = [
        (0, datetime(2024, 6, 9, 4, 20, 0), 10.0, 1, "__init__"),
        (0, datetime(2024, 6, 9, 4, 20, 1), 10.0, 1, "first"),
        (0, datetime(2024, 6, 9, 4, 20, 2), 10.0, 1, "first"),
        (1, datetime(2024, 6, 9, 4, 20, 3), 10.0, 2, "second"),
        (1, datetime(2024, 6, 9, 4, 20, 4), 10.0, 2, "second"),
    ]
    return prof


def test_gpu_ids(mocked_nvidia_profiler):
    """Test get_profiled_gpus()"""
    gpus = mocked_nvidia_profiler.get_profiled_gpus()
    assert gpus == [0, 1]


def test_to_pandas(mocked_nvidia_profiler):
    """Test to_pandas()"""
    df = mocked_nvidia_profiler.to_pandas()
    print(df)
    assert isinstance(df, pd.DataFrame)
    assert sorted(df.columns) == sorted(
        ["gpu_id", "timestamp", "power", "memory", "record_step"],
    )
    assert df["record_step"].tolist() == [
        "__init__",
        "first",
        "first",
        "second",
        "second",
    ]
    assert df.shape[0] == 5
    assert df.shape[1] == 5


def test_total_energy(mocked_nvidia_profiler):
    """Test get_total_energy"""
    assert mocked_nvidia_profiler.get_total_energy() == 20.0
    assert mocked_nvidia_profiler.get_total_energy(gpu_ids=[0]) == 20.0
    assert mocked_nvidia_profiler.get_total_energy(gpu_ids=[1]) == 10.0
    assert mocked_nvidia_profiler.get_total_energy(record_steps=["first"]) == 20.0
    assert (
        mocked_nvidia_profiler.get_total_energy(
            gpu_ids=[0, 1],
            record_steps=["first", "second"],
        )
        == 40.0
    )
    assert mocked_nvidia_profiler.get_total_energy(
        gpu_ids=[0, 1],
        return_data=True,
    ) == [0.0, 20.0, 20.0]


def test_avg_memory(mocked_nvidia_profiler):
    """Test get_avg_memory_usage"""
    assert mocked_nvidia_profiler.get_avg_memory_usage() == 1
    assert mocked_nvidia_profiler.get_avg_memory_usage(gpu_id=0) == 1
    assert mocked_nvidia_profiler.get_avg_memory_usage(gpu_id=1) == 2


def test_total_time(mocked_nvidia_profiler):
    """Test get_total_time"""
    assert mocked_nvidia_profiler.get_total_time() == 4
