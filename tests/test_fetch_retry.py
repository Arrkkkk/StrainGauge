"""Network retries in the fetch layer, with the network call mocked (no network)."""

from __future__ import annotations

import importlib.util
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_r", ROOT / "scripts" / "phase5_fetch.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)

GWPY_TIMEOUT = ValueError(
    "No data found for H1 in [1256828928 .. 1256833024), last error: The read operation timed out"
)


class Flaky:
    """Fails ``n`` times with ``exc``, then returns ``value``; records each call's arguments."""

    def __init__(self, n, exc, value="data"):
        self.n, self.exc, self.value, self.calls = n, exc, value, []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if len(self.calls) <= self.n:
            raise self.exc
        return self.value


def test_succeeds_after_two_failures_with_the_logged_waits(caplog):
    f, slept = Flaky(2, GWPY_TIMEOUT), []
    with caplog.at_level("WARNING"):
        assert fetch.with_retry(f, "H1 block", sleep=slept.append) == "data"
    assert len(f.calls) == 3 and slept == [30, 60]
    assert "H1 block" in caplog.text and "attempt 2/6" in caplog.text


def test_raises_the_last_error_after_six_attempts():
    f, slept = Flaky(99, TimeoutError("The read operation timed out")), []
    with pytest.raises(TimeoutError):
        fetch.with_retry(f, "x", sleep=slept.append)
    assert len(f.calls) == 6 and slept == [30, 60, 120, 240, 300]


@pytest.mark.parametrize(
    "exc",
    [
        ValueError("No data found for H1 in [1 .. 2)"),  # no network cause: not retried
        TypeError("fetch_open_data() got an unexpected keyword argument 'timeout'"),
        KeyError("gps_start"),
        urllib.error.HTTPError("u", 404, "Not Found", {}, None),
    ],
)
def test_non_network_errors_are_not_retried(exc):
    f, slept = Flaky(99, exc), []
    with pytest.raises(type(exc)):
        fetch.with_retry(f, "x", sleep=slept.append)
    assert len(f.calls) == 1 and slept == []


@pytest.mark.parametrize(
    "exc",
    [
        urllib.error.HTTPError("u", 429, "Too Many Requests", {}, None),
        urllib.error.HTTPError("u", 503, "Service Unavailable", {}, None),
        urllib.error.URLError("connection refused"),
        ConnectionResetError("reset by peer"),
        RuntimeError("failed to get data from any source"),
        GWPY_TIMEOUT,
    ],
)
def test_network_errors_are_transient(exc):
    assert fetch.is_transient(exc)


def test_open_data_repeats_the_identical_request(monkeypatch):
    from gwpy.timeseries import TimeSeries

    f = Flaky(2, GWPY_TIMEOUT)
    monkeypatch.setattr(TimeSeries, "fetch_open_data", f)
    monkeypatch.setattr(fetch.time, "sleep", lambda s: None)
    monkeypatch.setattr(fetch, "RETRY_WAITS", (0, 0, 0, 0, 0))
    fetch.with_retry.__defaults__ = ((0, 0, 0, 0, 0), lambda s: None)
    try:
        assert fetch.open_data("H1", 1256828928, 1256833024) == "data"
    finally:
        fetch.with_retry.__defaults__ = (fetch.RETRY_WAITS, fetch.time.sleep)
    want = (("H1", 1256828928, 1256833024), {"sample_rate": 4096, "timeout": 120})
    assert f.calls == [want] * 3
