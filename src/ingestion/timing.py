"""Per-request measurements, excluding document contents."""
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter

metrics = ContextVar("ingestion_timings", default=None)


@contextmanager
def stage(name):
    start = perf_counter()
    try:
        yield
    finally:
        values = metrics.get()
        if values is not None:
            values[name] = values.get(name, 0) + (perf_counter() - start) * 1000
