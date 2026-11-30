"""Shared pytest setup.

Tests marked ``@pytest.mark.cuda`` need a CUDA GPU. Without one they are skipped, and the run ends
with a warning naming how many were skipped, so a CPU-only run is not mistaken for a full one.
"""
import pytest
import torch

CUDA_SKIP_REASON = "needs a CUDA GPU (torch.cuda.is_available() is False)"


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: the test needs a CUDA GPU; skipped without one")


def pytest_collection_modifyitems(config, items):
    if torch.cuda.is_available():
        return
    skip = pytest.mark.skip(reason=CUDA_SKIP_REASON)
    for item in items:
        if item.get_closest_marker("cuda") is not None:
            item.add_marker(skip)


def pytest_terminal_summary(terminalreporter):
    skipped = [r for r in terminalreporter.stats.get("skipped", []) if CUDA_SKIP_REASON in str(r.longrepr)]
    if skipped:
        terminalreporter.write_line(
            f"WARNING: {len(skipped)} test(s) skipped because no CUDA GPU is available; "
            "run on a GPU node for the full suite:",
            yellow=True,
            bold=True,
        )
        for report in skipped:
            terminalreporter.write_line(f"  {report.nodeid}", yellow=True)
