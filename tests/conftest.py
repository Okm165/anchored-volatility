"""Shared pytest configuration."""

from __future__ import annotations

import os
import random
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from hypothesis import settings

if TYPE_CHECKING:
    from collections.abc import Iterator

# CI replays a fixed example sequence so property tests cannot fail on a newly
# drawn input; local runs keep randomized exploration to find new edge cases.
settings.register_profile("ci", derandomize=True, deadline=None, print_blob=True)
settings.load_profile("ci" if os.environ.get("CI") else "default")


@pytest.fixture(autouse=True)
def _isolate_global_random_state() -> Iterator[None]:
    """Restore process-wide RNG and determinism flags mutated by training code."""
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    py_state = random.getstate()
    np_state = np.random.get_state()  # noqa: NPY002 - restoring the legacy global RNG
    torch_state = torch.get_rng_state()
    yield
    torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
    random.setstate(py_state)
    np.random.set_state(np_state)  # noqa: NPY002 - restoring the legacy global RNG
    torch.set_rng_state(torch_state)
