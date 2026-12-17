"""Shared pytest configuration."""

from __future__ import annotations

import os

from hypothesis import settings

# CI replays a fixed example sequence so property tests cannot fail on a newly
# drawn input; local runs keep randomized exploration to find new edge cases.
settings.register_profile("ci", derandomize=True, deadline=None, print_blob=True)
settings.load_profile("ci" if os.environ.get("CI") else "default")
