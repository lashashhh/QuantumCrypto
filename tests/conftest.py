"""Shared pytest configuration.

Hypothesis runs derandomised by default so the suite is reproducible; set
``HYPOTHESIS_PROFILE=explore`` to search with fresh random examples.
"""

import os

import numpy as np
import pytest
from hypothesis import settings

from qcrypto.common.rng import make_rng

settings.register_profile("default", derandomize=True, deadline=None, max_examples=200)
settings.register_profile("explore", deadline=None, max_examples=2000)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "default"))

TEST_SEED = 20261218


@pytest.fixture
def rng() -> np.random.Generator:
    """A fresh, fixed-seed generator for each test."""
    return make_rng(TEST_SEED)
