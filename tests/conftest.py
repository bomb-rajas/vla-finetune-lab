"""Shared fixtures."""
import pytest

from stubs import StubDataset, StubPolicy


@pytest.fixture
def stub_builder(tmp_path):
    def build(cfg):
        return StubPolicy(cfg.horizon), StubDataset(64, cfg.horizon, 0), StubDataset(16, cfg.horizon, 1)
    return build
