"""Cross-test isolation: environment and cwd are restored after every test."""
from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _restore_process_context():
    env = dict(os.environ)
    cwd = os.getcwd()
    try:
        yield
    finally:
        try:
            os.chdir(cwd)
        except OSError:
            pass
        os.environ.clear()
        os.environ.update(env)
