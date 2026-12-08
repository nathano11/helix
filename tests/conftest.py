"""Cross-test isolation: environment and cwd are restored after every test."""
from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _restore_process_context():
    env = dict(os.environ)
    cwd = os.getcwd()
    try:
        from qwen_learning import users as _users
        iterations = _users.PBKDF2_ITERATIONS
    except Exception:  # noqa: BLE001 - optional module availability
        _users = None
        iterations = None
    try:
        yield
    finally:
        try:
            os.chdir(cwd)
        except OSError:
            pass
        os.environ.clear()
        os.environ.update(env)
        if _users is not None and iterations is not None:
            _users.PBKDF2_ITERATIONS = iterations
