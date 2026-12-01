"""Gradient recording mode; storage and execution remain in the common plan."""
from contextlib import contextmanager
from contextvars import ContextVar

_enabled = ContextVar('infernux_nn_grad_enabled', default=True)


def is_grad_enabled():
    return _enabled.get()


@contextmanager
def no_grad():
    token = _enabled.set(False)
    try:
        yield
    finally:
        _enabled.reset(token)


@contextmanager
def enable_grad():
    token = _enabled.set(True)
    try:
        yield
    finally:
        _enabled.reset(token)


@contextmanager
def set_grad_enabled(mode: bool):
    if not isinstance(mode, bool):
        raise TypeError("set_grad_enabled mode must be bool")
    token = _enabled.set(mode)
    try:
        yield
    finally:
        _enabled.reset(token)
