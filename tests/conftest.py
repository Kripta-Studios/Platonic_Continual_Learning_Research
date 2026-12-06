"""Keep study tests on CPU and reject outbound connections, including during collection."""

import socket

import pytest


def pytest_configure(config):
    config._offline_patch = patch = pytest.MonkeyPatch()
    patch.setenv("HF_HUB_OFFLINE", "1")
    patch.setenv("HF_HUB_DISABLE_TELEMETRY", "1")
    patch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    config._network_attempts = []

    def forbidden(*args, **kwargs):
        config._network_attempts.append(True)
        raise AssertionError("Network access attempted during offline tests")

    for name in ("connect", "connect_ex", "sendto"):
        patch.setattr(socket.socket, name, forbidden)
    patch.setattr(socket, "getaddrinfo", forbidden)


def pytest_sessionfinish(session, exitstatus):
    if session.config._network_attempts:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter):
    terminalreporter.write_line(
        f"Offline network attempts: {len(terminalreporter.config._network_attempts)}"
    )


def pytest_unconfigure(config):
    config._offline_patch.undo()
