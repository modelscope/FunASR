"""Exercise AutoModel startup without downloading models or contacting PyPI."""

import socket
from threading import Event, Thread
from unittest.mock import Mock

import pytest
import requests

from funasr import AutoModel
from funasr.utils import version_checker


OFFLINE_FLAGS = (
    "FUNASR_MODELSCOPE_LOCAL_ONLY",
    "MODELSCOPE_OFFLINE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)


@pytest.fixture
def get(monkeypatch):
    for flag in OFFLINE_FLAGS:
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setattr(version_checker, "_checked_pid", None, raising=False)
    monkeypatch.setattr(AutoModel, "build_model", staticmethod(lambda **kw: (None, kw)))
    get = Mock()
    get.return_value.status_code = 200
    get.return_value.json.return_value = {"info": {"version": "999.0"}}
    monkeypatch.setattr(requests, "get", get)
    return get


def test_startup_checks_once_with_request_timeout(get, capsys):
    default = socket.getdefaulttimeout()
    AutoModel(model="first")
    AutoModel(model="second")
    assert socket.getdefaulttimeout() == default
    get.assert_called_once()
    assert get.call_args.args == ("https://pypi.org/pypi/funasr/json",)
    assert 0 < get.call_args.kwargs["timeout"] <= 2
    assert capsys.readouterr().out.count("New version is available: 999.0") == 1

    version_checker.check_for_update()
    assert get.call_count == 2


@pytest.mark.parametrize("flag", OFFLINE_FLAGS)
def test_skip_does_not_consume_first_online_check(get, monkeypatch, flag):
    AutoModel(model="local", disable_update=True)
    monkeypatch.setenv(flag, "1")
    AutoModel(model="offline")
    get.assert_not_called()
    monkeypatch.setenv(flag, "0")
    AutoModel(model="online")
    get.assert_called_once()


def test_failure_is_not_retried_and_model_errors_propagate(get, monkeypatch):
    get.side_effect = requests.Timeout("slow connection")
    AutoModel(model="first")
    failure = ValueError("invalid model config")
    monkeypatch.setattr(AutoModel, "build_model", Mock(side_effect=failure))
    with pytest.raises(ValueError) as error:
        AutoModel(model="second")
    assert error.value is failure
    get.assert_called_once()


def test_interrupt_during_version_check_propagates(get):
    get.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        AutoModel(model="local")


def test_overlapping_startup_does_not_wait_for_or_repeat_request(get):
    started, release = Event(), Event()

    def slow(*args, **kwargs):
        started.set()
        release.wait(5)
        return get.return_value

    get.side_effect = slow
    worker = Thread(target=AutoModel, kwargs={"model": "first"})
    worker.start()
    try:
        assert started.wait(5)
        AutoModel(model="second")
        assert worker.is_alive()
        get.assert_called_once()
    finally:
        release.set()
        worker.join(5)
