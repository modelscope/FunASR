import os
import threading

from packaging import version

from funasr import __version__


_checked_pid = None
_check_lock = threading.Lock()
_OFFLINE_FLAGS = (
    "FUNASR_MODELSCOPE_LOCAL_ONLY",
    "MODELSCOPE_OFFLINE",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
)


def _claim_startup_check():
    """Claim one attempt per process, even if PyPI is unavailable."""
    global _checked_pid
    pid = os.getpid()
    # Avoid waiting for another constructor or a lock inherited across fork.
    if not _check_lock.acquire(blocking=False):
        return False
    try:
        if _checked_pid == pid:
            return False
        _checked_pid = pid
        return True
    finally:
        _check_lock.release()


def get_pypi_version(package_name):
    """Read the published version with a local connect and read timeout."""
    import requests

    url = f"https://pypi.org/pypi/{package_name}/json"
    response = requests.get(url, timeout=1)
    if response.status_code == 200:
        data = response.json()
        return version.parse(data["info"]["version"])
    raise RuntimeError("Failed to retrieve version information from PyPI.")


def check_for_update(disable=False, *, once=False):
    """Report available updates. Only automatic startup checks use once=True."""
    current_version = version.parse(__version__)
    print(f"funasr version: {current_version}.")
    if disable or any(
        os.environ.get(flag, "").strip().lower() in {"1", "true", "yes", "on"}
        for flag in _OFFLINE_FLAGS
    ):
        return
    if once and not _claim_startup_check():
        return

    print("Checking for FunASR updates. Set disable_update=True in AutoModel to skip this check.")
    pypi_version = get_pypi_version("funasr")

    if current_version < pypi_version:
        print(f"New version is available: {pypi_version}.")
        print('Please use the command "pip install -U funasr" to upgrade.')
    else:
        print(f"You are using the latest version of funasr-{current_version}")
