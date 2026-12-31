import runpy
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest


CLIENT = Path(__file__).resolve().parents[1] / "runtime/triton_gpu/client"


@pytest.mark.parametrize("num_rows", [382, 400])
def test_split_dps_schedules_each_row_once(monkeypatch, num_rows):
    for name in (
        "pydub",
        "tritonclient",
        "tritonclient.grpc",
        "tritonclient.grpc.aio",
        "tritonclient.utils",
        "icefall.utils",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    client = runpy.run_path(str(CLIENT / "decode_manifest_triton_wo_cuts.py"))
    rows = list(range(num_rows))
    num_tasks = 50
    groups = client["split_dps"](rows, num_tasks)

    assert len(groups) == num_tasks
    assert sorted(row for group in groups for row in group) == rows
    sizes = [len(group) for group in groups]
    assert max(sizes) - min(sizes) <= 1
