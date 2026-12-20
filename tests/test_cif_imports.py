"""Exercise the CIF dependencies of keyword spotting without TorchScript."""

import subprocess
import sys
from pathlib import Path


def test_cif_and_keyword_spotting_without_jit_script():
    # Use a fresh process so imports cannot reuse already scripted predictors.
    code = """
import torch

if hasattr(torch.jit, "script"):
    del torch.jit.script

from funasr.models.fsmn_kws.model import FsmnKWS
from funasr.models.paraformer import cif_predictor as cif
from funasr.models.bicif_paraformer import cif_predictor as bicif

hidden = torch.tensor([[[1.0], [3.0]], [[5.0], [7.0]]])
alphas = torch.tensor([[0.5, 0.5], [0.0, 0.0]])
expected = torch.tensor([[[2.0]], [[0.0]]])
for integrate in (cif.cif_export, cif.cif_v1_export, bicif.cif_export):
    frames, fires = integrate(hidden, alphas, 1.0)
    torch.testing.assert_close(frames, expected)
    torch.testing.assert_close(fires, alphas.cumsum(1))
torch.testing.assert_close(bicif.cif_wo_hidden_export(alphas, 1.0), alphas.cumsum(1))
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parents[1]
    )
