"""BiCIF timestamp mass is reported before subtracting the firing threshold."""

import unittest

import torch

from funasr.models.bicif_paraformer.cif_predictor import (
    CifPredictorV3,
    cif_wo_hidden,
    cif_wo_hidden_export,
)
from funasr.utils import timestamp_tools


class TestBiCIFTimestamp(unittest.TestCase):
    def test_exact_crossing_carry_and_gradient(self):
        cases = (
            (0.5, [0.25, 0.50, 0.50, 0.75, 0.25, 0.50]),
            (1.0, [0.25, 0.50, 1.00, 0.75, 0.75, 1.00]),
        )
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            for threshold, expected in cases:
                with self.subTest(dtype=dtype, threshold=threshold):
                    storage = torch.zeros(2, 12, dtype=dtype)
                    storage[1, ::2] = torch.tensor([0.25, 0.25, 0.5, 0.75, 0.0, 0.25])
                    alphas = storage[:, ::2].requires_grad_(True)
                    for predict in (cif_wo_hidden, cif_wo_hidden_export, timestamp_tools.cif_wo_hidden):
                        with self.subTest(predict=predict):
                            peaks = predict(alphas, threshold)
                            # Only export starts with an accumulator in the input dtype.
                            output_dtype = torch.float32
                            if predict is cif_wo_hidden_export and dtype == torch.float64:
                                output_dtype = torch.float64
                            reference = torch.tensor([[0.0] * 6, expected], dtype=output_dtype)
                            torch.testing.assert_close(peaks, reference, rtol=0, atol=0)
                            (grad,) = torch.autograd.grad(peaks.sum(), alphas)
                            expected_grad = torch.tensor([6, 5, 4, 3, 2, 1], dtype=dtype)
                            torch.testing.assert_close(
                                grad, expected_grad.expand_as(alphas), rtol=0, atol=0
                            )

    def test_predictor_reports_peaks_at_both_resolutions(self):
        predictor = CifPredictorV3(4, 0, 0, upsample_times=2, upsample_type="cnn").eval()
        hidden = torch.zeros(2, 3, 4)
        mask = torch.tensor([[[True, True, True]], [[True, False, False]]])
        with torch.no_grad():
            predictor.cif_output2.weight.zero_()
            predictor.cif_output2.bias.zero_()  # sigmoid(0) gives exactly 0.5 per unmasked step.
            mass, peaks, up_mass, up_peaks = predictor.get_upsample_timestamp(hidden, mask)
        torch.testing.assert_close(mass, torch.tensor([[1.0] * 3, [1.0, 0.0, 0.0]]))
        torch.testing.assert_close(up_mass, torch.tensor([[0.5] * 6, [0.5, 0.5] + [0.0] * 4]))
        threshold = predictor.threshold - 1e-4
        self.assertEqual((peaks >= threshold).tolist(), [[True] * 3, [True, False, False]])
        self.assertEqual(
            (up_peaks >= threshold).tolist(),
            [[False, True] * 3, [False, True, False, False, False, False]],
        )
