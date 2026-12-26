import unittest

import numpy as np
import torch

from funasr.models.ctc.ctc import CTC
from funasr.models.paraformer.search import BeamSearchPara
from funasr.models.transformer.scorers.ctc import CTCPrefixScorer


class TestParaformerBeamSearch(unittest.TestCase):
    def setUp(self):
        self.ctc = CTCPrefixScorer(CTC(16, 16, extra_linear=False), eos=2)
        self.search = BeamSearchPara(
            scorers={"ctc": self.ctc},
            weights={"ctc": 0.5},
            beam_size=2,
            vocab_size=16,
            sos=1,
            eos=2,
            pre_beam_score_key="full",
        )

    def test_tied_tokens_keep_their_ctc_scores_and_states(self):
        candidates = torch.tensor([4, 8, 11])
        # Swap the pre-beam order without relying on a particular topk tie break.
        for preferred in (4, 8):
            with self.subTest(preferred=preferred):
                frames = torch.zeros(6, 16)
                frames[:, preferred] = 1.0
                hyp = self.search.init_hyp(frames)[0]
                scores, states = self.search.score_partial(hyp, candidates, frames)
                acoustic = torch.full((16,), -80.0)
                acoustic[candidates] = -0.5 * scores["ctc"]
                acoustic[11] -= 5.0

                result = self.search.search([hyp], frames, acoustic)

                self.assertEqual({h.yseq[-1].item() for h in result}, {4, 8})
                for h in result:
                    index = candidates.tolist().index(h.yseq[-1].item())
                    expected = self.ctc.select_state(states["ctc"], index)
                    torch.testing.assert_close(h.scores["ctc"], scores["ctc"][index])
                    self.assertEqual(h.states["ctc"][0], expected[0])
                    np.testing.assert_array_equal(h.states["ctc"][1], expected[1])

    def test_pruned_tokens_stay_excluded(self):
        scores = torch.arange(16).float()
        tokens, local = self.search.beam(scores, torch.tensor([8, 4, 11]))
        self.assertEqual(tokens.tolist(), [11, 8])
        self.assertEqual(local.tolist(), [2, 0])

    def test_full_vocabulary(self):
        tokens, local = self.search.beam(torch.arange(16).float(), torch.arange(16))
        self.assertEqual(tokens.tolist(), [15, 14])
        torch.testing.assert_close(tokens, local)
