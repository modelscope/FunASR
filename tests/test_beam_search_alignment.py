import unittest

import numpy as np
import torch

from funasr.models.ctc.ctc import CTC
from funasr.models.e_paraformer.search import BeamSearchPara as EParaformerBeamSearch
from funasr.models.scama.beam_search import (
    BeamSearchScama as ScamaBeamSearch,
    BeamSearchScamaStreaming as ScamaStreamingBeamSearch,
)
from funasr.models.transformer.scorers.ctc import CTCPrefixScorer
from funasr.models.transformer.scorers.scorer_interface import ScorerInterface
from funasr.models.transformer.search import BeamSearch as TransformerBeamSearch
from funasr.models.uniasr.beam_search import BeamSearchScama as UniasrBeamSearch


class _StaticFullScorer(ScorerInterface):
    def __init__(self, scores: torch.Tensor):
        self.scores = scores

    def init_state(self, x: torch.Tensor):
        return None

    def score(self, y: torch.Tensor, state, x: torch.Tensor):
        return self.scores.clone(), state


def _make_beam_search(cls, scorers, weights, pre_beam_score_key="full"):
    return cls(
        scorers=scorers,
        weights=weights,
        beam_size=2,
        vocab_size=16,
        sos=1,
        eos=2,
        pre_beam_score_key=pre_beam_score_key,
    )


BEAM_SEARCH_CLASSES = (
    TransformerBeamSearch,
    EParaformerBeamSearch,
    ScamaBeamSearch,
    ScamaStreamingBeamSearch,
    UniasrBeamSearch,
)


class TestBeamSearchAlignment(unittest.TestCase):
    def test_tied_pre_beam_tokens_stay_aligned(self):
        ids = torch.tensor([8, 4, 11])
        for cls in BEAM_SEARCH_CLASSES:
            with self.subTest(cls=f"{cls.__module__}.{cls.__name__}"):
                ctc = CTCPrefixScorer(CTC(16, 16, extra_linear=False), eos=2)
                search = _make_beam_search(cls, {"ctc": ctc}, {"ctc": 0.5})
                scores = torch.full((16,), -80.0)
                scores[8] = 0.0
                scores[4] = 0.0
                scores[11] = -5.0
                original = scores.clone()

                tokens, local = search.beam(scores, ids)

                self.assertEqual(ids[local].tolist(), tokens.tolist())
                self.assertEqual({t.item() for t in tokens}, {4, 8})
                torch.testing.assert_close(scores, original)

    def test_pruned_tokens_and_full_vocab(self):
        for cls in BEAM_SEARCH_CLASSES:
            with self.subTest(cls=f"{cls.__module__}.{cls.__name__}"):
                ctc = CTCPrefixScorer(CTC(16, 16, extra_linear=False), eos=2)
                search = _make_beam_search(cls, {"ctc": ctc}, {"ctc": 0.5})

                tokens, local = search.beam(torch.arange(16).float(), torch.tensor([8, 4, 11]))
                self.assertEqual(tokens.tolist(), [11, 8])
                self.assertEqual(local.tolist(), [2, 0])

                full_tokens, full_local = search.beam(torch.arange(16).float(), torch.arange(16))
                self.assertEqual(full_tokens.tolist(), [15, 14])
                torch.testing.assert_close(full_tokens, full_local)

    def test_transformer_tied_tokens_keep_their_ctc_scores_and_states(self):
        candidates = torch.tensor([4, 8, 11])
        for preferred in (4, 8):
            with self.subTest(preferred=preferred):
                ctc = CTCPrefixScorer(CTC(16, 16, extra_linear=False), eos=2)
                dummy = _StaticFullScorer(torch.zeros(16))
                search = _make_beam_search(
                    TransformerBeamSearch,
                    {"decoder": dummy, "ctc": ctc},
                    {"decoder": 1.0, "ctc": 0.5},
                    pre_beam_score_key="decoder",
                )
                frames = torch.zeros(6, 16)
                frames[:, preferred] = 1.0
                hyp = search.init_hyp(frames)[0]
                scores, states = search.score_partial(hyp, candidates, frames)
                dec_scores = torch.full((16,), -80.0)
                dec_scores[candidates] = -0.5 * scores["ctc"]
                dec_scores[11] -= 5.0
                dummy.scores = dec_scores

                result = search.search([hyp], frames)

                self.assertEqual({h.yseq[-1].item() for h in result}, {4, 8})
                for h in result:
                    index = candidates.tolist().index(h.yseq[-1].item())
                    expected = ctc.select_state(states["ctc"], index)
                    torch.testing.assert_close(h.scores["ctc"], scores["ctc"][index])
                    self.assertEqual(h.states["ctc"][0], expected[0])
                    np.testing.assert_array_equal(h.states["ctc"][1], expected[1])
