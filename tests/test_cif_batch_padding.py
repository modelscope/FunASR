"""An utterance gets the same tokens alone and padded inside a batch; no weights are needed."""

import pytest
import torch

from funasr.models.bicif_paraformer.cif_predictor import CifPredictorV3, CifPredictorV3Export
from funasr.models.paraformer.cif_predictor import (
    CifPredictor,
    CifPredictorV2,
    CifPredictorV2Export,
)
from funasr.models.paraformer.model import Paraformer

DIM = 16
LENGTHS = (9, 23, 4, 17)


def _v3(upsample_type="cnn"):
    return CifPredictorV3(
        DIM, 1, 1, tail_threshold=0.45, use_cif1_cnn=False, upsample_type=upsample_type
    )


PREDICTORS = {
    "v1": lambda: CifPredictor(DIM, 1, 1, tail_threshold=0.45),
    "v2": lambda: CifPredictorV2(DIM, 1, 1, tail_threshold=0.45),
    "v2_export": lambda: CifPredictorV2Export(CifPredictorV2(DIM, 1, 1, tail_threshold=0.45)),
    "v3": _v3,
    "v3_export": lambda: CifPredictorV3Export(_v3("cnn_blstm")),
}


def _batch():
    """Encoder output whose padded frames hold values, as real encoders leave them."""
    hidden = 3 * torch.randn(len(LENGTHS), max(LENGTHS), DIM)
    mask = torch.arange(max(LENGTHS))[None, None, :] < torch.tensor(LENGTHS)[:, None, None]
    return hidden, mask


@pytest.mark.parametrize("name", sorted(PREDICTORS))
@pytest.mark.parametrize("seed", range(4))
def test_padding_does_not_change_the_tokens(name, seed):
    torch.manual_seed(seed)
    predictor = PREDICTORS[name]().eval()
    hidden, mask = _batch()

    with torch.no_grad():
        embeds, token_num, alphas = predictor(hidden, mask=mask)[:3]
        for i, length in enumerate(LENGTHS):
            alone = predictor(hidden[i : i + 1, :length], mask=mask[i : i + 1, :, :length])
            tokens = int(alone[1][0])
            assert int(token_num[i]) == tokens
            torch.testing.assert_close(alphas[i, : length + 1], alone[2][0], atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(
                embeds[i, :tokens], alone[0][0, :tokens], atol=1e-4, rtol=1e-3
            )


def test_paraformer_predicts_the_same_tokens_alone_and_in_a_batch():
    torch.manual_seed(0)
    model = Paraformer(
        input_size=20,
        vocab_size=30,
        encoder="SANMEncoder",
        encoder_conf={"output_size": 32, "attention_heads": 2, "linear_units": 32,
                      "num_blocks": 2, "input_layer": "pe",
                      "pos_enc_class": "SinusoidalPositionEncoder",
                      "selfattention_layer_type": "sanm"},
        decoder="ParaformerSANMDecoder",
        decoder_conf={"attention_heads": 2, "linear_units": 32, "num_blocks": 2,
                      "att_layer_num": 1},
        predictor="CifPredictorV2",
        predictor_conf={"idim": 32, "l_order": 1, "r_order": 1, "tail_threshold": 0.45},
        ctc_weight=0.0,
    ).eval()
    speech = [torch.randn(length, 20) for length in LENGTHS]

    def decode(batch):
        lengths = torch.tensor([len(item) for item in batch])
        padded = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True)
        encoder_out, encoder_out_lens = model.encode(padded, lengths)
        embeds, token_num = model.calc_predictor(encoder_out, encoder_out_lens)[:2]
        token_num = token_num.round().long()
        scores = model.cal_decoder_with_predictor(
            encoder_out, encoder_out_lens, embeds, token_num
        )[0]
        return [score[:count] for score, count in zip(scores, token_num)]

    with torch.no_grad():
        for item, batched in zip(speech, decode(speech)):
            torch.testing.assert_close(batched, decode([item])[0], atol=1e-4, rtol=1e-3)
