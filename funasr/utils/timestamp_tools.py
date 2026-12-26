import torch
import codecs
import logging
import argparse
import numpy as np

# import edit_distance
from itertools import zip_longest


def cif_wo_hidden(alphas, threshold):
    """Cif wo hidden.
    
        Args:
            alphas: TODO.
            threshold: TODO.
        """
    batch_size, len_time = alphas.size()
    # loop varss
    integrate = torch.zeros([batch_size], device=alphas.device)
    fire_threshold = torch.ones_like(integrate) * threshold
    # intermediate vars along time
    list_fires = []
    for t in range(len_time):
        alpha = alphas[:, t]
        integrate += alpha
        list_fires.append(integrate)
        fire_place = integrate >= threshold
        integrate = torch.where(
            fire_place,
            integrate - fire_threshold,
            integrate,
        )
    fires = torch.stack(list_fires, 1)
    return fires


def ts_prediction_lfr6_standard(
    us_alphas, us_peaks, char_list, vad_offset=0.0, force_time_shift=-1.5, sil_in_str=True, upsample_rate=3,
):
    """Ts prediction lfr6 standard.
    
        Args:
            us_alphas: TODO.
            us_peaks: TODO.
            char_list: TODO.
            vad_offset: TODO.
            force_time_shift: TODO.
            sil_in_str: TODO.
            upsample_rate: TODO.
        """
    if not len(char_list):
        return "", []
    if char_list[-1] == "</s>":
        char_list = char_list[:-1]
    if not len(char_list):
        return "", []
    START_END_THRESHOLD = 5
    MAX_TOKEN_DURATION = 12  #  3 times upsampled
    TIME_RATE=10.0 * 6 / 1000 / upsample_rate
    if len(us_alphas.shape) == 2:
        alphas, peaks = us_alphas[0], us_peaks[0]  # support inference batch_size=1 only
    else:
        alphas, peaks = us_alphas, us_peaks
    fire_place = (
        torch.where(peaks >= 1.0 - 1e-4)[0].cpu().numpy() + force_time_shift
    )  # total offset
    if len(fire_place) != len(char_list) + 1:
        alpha_sum = alphas.sum()
        if alpha_sum > 0:
            scaled_alphas = alphas / (alpha_sum / (len(char_list) + 1))
            peaks = cif_wo_hidden(scaled_alphas.unsqueeze(0), threshold=1.0 - 1e-4)[0]
            fire_place = (
                torch.where(peaks >= 1.0 - 1e-4)[0].cpu().numpy() + force_time_shift
            )  # total offset
        else:
            fire_place = np.empty(0, dtype=np.float64)
    num_frames = peaks.shape[0]
    # CIF fires at most once per frame, so a heavy last frame can still owe fires;
    # spread them over the rest of the segment so every token keeps a timestamp.
    missing = len(char_list) + 1 - len(fire_place)
    if missing > 0:
        if len(fire_place) == 0:
            fire_place = np.linspace(0.0, num_frames, len(char_list) + 1)
        else:
            fire_place = np.append(
                fire_place, np.linspace(fire_place[-1], num_frames, missing + 1)[1:]
            )
    elif missing < 0:
        fire_place = fire_place[: len(char_list) + 1]
    timestamp_list = []
    new_char_list = []
    # for bicif model trained with large data, cif2 actually fires when a character starts
    # so treat the frames between two peaks as the duration of the former token
    # fire_place = torch.where(peaks>=1.0-1e-4)[0].cpu().numpy() + force_time_shift  # total offset
    # assert num_peak == len(char_list) + 1 # number of peaks is supposed to be number of tokens + 1
    # begin silence
    if fire_place[0] > START_END_THRESHOLD:
        # char_list.insert(0, '<sil>')
        timestamp_list.append([0.0, fire_place[0] * TIME_RATE])
        new_char_list.append("<sil>")
    # tokens timestamp
    for i in range(len(fire_place) - 1):
        new_char_list.append(char_list[i])
        if MAX_TOKEN_DURATION < 0 or fire_place[i + 1] - fire_place[i] <= MAX_TOKEN_DURATION:
            timestamp_list.append([fire_place[i] * TIME_RATE, fire_place[i + 1] * TIME_RATE])
        else:
            # cut the duration to token and sil of the 0-weight frames last long
            _split = fire_place[i] + MAX_TOKEN_DURATION
            timestamp_list.append([fire_place[i] * TIME_RATE, _split * TIME_RATE])
            timestamp_list.append([_split * TIME_RATE, fire_place[i + 1] * TIME_RATE])
            new_char_list.append("<sil>")
    # tail token and end silence
    # new_char_list.append(char_list[-1])
    if num_frames - fire_place[-1] > START_END_THRESHOLD:
        _end = (num_frames + fire_place[-1]) * 0.5
        # _end = fire_place[-1]
        timestamp_list[-1][1] = _end * TIME_RATE
        timestamp_list.append([_end * TIME_RATE, num_frames * TIME_RATE])
        new_char_list.append("<sil>")
    else:
        if len(timestamp_list)>0:
            timestamp_list[-1][1] = num_frames * TIME_RATE
    # A negative shift can move several boundaries before the audio. Share the
    # time up to the first positive end so adjacent fires keep distinct spans.
    if timestamp_list and timestamp_list[0][0] < 0:
        for count, (_, end) in enumerate(timestamp_list, 1):
            if end > 0:
                edges = np.linspace(0.0, end, count + 1)
                timestamp_list[:count] = [[a, b] for a, b in zip(edges, edges[1:])]
                break
    if vad_offset:  # add offset time in model with vad
        for i in range(len(timestamp_list)):
            timestamp_list[i][0] = timestamp_list[i][0] + vad_offset / 1000.0
            timestamp_list[i][1] = timestamp_list[i][1] + vad_offset / 1000.0
    res_txt = ""
    for char, timestamp in zip(new_char_list, timestamp_list):
        # if char != '<sil>':
        if not sil_in_str and char == "<sil>":
            continue
        res_txt += "{} {} {};".format(
            char, str(timestamp[0] + 0.0005)[:5], str(timestamp[1] + 0.0005)[:5]
        )
    res = []
    for char, timestamp in zip(new_char_list, timestamp_list):
        if char != "<sil>":
            res.append([int(timestamp[0] * 1000), int(timestamp[1] * 1000)])
    return res_txt, res


def timestamp_sentence(
    punc_id_list, timestamp_postprocessed, text_postprocessed, return_raw_text=False
):

    """Split recognized text into sentences using punctuation, with timestamps.

    Args:
        punc_id_list (Tensor/list): Punctuation IDs from CT-Transformer.
            Values: 1=none, 2=comma, 3=period, 4=question.
        timestamp_postprocessed (list): Per-character timestamps [[start_ms, end_ms], ...].
        text_postprocessed (str): Space-separated recognized text.
        return_raw_text (bool): Include raw_text in output.

    Returns:
        list[dict]: Sentences with keys: text, start, end, timestamp, [raw_text].
    """
    punc_list = ["，", "。", "？", "、"]
    res = []
    if text_postprocessed is None:
        return res
    if timestamp_postprocessed is None:
        return res
    if len(timestamp_postprocessed) == 0:
        return res
    if len(text_postprocessed) == 0:
        return res

    if punc_id_list is None or len(punc_id_list) == 0:
        # No punctuation: the loop below yields a single sentence whose text is a
        # string, like every other result.
        punc_id_list = []
    elif len(punc_id_list) != len(timestamp_postprocessed):
        logging.warning("length mismatch between punc and timestamp")
    sentence_text = ""
    sentence_text_seg = ""
    ts_list = []
    sentence_start = timestamp_postprocessed[0][0]
    sentence_end = timestamp_postprocessed[0][1]
    texts = text_postprocessed.split()
    punc_stamp_text_list = list(
        zip_longest(punc_id_list, timestamp_postprocessed, texts, fillvalue=None)
    )
    for punc_stamp_text in punc_stamp_text_list:
        punc_id, timestamp, text = punc_stamp_text
        if sentence_start is None and timestamp is not None:
            sentence_start = timestamp[0]
        # sentence_text += text if text is not None else ''
        if text is not None:
            if "a" <= text[0] <= "z" or "A" <= text[0] <= "Z":
                sentence_text += " " + text
            elif len(sentence_text) and (
                "a" <= sentence_text[-1] <= "z" or "A" <= sentence_text[-1] <= "Z"
            ):
                sentence_text += " " + text
            else:
                sentence_text += text
            sentence_text_seg += text + " "
        ts_list.append(timestamp)

        punc_id = int(punc_id) if punc_id is not None else 1
        sentence_end = timestamp[1] if timestamp is not None else sentence_end
        # Latin tokens are inserted with a leading space. Drop one leading
        # space, as timestamp_sentence_en does, so a sentence that starts
        # with an English word is not stored as " iphone...".
        if sentence_text.startswith(" "):
            sentence_text = sentence_text[1:]
        if punc_id > 1:
            sentence_text += punc_list[punc_id - 2]
            if sentence_text_seg.endswith(" "):
                sentence_text_seg = sentence_text_seg[:-1]
            if return_raw_text:
                res.append(
                    {
                        "text": sentence_text,
                        "start": sentence_start,
                        "end": sentence_end,
                        "timestamp": ts_list,
                        "raw_text": sentence_text_seg,
                    }
                )
            else:
                res.append(
                    {
                        "text": sentence_text,
                        "start": sentence_start,
                        "end": sentence_end,
                        "timestamp": ts_list,
                    }
                )
            sentence_text = ""
            sentence_text_seg = ""
            ts_list = []
            sentence_start = None
            sentence_end = None
    if sentence_text and all(timestamp is not None for timestamp in ts_list):
        sentence = {
            "text": sentence_text,
            "start": sentence_start,
            "end": sentence_end,
            "timestamp": ts_list,
        }
        if return_raw_text:
            sentence["raw_text"] = sentence_text_seg.rstrip()
        res.append(sentence)
    return res


def timestamp_sentence_en(
    punc_id_list, timestamp_postprocessed, text_postprocessed, return_raw_text=False
):
    """Timestamp sentence en.
    
        Args:
            punc_id_list: TODO.
            timestamp_postprocessed: TODO.
            text_postprocessed: TODO.
            return_raw_text: TODO.
        """
    punc_list = [",", ".", "?", ","]
    res = []
    if text_postprocessed is None:
        return res
    if timestamp_postprocessed is None:
        return res
    if len(timestamp_postprocessed) == 0:
        return res
    if len(text_postprocessed) == 0:
        return res

    if punc_id_list is None or len(punc_id_list) == 0:
        # No punctuation: the loop below yields a single sentence whose text is a
        # string, like every other result.
        punc_id_list = []
    elif len(punc_id_list) != len(timestamp_postprocessed):
        logging.warning("length mismatch between punc and timestamp")
    sentence_text = ""
    sentence_text_seg = ""
    ts_list = []
    sentence_start = timestamp_postprocessed[0][0]
    sentence_end = timestamp_postprocessed[0][1]
    texts = text_postprocessed.split()
    punc_stamp_text_list = list(
        zip_longest(punc_id_list, timestamp_postprocessed, texts, fillvalue=None)
    )
    for punc_stamp_text in punc_stamp_text_list:
        punc_id, timestamp, text = punc_stamp_text
        if sentence_start is None and timestamp is not None:
            sentence_start = timestamp[0]
        # sentence_text += text if text is not None else ''
        if text is not None:
            if "a" <= text[0] <= "z" or "A" <= text[0] <= "Z":
                sentence_text += " " + text
            elif len(sentence_text) and (
                "a" <= sentence_text[-1] <= "z" or "A" <= sentence_text[-1] <= "Z"
            ):
                sentence_text += " " + text
            else:
                sentence_text += text
            sentence_text_seg += text + " "
        ts_list.append(timestamp)

        punc_id = int(punc_id) if punc_id is not None else 1
        sentence_end = timestamp[1] if timestamp is not None else sentence_end
        if sentence_text.startswith(" "):
            sentence_text = sentence_text[1:]
        if punc_id > 1:
            sentence_text += punc_list[punc_id - 2]
            if sentence_text_seg.endswith(" "):
                sentence_text_seg = sentence_text_seg[:-1]
            if return_raw_text:
                res.append(
                    {
                        "text": sentence_text,
                        "start": sentence_start,
                        "end": sentence_end,
                        "timestamp": ts_list,
                        "raw_text": sentence_text_seg,
                    }
                )
            else:
                res.append(
                    {
                        "text": sentence_text,
                        "start": sentence_start,
                        "end": sentence_end,
                        "timestamp": ts_list,
                    }
                )
            sentence_text = ""
            sentence_text_seg = ""
            ts_list = []
            sentence_start = None
            sentence_end = None
    if sentence_text and all(timestamp is not None for timestamp in ts_list):
        sentence = {
            "text": sentence_text,
            "start": sentence_start,
            "end": sentence_end,
            "timestamp": ts_list,
        }
        if return_raw_text:
            sentence["raw_text"] = sentence_text_seg.rstrip()
        res.append(sentence)
    return res
