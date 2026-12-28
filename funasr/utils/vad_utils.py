import torch
from torch.nn.utils.rnn import pad_sequence


def slice_padding_fbank(speech, speech_lengths, vad_segments):
    """Slice padding fbank.
    
        Args:
            speech: Speech audio tensor, shape (batch, time).
            speech_lengths: Length of each speech sample.
            vad_segments: TODO.
        """
    speech_list = []
    speech_lengths_list = []
    for i, segment in enumerate(vad_segments):

        bed_idx = int(segment[0][0] * 16)
        end_idx = min(int(segment[0][1] * 16), speech_lengths[0])
        speech_i = speech[0, bed_idx:end_idx]
        speech_lengths_i = end_idx - bed_idx
        speech_list.append(speech_i)
        speech_lengths_list.append(speech_lengths_i)
    feats_pad = pad_sequence(speech_list, batch_first=True, padding_value=0.0)
    speech_lengths_pad = torch.Tensor(speech_lengths_list).int()
    return feats_pad, speech_lengths_pad


def slice_padding_audio_samples(speech, speech_lengths, vad_segments, sample_rate=16000):

    """Slice audio into VAD segments with proper padding.

    Args:
        speech (Tensor): Full audio tensor.
        speech_lengths (int): Total audio length.
        vad_segments (list): List of (segment_info, original_index) tuples,
            where segment_info is [start_ms, end_ms].
        sample_rate (int): Rate in Hz of the supplied (already resampled) waveform.

    Returns:
        tuple: (speech_list, speech_lengths_list) - lists of numpy arrays and their lengths.
    """
    speech_list = []
    speech_lengths_list = []
    for i, segment in enumerate(vad_segments):
        bed_idx = int(segment[0][0] * sample_rate / 1000)
        end_idx = min(int(segment[0][1] * sample_rate / 1000), speech_lengths)
        speech_i = speech[bed_idx:end_idx]
        speech_list.append(speech_i)
        speech_lengths_list.append(len(speech_i))

    return speech_list, speech_lengths_list


def merge_vad(vad_result, max_length=15000, min_length=0, max_gap_ms=None):
    """Merge short VAD segments to reduce fragmentation.

    Args:
        vad_result (list): VAD segments [[start_ms, end_ms], ...].
        max_length (int): Maximum merged segment length in ms (default 15000).
        min_length (int): Minimum segment length; shorter ones get merged (default 0).
        max_gap_ms (float, optional): Keep pauses longer than this out of merged
            speech. None preserves length-only merging.

    Returns:
        list: Merged VAD segments [[start_ms, end_ms], ...].
    """
    if len(vad_result) <= 1:
        return vad_result
    if max_gap_ms is None:
        return _merge_vad_by_length(vad_result, max_length, min_length)

    # Split first so a length-based cut cannot attach a long pause to either side.
    ordered = sorted(vad_result)
    start = 0
    end = ordered[0][1]
    merged = []
    for i, (left, right) in enumerate(ordered[1:], 1):
        if left - end > max_gap_ms:
            merged.extend(_merge_vad_by_length(ordered[start:i], max_length, min_length))
            start = i
        end = max(end, right)
    merged.extend(_merge_vad_by_length(ordered[start:], max_length, min_length))
    return merged


def _merge_vad_by_length(vad_result, max_length, min_length):
    """Apply the original duration rule inside one group of speech regions."""
    if len(vad_result) == 1:
        return vad_result
    new_result = []
    time_step = [t[0] for t in vad_result] + [t[1] for t in vad_result]
    time_step = sorted(list(set(time_step)))
    if len(time_step) == 0:
        return []
    # Start at the first speech, so leading silence is not merged into it.
    bg = time_step[0]
    for i in range(len(time_step) - 1):
        time = time_step[i]
        next_length = time_step[i + 1] - bg
        if time == bg or next_length < max_length:
            continue
        # Merge a short segment up to the limit. If it cannot fit, keep it.
        if time - bg < min_length and next_length == max_length:
            continue
        new_result.append([bg, time])
        # if time - bg < max_length * 1.5:
        #     new_result.append([bg, time])
        # else:
        #     split_num = int(time - bg) // max_length + 1
        #     spl_l = int(time - bg) // split_num
        #     for j in range(split_num):
        #         new_result.append([bg + j * spl_l, bg + (j + 1) * spl_l])
        bg = time
    new_result.append([bg, time_step[-1]])
    # time_step mixes segment starts and ends, so a span can fall entirely in a pause
    # between speech segments (or before the first one). Such pure-silence spans make
    # the ASR model hallucinate text, so keep only spans that overlap a VAD segment.
    vad_sorted = sorted(vad_result)
    speech_result, j = [], 0
    for seg in new_result:
        while j < len(vad_sorted) and vad_sorted[j][1] <= seg[0]:
            j += 1
        if j < len(vad_sorted) and vad_sorted[j][0] < seg[1]:
            speech_result.append(seg)
    return speech_result
