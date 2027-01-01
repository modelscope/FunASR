"""FunASR CLI - Agent-friendly speech recognition from the command line."""

import argparse
from copy import deepcopy
from html import escape
import json
import logging
import os
import re
import sys
import time
import unicodedata
from contextlib import ExitStack, redirect_stdout
from pathlib import Path

MODEL_CONFIGS = {
    "sensevoice": {"model": "iic/SenseVoiceSmall", "vad_model": "fsmn-vad", "vad_kwargs": {"max_single_segment_time": 30000}},
    "paraformer": {"model": "paraformer-zh", "vad_model": "fsmn-vad", "punc_model": "ct-punc"},
    "paraformer-en": {"model": "paraformer-en", "vad_model": "fsmn-vad"},
    "fun-asr-nano": {"model": "FunAudioLLM/Fun-ASR-Nano-2512", "vad_model": "fsmn-vad"},
    "fun-asr-mlt-nano": {
        "model": "FunAudioLLM/Fun-ASR-MLT-Nano-2512",
        "vad_model": "fsmn-vad",
        "vad_kwargs": {"max_single_segment_time": 30000},
        "trust_remote_code": False,
    },
}

NANO_MODELS = {"fun-asr-nano", "fun-asr-mlt-nano"}

SUBTITLE_FORMATS = ("srt", "vtt")
TIMED_FORMATS = (*SUBTITLE_FORMATS, "tsv")

SUBTITLE_CONTINUATION_PUNCTUATION = (
    "，",
    ",",
    "、",
    "：",
    ":",
    "；",
    ";",
)
SUBTITLE_TRAILING_PUNCTUATION = SUBTITLE_CONTINUATION_PUNCTUATION + (
    "。",
    ".",
    "！",
    "!",
    "？",
    "?",
)


def clean_text(text):
    return re.sub(r"<\|[^|]*\|>", "", text).strip()


def _subtitle_time(ms, decimal=","):
    ms = max(0, int(round(ms)))
    h = ms // 3600000
    m = (ms % 3600000) // 60000
    sec = (ms % 60000) // 1000
    ms_rem = ms % 1000
    return f"{h:02d}:{m:02d}:{sec:02d}{decimal}{ms_rem:03d}"


def _labelled_line(segment):
    text = segment.get("text", "")
    if segment.get("channel") and text:
        return f"[{segment['channel']}] {text}"
    speaker = segment.get("speaker")
    return f"[Speaker {speaker}] {text}" if speaker is not None and text else text


def format_srt(segments, *, labels=False):
    lines = []
    for i, seg in enumerate(segments, 1):
        text = _labelled_line(seg) if labels else seg.get("text", "")
        lines += [str(i), f"{_subtitle_time(seg.get('start',0))} --> {_subtitle_time(seg.get('end',0))}", text, ""]
    return "\n".join(lines)


def format_vtt(segments, *, labels=False):
    """Write WebVTT cues from millisecond timestamps, treating transcripts as plain text."""
    cues = []
    for seg in segments:
        try:
            start = max(0, round(float(seg.get("start", 0))))
            end = round(float(seg.get("end", 0)))
        except (TypeError, ValueError, OverflowError):
            continue
        if end <= start or not (seg.get("text") or "").strip():
            continue
        text = _labelled_line(seg) if labels else seg["text"]
        # Empty lines end a cue. Keep intentional wraps and escape markup and arrows.
        text = "\n".join(line for line in text.splitlines() if line.strip())
        cues.append((start, end, escape(text.replace("\0", "\ufffd"), quote=False)))

    lines = []
    for start, end, text in sorted(cues, key=lambda cue: cue[0]):
        lines.extend([f"{_subtitle_time(start, '.')} --> {_subtitle_time(end, '.')}", text, ""])
    return "WEBVTT\n\n" + "\n".join(lines)


def _subtitle_body_length(text):
    return len(
        str(text).strip().rstrip("".join(SUBTITLE_TRAILING_PUNCTUATION)).strip()
    )


def _join_subtitle_text(left, right):
    left = str(left).rstrip()
    right = str(right).lstrip()
    if not (left and right and right[0].isalnum()):
        return left + right
    from funasr.utils.postprocess_utils import _is_unspaced_char

    unspaced = _is_unspaced_char(right[0])
    joins_words = (
        unicodedata.category(left[-1])[0] in "LMN"
        and not _is_unspaced_char(left[-1])
        and not unspaced
    )
    # ASCII punctuation, unlike its full-width form, carries no spacing of its own.
    follows_punctuation = left[-1] in ",.;:!?" and not (
        unspaced and _is_supported_subtitle_character(right[0])
    )
    if joins_words or follows_punctuation:
        return f"{left} {right}"
    return left + right


def _subtitle_token_spans(text):
    spans = []
    pending_start = None
    index = 0
    while index < len(text):
        char = text[index]
        if char.isspace():
            index += 1
            continue
        if unicodedata.category(char).startswith("P"):
            if spans:
                spans[-1][1] = index + 1
            elif pending_start is None:
                pending_start = index
            index += 1
            continue

        start = index
        if char.isascii() and (char.isalnum() or char in "_'"):
            index += 1
            while index < len(text):
                char = text[index]
                if not (char.isascii() and (char.isalnum() or char in "_'")):
                    break
                index += 1
        elif _is_supported_subtitle_character(char):
            index += 1
        else:
            return []
        if pending_start is not None:
            start = pending_start
            pending_start = None
        spans.append([start, index])

    if pending_start is not None and spans:
        spans[-1][1] = len(text)
    return spans


def _is_supported_subtitle_character(char):
    codepoint = ord(char)
    return (
        0x3400 <= codepoint <= 0x4DBF
        or 0x4E00 <= codepoint <= 0x9FFF
        or 0xF900 <= codepoint <= 0xFAFF
        or 0x20000 <= codepoint <= 0x323AF
        or 0x3040 <= codepoint <= 0x30FF
        or 0x31F0 <= codepoint <= 0x31FF
        or 0xFF66 <= codepoint <= 0xFF9D
        or 0x1100 <= codepoint <= 0x11FF
        or 0x3130 <= codepoint <= 0x318F
        or 0xAC00 <= codepoint <= 0xD7AF
    )


def _subtitle_word_spans(text, words):
    spans = []
    cursor = 0
    for raw_word in words:
        word = str(raw_word).lstrip("▁").strip()
        if not word:
            return []
        start = text.find(word, cursor)
        if start < 0 or any(
            not (char.isspace() or unicodedata.category(char).startswith("P"))
            for char in text[cursor:start]
        ):
            return []
        if spans:
            spans[-1][1] = start
        elif any(
            not (char.isspace() or unicodedata.category(char).startswith("P"))
            for char in text[:start]
        ):
            return []
        end = start + len(word)
        spans.append([0 if not spans and start else start, end])
        cursor = end

    if any(
        not (char.isspace() or unicodedata.category(char).startswith("P"))
        for char in text[cursor:]
    ):
        return []
    if spans:
        spans[-1][1] = len(text)
    return spans


def _timestamp_pair(item):
    if not isinstance(item, (list, tuple)) or len(item) < 2:
        return None
    try:
        start = int(item[0])
        end = int(item[1])
    except (TypeError, ValueError, OverflowError):
        return None
    return [start, end] if end > start else None


def _timestamps_are_ordered(timestamps):
    return bool(timestamps) and all(
        timestamp is not None
        and timestamp[0] >= 0
        and (index == 0 or timestamp[0] >= timestamps[index - 1][1])
        for index, timestamp in enumerate(timestamps)
    )


_SUBTITLE_WORD_BOUNDARY_FALLBACK_WARNED = False


def _warn_subtitle_word_boundary_fallback(error):
    """Report once that subtitle splitting lost its word-boundary scoring."""
    global _SUBTITLE_WORD_BOUNDARY_FALLBACK_WARNED
    if _SUBTITLE_WORD_BOUNDARY_FALLBACK_WARNED:
        return
    _SUBTITLE_WORD_BOUNDARY_FALLBACK_WARNED = True
    logging.warning(
        f"jieba word segmentation is unavailable ({error}); readable subtitles "
        "fall back to punctuation-only boundaries and can split words across "
        "cues. Install jieba to restore word-aware subtitle splitting."
    )


def _subtitle_break_weights(text, token_spans):
    """Map token-boundary indices to lexical and punctuation preferences."""
    boundary_to_token = {span[1]: index + 1 for index, span in enumerate(token_spans)}
    breaks = {len(token_spans): 0.0}

    try:
        import warnings

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="pkg_resources is deprecated as an API.*",
                category=UserWarning,
            )
            import jieba

        jieba.setLogLevel(logging.ERROR)
        cursor = 0
        for piece in jieba.cut(text, cut_all=False, HMM=True):
            cursor += len(piece)
            if piece.strip() and any(
                char.isalnum() or _is_supported_subtitle_character(char)
                for char in piece
            ):
                token_index = boundary_to_token.get(cursor)
                if token_index is not None:
                    body_length = sum(
                        not (
                            char.isspace()
                            or unicodedata.category(char).startswith("P")
                        )
                        for char in piece
                    )
                    strength = 1.0 if body_length > 1 else 0.2
                    breaks[token_index] = max(
                        breaks.get(token_index, 0.0), strength
                    )
    except (ImportError, RuntimeError, ValueError) as error:
        _warn_subtitle_word_boundary_fallback(error)

    for index, span in enumerate(token_spans[:-1], 1):
        boundary = span[1]
        left = text[:boundary].rstrip()
        right = text[boundary:].lstrip()
        strength = 0.0
        if left and left[-1] in ".!?。！？;；":
            strength = 4.0
        elif left and unicodedata.category(left[-1]).startswith("P"):
            strength = 2.0
        elif (
            text[boundary - 1 : boundary].isspace()
            or text[boundary : boundary + 1].isspace()
        ):
            strength = 1.5
        elif left and right and left[-1].isascii() != right[0].isascii():
            strength = 1.0
        if strength:
            breaks[index] = max(breaks.get(index, 0.0), strength)
    return breaks


def _balanced_subtitle_ranges(
    text, token_spans, timestamps, max_duration_ms, max_chars
):
    """Find the fewest valid cues, then optimize their readable boundaries."""
    token_count = len(token_spans)
    if not token_count:
        return []

    total_chars = len(text.strip())
    total_duration = sum(timestamp[1] - timestamp[0] for timestamp in timestamps)
    min_cues = max(1, (total_chars + max_chars - 1) // max_chars)
    break_weights = _subtitle_break_weights(text, token_spans)

    # Dynamic programming avoids the short final fragment produced by a greedy split.
    for cue_count in range(min_cues, token_count + 1):
        target_chars = total_chars / cue_count
        target_duration = total_duration / cue_count
        states = {0: (0.0, [])}
        for cue_index in range(cue_count):
            next_states = {}
            cues_left = cue_count - cue_index - 1
            for token_start, (cost, path) in states.items():
                min_end = token_start + 1
                max_end = token_count - cues_left
                for token_end in range(min_end, max_end + 1):
                    cue_text = text[
                        token_spans[token_start][0] : token_spans[token_end - 1][1]
                    ].strip()
                    cue_duration = timestamps[token_end - 1][1] - timestamps[token_start][0]
                    if len(cue_text) > max_chars or cue_duration > max_duration_ms:
                        if token_end > min_end:
                            break
                        continue

                    break_strength = break_weights.get(token_end)
                    unsafe_break = token_end < token_count and break_strength is None
                    char_error = (len(cue_text) - target_chars) / max(target_chars, 1.0)
                    duration_error = (cue_duration - target_duration) / max(
                        target_duration, 1.0
                    )
                    gap_ms = (
                        timestamps[token_end][0] - timestamps[token_end - 1][1]
                        if token_end < token_count
                        else 0
                    )
                    cue_cost = (
                        (1000.0 if unsafe_break else 0.0)
                        + 8.0 * char_error * char_error
                        + 2.0 * duration_error * duration_error
                        - 2.0 * (break_strength or 0.0)
                        - min(max(gap_ms, 0), 1000) / 1000.0
                    )
                    candidate = (cost + cue_cost, [*path, (token_start, token_end)])
                    previous = next_states.get(token_end)
                    if previous is None or candidate[0] < previous[0]:
                        next_states[token_end] = candidate
            states = next_states
            if not states:
                break

        if token_count in states:
            return states[token_count][1]
    return []


def _sentence_timestamp_words(result):
    sentence_info = result.get("sentence_info", []) or []
    words = result.get("words", []) or []
    raw_timestamps = result.get("timestamp") or result.get("timestamps") or []
    timestamps = [_timestamp_pair(item) for item in raw_timestamps]
    if not words or len(words) != len(timestamps) or not _timestamps_are_ordered(
        timestamps
    ):
        return [None] * len(sentence_info)

    mapped_words = []
    cursor = 0
    for sentence in sentence_info:
        local_timestamps = [
            _timestamp_pair(item)
            for item in (
                sentence.get("timestamp") or sentence.get("timestamps") or []
            )
        ]
        if not _timestamps_are_ordered(local_timestamps):
            mapped_words.append(None)
            continue

        local_cursor = cursor
        selected = []
        for timestamp in local_timestamps:
            while (
                local_cursor < len(timestamps)
                and timestamps[local_cursor] != timestamp
            ):
                local_cursor += 1
            if local_cursor == len(timestamps):
                selected = []
                break
            selected.append(words[local_cursor])
            local_cursor += 1
        if len(selected) == len(local_timestamps):
            mapped_words.append(selected)
            cursor = local_cursor
        else:
            mapped_words.append(None)
    return mapped_words


def _split_nano_pauses(segment, pieces):
    """Trust a pause only if Nano's tokens reproduce the VAD text and timing."""
    try:
        words = [piece["token"] for piece in pieces]
        times = [
            [int(piece["start_time"] * 1000), int(piece["end_time"] * 1000)] for piece in pieces
        ]
        text = "".join(words).strip()
    except (KeyError, TypeError, ValueError, OverflowError):
        return [segment]
    if (
        not times
        or text != segment["text"]
        or times != segment["timestamp"]
        or times[0][0] != segment["start"]
        or times[-1][1] != segment["end"]
        or segment.get("words")
    ):
        return [segment]

    # Punctuation may be instantaneous at the end of the preceding word.
    cuts = [0]
    for i, (start, end) in enumerate(times):
        word = words[i]
        if not word or start < 0 or end < start:
            return [segment]
        if start == end and any(c.isalnum() for c in word):
            return [segment]
        if not i:
            continue
        gap = start - times[i - 1][1]
        if gap < 0:
            return [segment]
        if gap < 1000 or not word.strip() or not word.lstrip()[0].isalnum():
            continue
        left, right = words[i - 1][-1], word[0]
        if (
            left.isspace()
            or right.isspace()
            or left in "，。！？、；："
            or all(
                unicodedata.name(c, "").startswith("CJK UNIFIED IDEOGRAPH") for c in (left, right)
            )
        ):
            cuts.append(i)

    if len(cuts) == 1:
        return [segment]
    cues = []
    cuts.append(len(words))
    for a, b in zip(cuts, cuts[1:]):
        part = "".join(words[a:b]).strip()
        if not any(c.isalnum() for c in part) or times[a][0] >= times[b - 1][1]:
            return [segment]
        cues.append(
            dict(
                segment,
                text=part,
                timestamp=times[a:b],
                start=times[a][0],
                end=times[b - 1][1],
            )
        )
    return cues


def _nano_subtitle_segments(segments, tokens):
    if not isinstance(tokens, list):
        return segments

    cursor = 0
    cues = []
    for segment in segments:
        times = segment.get("timestamp")
        if not isinstance(times, list):
            return segments
        end = cursor + len(times)
        cues.extend(_split_nano_pauses(segment, tokens[cursor:end]))
        cursor = end
    return cues if cursor == len(tokens) else segments


def _korean_subtitle_segments(segments):
    """Keep VAD boundaries and split long Korean cues only at spaces in the transcript."""
    cues = []
    for segment in segments:
        text = segment["text"]
        spans = _subtitle_word_spans(text, segment.get("words") or [])
        times = [_timestamp_pair(t) for t in (segment.get("timestamp") or [])]
        if not spans or len(times) != len(spans) or not _timestamps_are_ordered(times):
            cues.append(segment)
            continue

        # SenseVoice can return several timed pieces for a single Korean word.
        # Each span ends at the next piece's start, including any intervening space.
        words, timestamps = [], []
        first = 0
        for i, (_, end) in enumerate(spans):
            if i == len(spans) - 1 or text[end - 1].isspace():
                words.append(text[spans[first][0]:end].strip())
                timestamps.append([times[first][0], times[i][1]])
                first = i + 1
        aligned = dict(segment, words=words, timestamp=timestamps)
        cues.extend(merge_subtitle_segments([aligned]))
    return cues


def _split_subtitle_segment(segment, max_duration_ms, max_chars):
    text = str(segment.get("text", ""))
    start = int(segment.get("start", 0) or 0)
    end = int(segment.get("end", start) or start)
    if not text or (end - start <= max_duration_ms and len(text) <= max_chars):
        return [dict(segment)]

    raw_timestamps = segment.get("timestamp") or segment.get("timestamps") or []
    timestamps = [_timestamp_pair(item) for item in raw_timestamps]
    if not _timestamps_are_ordered(timestamps):
        return [dict(segment)]

    words = segment.get("words") or []
    token_spans = (
        _subtitle_word_spans(text, words) if words else _subtitle_token_spans(text)
    )
    if not timestamps or len(timestamps) != len(token_spans):
        return [dict(segment)]
    for index, span in enumerate(token_spans):
        token_text = text[span[0] : span[1]].strip()
        if (
            timestamps[index][1] - timestamps[index][0] > max_duration_ms
            or len(token_text) > max_chars
        ):
            return [dict(segment)]

    ranges = _balanced_subtitle_ranges(
        text, token_spans, timestamps, max_duration_ms, max_chars
    )
    if not ranges:
        return [dict(segment)]

    cues = []
    for token_start, token_end in ranges:
        cue = dict(segment)
        cue["text"] = text[
            token_spans[token_start][0] : token_spans[token_end - 1][1]
        ].strip()
        cue["start"] = timestamps[token_start][0]
        cue["end"] = timestamps[token_end - 1][1]
        cue["timestamp"] = timestamps[token_start:token_end]
        cue.pop("timestamps", None)
        cue.pop("words", None)
        cues.append(cue)

    return cues


def merge_subtitle_segments(
    segments, max_gap_ms=500, max_duration_ms=8000, max_chars=42
):
    """Group sentence timestamps into bounded, readable subtitle cues."""
    def can_follow(left, right):
        left_text = str(left.get("text", ""))
        right_text = str(right.get("text", ""))
        gap_ms = right.get("start", 0) - left.get("end", 0)
        left_speaker = left.get("speaker", left.get("spk"))
        right_speaker = right.get("speaker", right.get("spk"))
        return (
            left_speaker == right_speaker
            and left.get("channel") == right.get("channel")
            and 0 <= gap_ms <= max_gap_ms
            and (
                left_text.rstrip().endswith(SUBTITLE_CONTINUATION_PUNCTUATION)
                or _subtitle_body_length(left_text) <= 2
                or (
                    gap_ms <= min(max_gap_ms, 100)
                    and _subtitle_body_length(right_text) > 2
                    and right_text.rstrip().endswith(
                        SUBTITLE_CONTINUATION_PUNCTUATION
                    )
                )
            )
        )

    def combine(group):
        cue = dict(group[0])
        cue["end"] = group[-1].get("end", cue.get("end", 0))
        text = str(group[0].get("text", ""))
        for item in group[1:]:
            text = _join_subtitle_text(text, item.get("text", ""))
        cue["text"] = text
        if any(item.get("timestamp") for item in group):
            cue["timestamp"] = [
                timestamp
                for item in group
                for timestamp in (item.get("timestamp") or [])
            ]
        if len(group) > 1 and any(item.get("words") for item in group):
            if all(
                isinstance(item.get("words"), list)
                and item["words"]
                and len(item["words"]) == len(item.get("timestamp") or [])
                for item in group
            ):
                cue["words"] = [word for item in group for word in item["words"]]
            else:
                cue.pop("words", None)
        return cue

    def pack(chain):
        groups = []
        current = [chain[-1]]
        for item in reversed(chain[:-1]):
            candidate = [item, *current]
            combined = combine(candidate)
            duration_ms = combined.get("end", 0) - combined.get("start", 0)
            if (
                duration_ms <= max_duration_ms
                and len(combined.get("text", "")) <= max_chars
            ):
                current = candidate
            else:
                groups.append(current)
                current = [item]
        groups.append(current)
        return [combine(group) for group in reversed(groups)]

    merged = []
    chain = []
    for source in segments:
        for current in _split_subtitle_segment(
            source, max_duration_ms=max_duration_ms, max_chars=max_chars
        ):
            if chain and not can_follow(chain[-1], current):
                merged.extend(pack(chain))
                chain = []
            chain.append(current)
    if chain:
        merged.extend(pack(chain))
    return merged


def format_tsv(segments, *, labels=False, channels=False):
    label = "channel" if channels else "speaker"
    lines = [f"start\tend\t{label}\ttext" if labels else "start\tend\ttext"]
    for seg in segments:
        fields = [f"{seg.get('start', 0) / 1000:.3f}", f"{seg.get('end', 0) / 1000:.3f}"]
        if labels:
            value = seg.get(label)
            fields.append("" if value is None else str(value))
        fields.append(str(seg.get("text", "")))
        lines.append("\t".join(fields))
    return "\n".join(lines)


def _parse_ms(value, scale=1):
    if value is None:
        return None
    try:
        return int(float(value) * scale)
    except (TypeError, ValueError, OverflowError):
        return None


def _timestamp_bounds_ms(result):
    bounds = []
    for key in ("timestamp", "timestamps"):
        for ts in result.get(key, []) or []:
            if isinstance(ts, dict):
                start = ts.get("start_time", ts.get("start"))
                end = ts.get("end_time", ts.get("end"))
                start_ms = _parse_ms(start, 1000)
                end_ms = _parse_ms(end, 1000)
            elif isinstance(ts, (list, tuple)) and len(ts) >= 2:
                start_ms = _parse_ms(ts[0])
                end_ms = _parse_ms(ts[1])
            else:
                continue
            if start_ms is None or end_ms is None:
                continue
            if end_ms > start_ms:
                bounds.append((start_ms, end_ms))
    if not bounds:
        return None
    return min(start for start, _ in bounds), max(end for _, end in bounds)


def _format_output(text, segments, timestamps, fmt, audio_path, model_name, language, elapsed, *, labels=False, channels=False):
    if fmt == "text":
        if labels and segments:
            return "\n".join(_labelled_line(seg) for seg in segments)
        return text
    elif fmt == "json":
        obj = {"text": text}
        if segments:
            obj["segments"] = segments
        if timestamps:
            obj["timestamps"] = timestamps
        try:
            import soundfile as sf
            audio_dur = round(sf.info(audio_path).duration, 3)
        except Exception:
            audio_dur = None
        obj.update({"file": os.path.basename(audio_path), "model": model_name, "language": language or "auto", "audio_duration_s": audio_dur, "processing_s": round(elapsed, 3)})
        return json.dumps(obj, ensure_ascii=False, indent=2)
    elif fmt == "vtt" and not text and not segments:
        return format_vtt([])
    elif not text and not segments:
        # VAD found no speech. Do not invent a cue for the whole recording.
        return format_tsv([], labels=labels, channels=channels) if fmt == "tsv" else ""
    elif fmt in SUBTITLE_FORMATS:
        if not segments:
            # Use token bounds or the recording duration when no sentences were returned.
            bounds = _timestamp_bounds_ms({"timestamp": timestamps})
            if bounds:
                start_ms, end_ms = bounds
            else:
                start_ms = 0
                try:
                    import soundfile as sf
                    end_ms = int(sf.info(audio_path).duration * 1000)
                except Exception:
                    end_ms = 0
            segments = [{"start": start_ms, "end": end_ms, "text": text}]
        if fmt == "srt":
            return format_srt(segments, labels=labels)
        output = format_vtt(segments, labels=labels)
        if text and output == "WEBVTT\n\n":
            sys.exit(f"Error: {audio_path}: no usable timing for WebVTT output")
        return output
    elif fmt == "tsv":
        return format_tsv(segments or [{"text": text}], labels=labels, channels=channels)


def _speaker_count(value):
    if value == "auto":
        return value
    if re.fullmatch(r"[1-9]|1[0-5]", value):
        return int(value)
    raise argparse.ArgumentTypeError("expected auto or a speaker count from 1-15")


def _warn_about_speakers(audio_path, segments, requested):
    speakers = {s["speaker"] for s in segments if s.get("speaker") is not None}
    if not segments or any(s.get("speaker") is None for s in segments):
        print(f"Warning: {audio_path}: missing speaker labels. Check the CAM++ setup.", file=sys.stderr)
    if requested != "auto" and len(speakers) != requested:
        print(
            f"Warning: {audio_path}: requested {requested} speakers, observed {len(speakers)}. "
            "Check the count and whether speech turns are separated.",
            file=sys.stderr,
        )


def _get_version():
    try:
        if "funasr" in sys.modules:
            from funasr import __version__
            return __version__
        return Path(__file__).with_name("version.txt").read_text(encoding="utf-8").strip()
    except Exception:
        return "unknown"


def _output_path(args, audio_path, fmt):
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    ext = "txt" if fmt == "text" else fmt
    return os.path.join(args.output_dir, f"{stem}.{ext}")


def _output_version(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _write_outputs(args, audio_path, outputs):
    # Inference can take minutes. Recheck all destinations for this recording
    # before truncating any file, and write through the handles we checked.
    files = {}
    paths = {_output_path(args, audio_path, fmt): text for fmt, text in outputs.items()}
    try:
        with ExitStack() as stack:
            for path in paths:
                expected = args.output_versions[path]
                if expected is None:
                    if os.path.lexists(path):
                        raise FileExistsError("output appeared during transcription")
                    continue
                fd = os.open(path, os.O_WRONLY | getattr(os, "O_NONBLOCK", 0))
                stream = stack.enter_context(os.fdopen(fd, "w", encoding="utf-8"))
                if _output_version(os.fstat(fd)) != expected:
                    raise OSError("output changed during transcription")
                files[path] = stream
            for path in paths:
                if path not in files:
                    files[path] = stack.enter_context(open(path, "x", encoding="utf-8"))
            for path, text in paths.items():
                stream = files[path]
                stream.truncate(0)
                stream.write(text)
                if args.verbose:
                    print(f"Written: {path}", file=sys.stderr)
    except OSError as exc:
        sys.exit(f"Error: cannot write output {path}: {exc}")


def main():
    p = argparse.ArgumentParser(
        prog="funasr",
        description="FunASR - speech recognition CLI. 50+ languages, speaker diarization.",
        epilog="Examples:\n"
               "  funasr audio.wav\n"
               "  funasr audio.wav --model sensevoice -f json\n"
               "  funasr chapters.mp4 --device cpu -f srt -o ./subs\n"
               "  funasr audio.wav -f vtt -o ./subs\n"
               "  funasr interview.wav --speakers 2 -f srt -o ./subs\n"
               "  funasr call.wav --split-channels -f srt -o ./subs\n"
               "  funasr audio.wav --spk --timestamps -f json\n"
               "  funasr audio.wav --hub hf --model fun-asr-nano\n",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("audio", nargs="+", help="Local audio or video files to transcribe")
    p.add_argument("--model", "-m", default="sensevoice", choices=list(MODEL_CONFIGS), help="Model (default: sensevoice)")
    p.add_argument("--hub", "-H", default="ms", choices=["ms", "hf"], help="Model hub: ms (ModelScope) or hf (Hugging Face). Default: ms")
    p.add_argument("--language", "-l", default=None, help="Language hint, e.g. zh, en, ja, ko, yue, auto, or ar with fun-asr-mlt-nano")
    p.add_argument("--device", default=None, help="Device: cuda:0, cpu (default: auto)")
    formats = ["text", "json", *TIMED_FORMATS]
    p.add_argument("--output-format", "-f", default="text", choices=formats, help="Output format (default: text)")
    p.add_argument("--also-save", action="append", choices=formats, default=[],
                   help="Write another format from the same transcription (repeatable, requires -o)")
    p.add_argument(
        "--subtitle-segment-mode",
        choices=["readable", "sentence"],
        default="readable",
        help="SRT/WebVTT cue grouping: readable (default) or raw model sentence boundaries",
    )
    p.add_argument("--output-dir", "-o", default=None, help="Write output files to directory")
    p.add_argument("--timestamps", action="store_true", help="Retain available timestamps in JSON without requesting alignment")
    p.add_argument("--spk", action="store_true", help="Enable speaker diarization")
    p.add_argument(
        "--speakers", type=_speaker_count, metavar="N|auto",
        help="Label speakers in the output. Specify a known count (1-15) or auto to estimate. Implies --spk.",
    )
    p.add_argument(
        "--split-channels", action="store_true",
        help="Transcribe stereo left and right independently and label each turn L or R in time order.",
    )
    p.add_argument("--hotwords", default=None, help="Comma-separated hotwords")
    p.add_argument("--verbose", "-v", action="store_true", help="Show loading/timing info on stderr")
    with redirect_stdout(sys.stderr):
        version = _get_version()
    p.add_argument("--version", action="version", version=f"%(prog)s {version}")
    args = p.parse_args()
    args.output_formats = list(dict.fromkeys([args.output_format, *args.also_save]))
    if args.also_save and not args.output_dir:
        p.error("--also-save requires --output-dir (-o)")
    if args.output_format == "vtt" and len(args.audio) > 1 and not args.output_dir:
        p.error("WebVTT needs --output-dir (-o) for multiple input files")
    if args.split_channels and (args.spk or args.speakers is not None):
        p.error("--split-channels cannot be combined with --speakers or --spk")
    if args.model == "fun-asr-mlt-nano":
        from funasr._mlt import mlt_options

        try:
            args.mlt_options = mlt_options(args.language)
        except ValueError as exc:
            p.error(str(exc))

    for audio_path in args.audio:
        if not os.path.isfile(audio_path):
            print(f"Error: file not found: {audio_path}", file=sys.stderr)
            sys.exit(1)
        if args.split_channels:
            import soundfile as sf

            try:
                channels = sf.info(audio_path).channels
            except (OSError, RuntimeError) as exc:
                p.error(f"--split-channels: cannot open {audio_path} with SoundFile: {exc}")
            if channels != 2:
                p.error(f"--split-channels expects two channels in {audio_path}, got {channels}")

    if args.output_dir:
        # Compare file identities so aliases (including hard links) cannot
        # overwrite any input in the batch, even one not yet transcribed.
        source_files = {}
        for audio_path in args.audio:
            info = os.stat(audio_path)
            source_files[(info.st_dev, info.st_ino)] = audio_path
        destinations = {}
        for audio_path in args.audio:
            for fmt in args.output_formats:
                target = _output_path(args, audio_path, fmt)
                key = os.path.normcase(os.path.realpath(target))
                if key in destinations:
                    p.error(
                        f"{destinations[key][0]} and {audio_path} would both write to {target}. "
                        "Rename one file or use separate output directories."
                    )
                destinations[key] = (audio_path, target)

        # A path like new/../clip.txt may only resolve after creating new.
        try:
            os.makedirs(args.output_dir, exist_ok=True)
        except OSError as exc:
            p.error(f"Cannot create output directory {args.output_dir}: {exc}")

        existing_outputs = {}
        args.output_versions = {}
        for _, target in destinations.values():
            try:
                info = os.stat(target)
            except FileNotFoundError:
                if os.path.islink(target):
                    p.error(f"Output {target} is a dangling symbolic link")
                args.output_versions[target] = None
                continue
            except OSError as exc:
                p.error(f"Cannot inspect output {target}: {exc}")
            else:
                if not os.path.isfile(target):
                    p.error(f"Expected a regular file for output {target}")
                identity = (info.st_dev, info.st_ino)
                if identity in existing_outputs:
                    p.error(f"Outputs {existing_outputs[identity]} and {target} refer to the same file")
                existing_outputs[identity] = target
                args.output_versions[target] = _output_version(info)
                source = source_files.get(identity)
                if source is not None:
                    p.error(
                        f"Output {target} would overwrite input media {source}. "
                        "Use a separate output directory."
                    )

    # Keep dependency and model diagnostics out of the result stream.
    output_stream = sys.stdout
    with redirect_stdout(sys.stderr):
        _transcribe(args, output_stream)


def _result_segments(result, args, readable):
    diarize = args.spk or args.speakers is not None
    segments = []
    sentence_words = _sentence_timestamp_words(result) if readable else None
    for index, seg in enumerate(result.get("sentence_info") or []):
        text = clean_text(seg.get("sentence") or seg.get("text", ""))
        if not text and (args.split_channels or args.speakers is not None):
            continue
        item = {
            "start": seg.get("start", 0),
            "end": seg.get("end", 0),
            "text": text,
            "timestamp": seg.get("timestamp") or seg.get("timestamps"),
        }
        if readable and sentence_words[index]:
            item["words"] = sentence_words[index]
        if diarize and "spk" in seg:
            item["speaker"] = seg["spk"]
        segments.append(item)
    if readable and args.model == "fun-asr-nano" and not diarize:
        return _nano_subtitle_segments(segments, result.get("timestamps"))
    return segments


def _channel_results(model, audio_path, gen_kw):
    import numpy as np
    import soundfile as sf

    audio, rate = sf.read(audio_path, dtype="float32", always_2d=True)
    if audio.shape[1] != 2 or not np.isfinite(audio).all():
        sys.exit(f"Error: {audio_path}: expected two channels with finite samples")
    results = []
    for side, samples in zip(("L", "R"), audio.T):
        if not samples.any():
            continue
        # Keep the initial silence and input sample rate for both VAD and ASR.
        rows = model.generate(input=samples.copy(), fs=rate, **gen_kw)
        if rows:
            results.append((side, rows[0]))
    return results


def _render_result(args, audio_path, results, elapsed, fmt, korean_subtitles):
    # Readable captions can split or merge sentences. Start each formatter
    # from the original model output so JSON and TSV keep raw boundaries.
    readable = fmt in SUBTITLE_FORMATS and args.subtitle_segment_mode == "readable"
    labels = args.speakers is not None
    timestamps = None
    if args.split_channels:
        segments = []
        for side, row in results:
            turns = _result_segments(row, args, readable)
            if not turns and clean_text(row.get("text", "")):
                sys.exit(f"Error: {audio_path}: no timed segments for channel {side}")
            for segment in turns:
                segment["channel"] = side
            segments.extend(turns)
        segments.sort(key=lambda seg: seg["start"])
        text = "\n".join(seg["text"] for seg in segments)
    else:
        result = results[0][1]
        text = clean_text(result.get("text", ""))
        segments = _result_segments(result, args, readable)
        if args.timestamps or fmt in TIMED_FORMATS:
            timestamps = result.get("timestamps") or result.get("timestamp")
        if labels and fmt == args.output_format and (text or segments):
            _warn_about_speakers(audio_path, segments, args.speakers)

    if readable:
        segments = _korean_subtitle_segments(segments) if korean_subtitles else merge_subtitle_segments(segments)
        if args.split_channels:
            # Splitting a long cue may put its last part after an overlapping reply.
            segments.sort(key=lambda seg: seg["start"])

    return _format_output(
        text, segments, timestamps, fmt, audio_path, args.model,
        args.language, elapsed, labels=labels or args.split_channels, channels=args.split_channels,
    )


def _transcribe(args, output_stream):
    if args.verbose:
        print(f"Loading model: {args.model} ...", file=sys.stderr)

    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        sys.exit(
            "Error: Transcription requires PyTorch. Install matching torch and torchaudio "
            "builds in the Python environment running funasr. Choose the command for your "
            "platform and device at https://pytorch.org/get-started/locally/"
        )

    from funasr import AutoModel

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    config = deepcopy(MODEL_CONFIGS[args.model])
    config["hub"] = args.hub
    labels = args.speakers is not None
    diarize = args.spk or labels
    timed = any(fmt in TIMED_FORMATS for fmt in args.output_formats)
    if diarize and "spk_model" not in config:
        config["spk_model"] = "cam++"
    # ct-punc can insert punctuation between syllables of a Korean word.
    korean_subtitles = (
        args.model == "sensevoice" and args.language == "ko"
        and timed
    )
    if labels or args.split_channels:
        # A long end-of-speech timeout can bridge a short reply on another track.
        config.setdefault("vad_kwargs", {})["max_end_silence_time"] = 350
    if labels and (args.model == "sensevoice" or args.model in NANO_MODELS):
        config["spk_mode"] = "vad_segment"
    if args.model == "sensevoice":
        if not (args.split_channels or labels or korean_subtitles) and timed:
            config.setdefault("punc_model", "ct-punc")
    elif args.model not in NANO_MODELS:
        # Paraformer needs punctuation to restore natural spacing between words.
        config.setdefault("punc_model", "ct-punc")

    t_load = time.time()
    model = AutoModel(device=device, disable_update=True, **config)
    if args.verbose:
        print(f"Model loaded in {time.time() - t_load:.1f}s", file=sys.stderr)

    for audio_path in args.audio:
        if args.verbose:
            print(f"Transcribing: {audio_path}", file=sys.stderr)

        t0 = time.time()
        gen_kw = {"batch_size": 1}
        if args.model == "fun-asr-mlt-nano":
            gen_kw.update(deepcopy(args.mlt_options))
        elif args.language:
            gen_kw["language"] = args.language
        if isinstance(args.speakers, int):
            gen_kw["preset_spk_num"] = args.speakers
        if args.hotwords:
            hotwords = [
                word.strip() for word in args.hotwords.split(",") if word.strip()
            ]
            if args.model == "paraformer":
                gen_kw["hotword"] = " ".join(hotwords)
            else:
                gen_kw["hotwords"] = hotwords

        if args.split_channels or timed:
            # Nano supplies punctuation. Speaker mode already uses full VAD turns.
            use_vad = (
                (args.split_channels and args.model == "sensevoice")
                or korean_subtitles or args.model == "fun-asr-mlt-nano"
                or (args.model == "fun-asr-nano" and not diarize)
            )
            gen_kw.update(
                {
                    "sentence_timestamp": "vad" if use_vad else True,
                    "output_timestamp": True,
                    "return_time_stamps": True,
                }
            )

        if args.split_channels:
            results = _channel_results(model, audio_path, gen_kw)
        else:
            results = [(None, model.generate(input=audio_path, **gen_kw)[0])]
        elapsed = time.time() - t0

        outputs = {
            fmt: _render_result(args, audio_path, results, elapsed, fmt, korean_subtitles)
            for fmt in args.output_formats
        }
        if args.output_dir:
            _write_outputs(args, audio_path, outputs)
        else:
            print(outputs[args.output_format], file=output_stream)

        if args.verbose:
            print(f"Done in {elapsed:.2f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
