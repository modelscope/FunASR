"""Shared subtitle rendering for the two transcription endpoints."""

from funasr.cli import clean_text, format_srt, format_vtt


def sentence_segments(result):
    """Convert AutoModel's millisecond sentence_info to OpenAI segments in seconds."""
    segments = []
    for item in result.get("sentence_info") or ():
        segment = {
            "start": (item.get("start") or 0) / 1000,
            "end": (item.get("end") or 0) / 1000,
            "text": clean_text(item.get("text") or item.get("sentence") or ""),
        }
        if item.get("spk") is not None:
            segment["speaker"] = item["spk"]
        segments.append(segment)
    return segments


def _milliseconds(seconds):
    try:
        return max(0, round(float(seconds) * 1000))
    except (TypeError, ValueError, OverflowError):
        return 0


def _cue_text(text):
    # A blank line would end a cue and turn the next line into a new block.
    return "\n".join(line for line in clean_text(text).splitlines() if line.strip())


def render_subtitles(fmt, text, segments, duration):
    """Return UTF-8 response content and media type. Input times are in seconds."""
    cues = []
    untimed = []
    for segment in segments:
        line = _cue_text(segment.get("text") or "")
        if not line:
            continue
        start = _milliseconds(segment.get("start"))
        end = _milliseconds(segment.get("end"))
        if end <= start:
            untimed.append(line)
            continue
        cues.append({"start": start, "end": end, "text": line, "speaker": segment.get("speaker")})

    if not cues:
        transcript = _cue_text(text) or "\n".join(untimed)
        if transcript:
            end = _milliseconds(duration)
            if not end:
                raise ValueError("No subtitle timing or audio duration. Try response_format=text.")
            cues.append({"start": 0, "end": end, "text": transcript})
    elif untimed:
        raise ValueError("Incomplete subtitle timing. Try response_format=text.")

    if fmt == "vtt":
        return format_vtt(cues, labels=True), "text/vtt"
    cues.sort(key=lambda cue: cue["start"])
    return format_srt(cues, labels=True), "application/x-subrip; charset=utf-8"
