"""Build the instruction used by the native and vLLM Nano backends."""

from funasr._mlt import LANGUAGES


def build_transcription_prompt(hotwords=None, language=None, itn=True):
    """Translate known language codes and leave custom hints unchanged."""
    prompt = ""
    if isinstance(hotwords, str):
        hotwords = [hotwords] if hotwords.strip() else []
    if hotwords:
        prompt = (
            "请结合上下文信息，更加准确地完成语音转写任务。"
            "如果没有相关信息，我们会留空。\n\n\n**上下文信息：**\n\n\n"
            f"热词列表：[{', '.join(hotwords)}]\n"
        )

    prompt += "语音转写"
    code = (language or "").strip().lower()
    if code and code != "auto":
        if code == "tl":
            code = "fil"
        prompt += f"成{LANGUAGES.get(code, language)}"
    if not itn:
        prompt += "，不进行文本规整"
    return prompt + "："
