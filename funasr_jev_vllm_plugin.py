"""vLLM worker plugin. Discovering FunASR models does not import FunASR or torch."""


def register_jev_vllm_text():
    from vllm import ModelRegistry

    if "JevTextForPooling" not in ModelRegistry.get_supported_archs():
        ModelRegistry.register_model(
            "JevTextForPooling", "funasr.models.qwen_audio_jev.vllm_text:JevTextForPooling"
        )
