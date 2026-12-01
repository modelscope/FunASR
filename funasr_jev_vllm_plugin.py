"""vLLM worker plugin. Discovering FunASR models does not import FunASR or torch."""


def register_jev_vllm_text():
    from vllm import ModelRegistry

    architectures = {
        "JevTextForPooling": "vllm_text",
        "JevReferenceTextForPooling": "vllm_reference",
    }
    supported = ModelRegistry.get_supported_archs()
    for name, module in architectures.items():
        if name not in supported:
            ModelRegistry.register_model(name, f"funasr.models.qwen_audio_jev.{module}:{name}")
