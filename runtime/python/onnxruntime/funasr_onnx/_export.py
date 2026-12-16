"""Lazy dependency used only when a wrapper must export an ONNX model."""


def load_auto_model():
    try:
        from funasr import AutoModel
    except ImportError as error:
        if isinstance(error, ModuleNotFoundError) and error.name == "funasr":
            raise ImportError(
                "ONNX export requires the FunASR toolkit. Install it in this "
                "environment with `python -m pip install funasr`."
            ) from error
        raise ImportError(f"ONNX export could not import funasr.AutoModel: {error}") from error
    return AutoModel
