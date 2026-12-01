# Audio decisions with Qwen-Audio-Jev

Use this model to choose between given options, judge a binary question (Noul),
or score a clip on an ordered scale. It does not transcribe speech or generate chat.

Use Linux, Python 3.12, FFmpeg on PATH, one visible BF16-capable NVIDIA GPU,
and a CUDA-enabled PyTorch installation. Install this FunASR checkout and the
[official Jev checkout](https://github.com/QwenAudio/Qwen-Audio-Jev/tree/02cac32f1853e556b97a3855900855dee3347973)
in editable mode in the same environment. Follow Jev's pinned runtime requirements
(including Transformers 5.3.0). The checkout supplies code, not model weights.
Use an already authorized, complete local Jev or Jev-Tiny export including its
tokenizer, safetensors and mel_filters.npz. No hub ID is needed.

Set CUDA_VISIBLE_DEVICES before starting Python. Set JEV_CHECKPOINT to the local
export directory and JEV_SOURCE to the root of the official checkout.

```python
import os
from pathlib import Path
from funasr import AutoModel

model = AutoModel(model="Qwen-Audio-Jev", jev_checkpoint=os.environ["JEV_CHECKPOINT"],
                  device="cuda:0", disable_update=True)
request = {"audio": str(Path(os.environ["JEV_SOURCE"]) / "examples/audios/choice.wav"),
           "task": "choice", "question": "What do you hear?",
           "criteria": ["speech", "music"], "question_id": "clip-1"}
print(model.generate(input=request)[0]["decision"])
```

The returned list contains one key and the complete Jev decision response per
request, in input order. The answer is constrained by the options; it is not a
transcript. Audio paths are local. For relative paths pass jev_base_dir to
generate. The runner starts a fresh local subprocess per request, including
when given a list. A failed request raises; a batch is not partially returned.
Temporary artifacts are removed unless you explicitly supply a private
jev_work_dir. Do not retry unchanged invalid paths or incomplete exports.

For Noul use task="noul"; for score supply ordered criteria and optional
score_values. Tiny alone accepts streaming=True on one clip and reports one
decision per 160 ms step. A partial last step requires pad_final_chunk=True.
This file-based API is not a persistent microphone session.
