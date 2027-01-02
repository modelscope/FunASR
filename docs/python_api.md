# Python SDK: AutoModel

> **Only need native Fun-ASR-Nano transcription?** Start with [Transformers 5.17.0 or later](./transformers_native.md). It loads the separate `-hf` checkpoint without the FunASR toolkit. This page covers the `funasr.AutoModel` toolkit path; do not mix dependencies, parameters or output contracts.

[简体中文](python_api_zh.md) | [Installation](installation/installation.md) | [Model selection](model_selection.md)

`from funasr import AutoModel` runs models inside your Python process. It is not an HTTP client and does not implement the entire OpenAI API. This guide describes the implementation in this checkout, not every historical FunASR release or upstream checkpoint.

## Construction and Inference Are Different

`AutoModel(**kwargs)` resolves a model configuration, looks up its registered implementation, loads weights, and optionally constructs VAD, punctuation, and speaker models. `model.generate(input, input_len=None, progress_callback=None, **cfg)` runs those already-loaded components. Passing a new `model`, `vad_model`, or `device` to `generate()` is not a supported way to rebuild or move the pipeline; construct a separate instance.

The wrapper accepts `**kwargs`, not a universally validated parameter schema. A keyword being accepted does not mean the selected model uses it. Configuration files can override the fallback defaults below. See [AutoModel source](../funasr/auto/auto_model.py), the [registry](../funasr/register.py), [hub resolution](../funasr/download/download_model_from_hub.py), and [alias maps](../funasr/download/name_maps_from_hub.py).

### Construction Parameters

| Parameter | Source fallback | Meaning |
|---|---|---|
| `model` | Required | Hub alias, full model ID, or complete local model directory. Aliases are hub-specific, not version pins. |
| `hub` | `"ms"` | `"ms"`/`"modelscope"` or `"hf"`/`"huggingface"`. The special `"openai"` loader branch concerns Whisper loading, not HTTP API compatibility. |
| `model_revision` | ModelScope `"master"`, Hugging Face Hub default | Both generic loaders accept an explicit revision. Use a full commit SHA for reproducibility. See below for older releases. |
| `device` | `"cuda"` | E.g. `"cuda:0"` or `"cpu"`. Except for Jev, unavailable checked accelerator backends fall back to CPU; explicit `ngpu=0` does too. Fallback sets `batch_size=1`. |
| `ngpu` | `1` | Zero selects CPU. This is not a multi-GPU serving or sharding configuration. |
| `ncpu` | `4` | Positive CPU thread count; invalid values use the fallback and values below 1 clamp to 1. Sets process-wide PyTorch threads. |
| `vad_model`, `punc_model`, `spk_model` | `None` | Optional components, built once. Use `vad_model`, not the rejected typo `vda_model`. |
| `vad_kwargs`, `punc_kwargs`, `spk_kwargs` | `{}` | Component configuration dictionaries. Device, hub and CPU threads are inherited unless explicitly provided in the component dictionary. Device inherits the resolved ASR device (after fallback). Caller dictionaries are copied before defaults are applied. |
| `vad_model_revision`, `punc_model_revision`, `spk_model_revision` | Each hub’s default | Components resolve independently. These options override `model_revision` in the corresponding component dictionary. Components never inherit the ASR revision. |
| `spk_mode` | `"punc_segment"` | Use `"punc_segment"` or `"vad_segment"`. The validation also accepts legacy `"default"`, but the sentence-building branches do not implement it; do not select it. |
| `max_num_spks` | `15` | Construction-time positive integer cap on automatically inferred speakers, for both spectral and UMAP/HDBSCAN clustering. An explicit `preset_spk_num` takes precedence. |
| `disable_update` | `False` | Skip the PyPI version check. By default, AutoModel checks at most once per process and skips the check in offline mode. Model downloads are configured separately. |
| `disable_pbar` | `False` | Suppresses wrapper progress bars. |
| `trust_remote_code` | `False` in hub loaders | Opt-in to model-supplied requirements and code paths. Review the exact files and dependencies first. |

### Per-Call Parameters

| Parameter | Source fallback | Scope and limits |
|---|---|---|
| `input` | Required | Audio path, URL, waveform, supported audio bytes, or a list of inputs. Text models such as punctuation accept text. |
| `input_len` | `None` | The direct inference wrapper forwards it as `data_lengths` only for a single `data_type="fbank"` input; it is not a universal waveform-length control. |
| `progress_callback` | `None` | `callback(current, total)` after direct inference batches. VAD processing can forward it to component calls; it is not one global monotonic pipeline progress counter. |
| `batch_size` | `1` | Number of inputs per direct inference call. Actual model batch support varies. |
| `batch_size_s` | `300` | VAD-path batching budget in seconds, based on longest padded segment times segment count, not a hard file-duration limit. CPU VAD processing uses single-segment batches. |
| `batch_size_threshold_s` | `60` | VAD batching threshold for segment duration, not a VAD splitting setting. |
| `merge_vad` | `False` | Enables merging detected VAD regions for this call. |
| `merge_length_s` | `15` | Target length in seconds for merged VAD regions when `merge_vad=True`. A per-call value overrides the construction value. |
| `merge_max_gap_s` | `1.0` for Nano models, `None` otherwise | Longest pause in seconds that a merge may span. See [missing speech after a pause](#nano-merge-vad). |
| `cache` | No wrapper-managed session | Pass a caller-owned dictionary on every streaming call. It is not a hub/model download cache. |
| `sentence_timestamp` | `False` | Requests sentence records in the VAD pipeline; depends on available timestamps and punctuation, with limited VAD fallback. |
| `return_spk_res` | `True` | Includes clustered speaker results when VAD and a speaker model are configured. `False` does not avoid construction or segment embedding computation. |
| `preset_spk_num` | `None` | Optional speaker-count hint for the clustering backend. |
| `return_spk_center` | `False` | Adds `spk_embedding_center` when clustering runs. Array-valued output may need conversion before JSON serialization. |
| `return_raw_text` | `False` | Preserves pre-punctuation text where punctuation is applied; does not guarantee this field on every path. |

`generate()` restores saved construction configuration before merging call options. Repeat request-specific options on each call; do not rely on the previous call's language, batch settings, or hotwords. This configuration reset does not establish thread safety or reset every model attribute: for example, a speaker-mode fallback mutates `self.spk_mode`. Serialize access to a shared instance unless your own concurrency tests establish otherwise.

### Place submodels on separate devices

> **Version requirement:** This placement contract is included in [PyPI 1.4.16](https://pypi.org/project/funasr/1.4.16/), but not in 1.4.15. Run `python -m pip install -U funasr` to install a compatible release. See the [installation guide](installation/installation.md) for dependencies. For a source installation, use a checkout containing [PR #3706](https://github.com/modelscope/FunASR/pull/3706) (merge commit [4d8e087](https://github.com/modelscope/FunASR/commit/4d8e08748c9d7cc10f3e3a01f5f4b927a8948699)). Record the installed version and imported `funasr.__file__`, plus the commit for source checkouts; a source checkout's version string alone does not establish which fixes it contains.

For example, keep FSMN VAD and punctuation on CPU while ASR uses Apple Silicon MPS:

```python
model = AutoModel(
    model="paraformer-zh",
    device="mps",
    vad_model="fsmn-vad",
    vad_kwargs={"device": "cpu"},
    punc_model="ct-punc",
    punc_kwargs={"device": "cpu"},
)
results = model.generate(input="audio.wav")
```

`spk_kwargs={"device": "cpu"}` works the same way when a speaker model is configured.
Each model resolves unavailable-device fallback independently at construction.
The selected devices remain fixed across calls, including when shared runtime
options are merged. A `device` passed to `generate()` is ignored for placement;
it does not move loaded weights. Construct another `AutoModel` to change devices.
Other runtime options, such as `hotword` and `batch_size_s`, continue to be merged.
No internal model replacement or `ComputeScores` patch is needed.

## Local Files and Batching

Install the SDK using the [installation guide](installation/installation.md). The three examples below are standalone scripts with command-line arguments and require prepared local model snapshots and real audio. Their syntax and wrapper contracts are checked without downloading weights; they are not reported as full inference tests.

For this example, invoke the script with a local ASR directory followed by one or more audio paths, for example `python transcribe.py /models/paraformer recording.wav recording2.wav`. The checks fail before model construction if those paths do not exist.

```python
import argparse
from pathlib import Path
from funasr import AutoModel

parser = argparse.ArgumentParser()
parser.add_argument("model_dir")
parser.add_argument("audio", nargs="+")
args = parser.parse_args()
model_dir = Path(args.model_dir).expanduser().resolve(strict=True)
if not model_dir.is_dir():
    raise ValueError("model_dir must be a complete local model directory")
audio = [str(Path(path).expanduser().resolve(strict=True)) for path in args.audio]
model = AutoModel(model=str(model_dir), device="cpu", disable_update=True)
results = model.generate(input=audio, batch_size=1)
for result in results:
    print(result.get("key"), result.get("text", ""))
```

`batch_size=1` processes a list serially through direct inference; raise it only for a model that supports batching and after measuring memory use. `batch_size_s` has a different meaning and only controls the wrapper's VAD path. VAD segmentation is not incremental microphone streaming, and it does not guarantee unlimited recording length or bounded total memory.

Use a one-dimensional mono float32 waveform with a known sample rate. For models using the common audio loader, `fs` in `generate()` describes the array's source sample rate (fallback 16000); the model frontend supplies the target rate. Do not pass a stereo matrix or a list of numbers and assume it will be treated as one waveform: a Python list is normally a list of inputs. File decoding depends on the installed audio backends. For local audio decoding with `input_format="auto"`, scalar bytes and byte items in audio lists or tuples use the same `load_bytes` rules. The loader decodes recognized containers to the input rate specified by `fs` (default 16 kHz) before the frontend resamples the waveform. It interprets other bytes as int16 PCM without sample-rate metadata. Prefer a decoded array with an explicit rate for ambiguous inputs. See [audio loading](../funasr/utils/load_utils.py) and [byte-input tests](../tests/test_load_audio_bytes.py).

For known **mono signed 16-bit little-endian raw PCM**, explicitly bypass format detection:

```python
result = model.generate(input=pcm_bytes, input_format="pcm_s16le", fs=16000)
```

This option also applies to byte strings in a batch and to the VAD preprocessing path. It normalizes samples to float32 without invoking a container decoder; raw bytes can otherwise accidentally resemble a file header. It does not resample at byte-conversion time: use the actual source sample rate in `fs`. Do not select this format for WAV/MP3 file bytes, float PCM, other bit depths, big-endian samples, or interleaved stereo. A partial two-byte sample raises `ValueError`; assemble complete samples in the receiving layer. Streaming callers must still preserve their per-session `cache`, chunk settings, and final-chunk handling. This opt-in path avoids ambiguous probing, but does not diagnose every source of inference delays.

`prepare_data_iterator` also accepts manifests. A `.scp` line can be `utterance_id /path/to/audio.wav`; `.jsonl` records use `{"source": "/path/to/audio.wav", "key": "utterance_id"}`. `.json` is not parsed as an arbitrary JSON array by this iterator. Do not expose unrestricted paths or URLs directly to untrusted callers.

## How do I transcribe each side of a stereo call?

If a recorder stores one person on each channel, read the channels separately and pass the file's actual sample rate to `generate`. This keeps a short reply on the quieter channel separate from the other side. The labels L and R refer to channels. For two voices mixed onto one track, see [speaker diarization](#vad-timestamps-and-speakers).

[Preview the channels in SenseVoice Web](https://funaudiollm-sensevoice-web.static.hf.space/?demo=stereo) or save the [8 kHz stereo WAV](https://funaudiollm-sensevoice-web.static.hf.space/example/alternating.wav) as `call.wav`. The [sample](https://github.com/QwenAudio/SenseVoice/blob/main/web/README.md#sample-credits) uses one voice alternating left, right, left. The preview includes saved captions. The Python example runs Fun-ASR-Nano on CPU and downloads weights on first use. After [setting up PyTorch and torchaudio](installation/installation.md), run `python -m pip install -U funasr soundfile`. The [array sample rate fix](https://github.com/modelscope/FunASR/pull/4322) is included in the PyPI package.

```python
import soundfile as sf
from funasr import AutoModel

audio, rate = sf.read("call.wav", dtype="float32", always_2d=True)
if audio.shape[1] != 2:
    raise ValueError("Expected a two-channel file")

model = AutoModel(model="FunAudioLLM/Fun-ASR-Nano-2512", device="cpu", disable_update=True)
for label, channel in zip(("L", "R"), audio.T):
    row = model.generate(input=channel.copy(), fs=rate)[0]
    print(label, row.get("text", ""))
```

Expect the first and third phrases on L and the middle phrase on R. This prints one transcript per channel. For time-ordered subtitles, choose **Both separately** in the browser or use [the local CLI with `--split-channels`](cli.md#stereo-calls).

## What does an audio decision return?

[Deploy Jev-Tiny on CPU](https://www.funasr.com/en/deploy/qwen-audio-jev.html) and follow the [four-second AutoModel example](../examples/qwen_audio_jev/README.md#jev-cpu). Set `device="cpu"` and point `jev_checkpoint` at the local Tiny directory. Pass a request dictionary to `generate`. If you request an unavailable CUDA device, Jev raises an error.

The CLI returns `answers` directly. In FunASR, `rows[0]["key"]` identifies the request and `rows[0]["decision"]["answers"]["instrument_family"]["choice"]` gives the instrument. For repeated batches, see the [single-GPU vLLM guide](../examples/qwen_audio_jev/README.md#jev-vllm).

## VAD, Timestamps, and Speakers

Run this pipeline example with **ASR, VAD, punctuation, speaker directories, then audio**, in that order. It is intended for a compatible local Paraformer/SeACo-Paraformer, FSMN-VAD, CT-Transformer punctuation, and CAM++ setup, not every model combination.

```python
import argparse
from pathlib import Path
from funasr import AutoModel

parser = argparse.ArgumentParser()
path_args = ("asr_dir", "vad_dir", "punc_dir", "spk_dir", "audio")
for name in path_args:
    parser.add_argument(name)
parser.add_argument("--speakers", type=int, help="Known number of speakers")
args = parser.parse_args()
if args.speakers is not None and args.speakers < 1:
    parser.error("--speakers must be a positive integer")
paths = {name: Path(getattr(args, name)).expanduser().resolve(strict=True)
         for name in path_args}
if not all(paths[name].is_dir() for name in ("asr_dir", "vad_dir", "punc_dir", "spk_dir")):
    raise ValueError("All model arguments must be complete local directories")
model = AutoModel(
    model=str(paths["asr_dir"]),
    vad_model=str(paths["vad_dir"]),
    punc_model=str(paths["punc_dir"]),
    spk_model=str(paths["spk_dir"]),
    max_num_spks=5,
    spk_mode="punc_segment",
    device="cpu",
    disable_update=True,
)
for result in model.generate(input=str(paths["audio"]), return_spk_res=True,
                             preset_spk_num=args.speakers):
    print(result.get("text", ""))
    for sentence in result.get("sentence_info", []):
        print(sentence.get("start"), sentence.get("end"),
              sentence.get("spk"), sentence.get("text", ""))
```

With `vad_model` configured, the wrapper detects regions, sorts them by duration for ASR batching, restores their order, and offsets timestamps to the original recording. Generic speaker clustering runs in this VAD path; setting only `spk_model` does not add diarization to direct inference. `punc_segment` needs usable punctuation and timestamps; missing punctuation or timestamp fields can change the mode to `vad_segment`. VAD boundaries are speech-region boundaries, not necessarily speaker changes. Labels such as `spk=0` are anonymous within a result, not verified identities or stable IDs across recordings.

`AutoModel(..., max_num_spks=5)` limits automatic counting to at most five speakers. The default cap is 15. For 2,048 or more embeddings, the backend merges clusters above the cap by centroid cosine similarity and preserves noise labels. A cap below the actual speaker count can merge different people. A known count passed via `preset_spk_num` takes precedence.

Passing `max_num_spks` inside `spk_kwargs` or `spk_kwargs["cb_kwargs"]` raises `TypeError`; the top-level argument is its only configuration entry point. Other clustering options, such as `merge_thr`, remain in `spk_kwargs["cb_kwargs"]`.

For `sentence_timestamp=True` without speakers, the current wrapper can return VAD-aligned sentence records when both punctuation and token timestamps are absent, or when punctuation/timestamp lengths fail alignment. Other combinations can return an empty `sentence_info`, including timestamps present but no punctuation result. This flag does not create a forced aligner.

If the number of punctuation IDs still differs from the number of token timestamps after alignment, `punc_segment` assigns a speaker to each VAD segment containing text. The top-level `text` keeps its punctuation. Each `sentence_info` entry uses the ASR text for that segment, timed from its first to last token or by the VAD interval when no token times are available.

### Why does a short conversation have only one speaker label?

If you know two people spoke, save the example as `speakers.py` and supply `--speakers 2`. Replace all five paths with local files and directories. Omit the option to estimate the count automatically.

```bash
python speakers.py ./asr ./vad ./punc ./campp ./call.wav --speakers 2
```

The script passes `preset_spk_num=2` to `generate()` for this recording. Changing the constructor's `max_num_spks` to 2 only caps the automatic estimate. In this checkout the [clustering backend](../funasr/models/campplus/cluster_backend.py) chooses a method by the number of speaker embeddings. [CAM++](../funasr/models/campplus/utils.py) uses 1.5-second windows with a 0.75-second step within each detected speech region. File duration alone cannot tell you the count.

| Embeddings | Automatic | Requested count of two |
|---|---|---|
| 2–19 | One group | K-means, K = 2 |
| 20–2,047 | Spectral clustering estimates the count | Spectral clustering, K = 2 |
| 2,048 or more | UMAP and HDBSCAN | K-means, K = 2 |

One embedding cannot separate two speakers. Even with two groups, each sentence gets just one `spk` value based on total overlap. If a single sentence spans both voices, inspect its start and end times before interpreting a single label. For older installations, check [short recordings](https://github.com/modelscope/FunASR/pull/4079) and [long recordings with UMAP 0.6.0](https://github.com/modelscope/FunASR/pull/3909).

<a id="nano-merge-vad"></a>
### What if Nano misses speech after a pause?

Save the recording as `call.wav`. First disable merging and inspect the start and end times in milliseconds and the text for each region. This works with the 1.5.0 release too.

```python
from funasr import AutoModel

model = AutoModel(model="FunAudioLLM/Fun-ASR-Nano-2512", vad_model="fsmn-vad", device="cpu")
result = model.generate(input="call.wav", merge_vad=False, sentence_timestamp="vad")[0]
for region in result.get("sentence_info", []):
    print(region["start"], region["end"], region["text"])
```

If both sentences appear separately but one disappears when merged, decoding may have stopped at the pause. Reformatting the subtitles cannot recover missing words. If VAD found only one region, disabling merging will still give you one region.

**On the main branch** ([issue #3702](https://github.com/modelscope/FunASR/issues/3702)), `merge_vad=True` keeps speech on either side of a VAD gap longer than one second separate for Nano and MLT-Nano. Shorter gaps remain eligible for merging under `merge_length_s`. Pass `merge_max_gap_s=0.5` to `generate()` for a half-second limit, or `None` to restore length-only merging. Merging stays off by default. PyPI 1.5.0 has no gap limit.

### Result Fields

`generate()` returns a Python `list` of model-result dictionaries, not an OpenAI response object. Do not assume every model produces every field. With a VAD model, each input keeps one result: when no speech is detected, or the detected speech decodes to no text, the result is `{"key": ..., "text": "", "timestamp": []}`.

| Field | Meaning |
|---|---|
| `key` | Input identifier, often a file stem or manifest key. Random keys are generated in other cases; they are not guaranteed globally unique. |
| `text` | Decoded text. May contain model-specific rich tags; it is not necessarily plain display text. |
| `timestamp` | When produced by the ASR paths described here: token/word/character interval pairs `[[start_ms, end_ms], ...]`. Granularity and availability depend on model/checkpoint. |
| `timestamps` | Nano's CTC-backed alignment can produce dictionaries with `token`, `start_time`, `end_time` in **seconds**. VAD merging offsets these and can also add millisecond `timestamp` pairs. |
| `sentence_info` | Pipeline sentence dictionaries with `start`/`end` in **milliseconds**, `text`, optional `timestamp`, and `spk` when speaker assignment runs. Some paths also include `sentence`. |
| `raw_text` | Optional pre-punctuation text, not a guaranteed untouched copy after all possible processing. |
| `value` | A standalone VAD model's speech intervals, not ASR text. Online VAD can emit incomplete boundaries; follow that model's streaming protocol. |

Additional fields such as `words`, `ctc_timestamps`, or speaker embeddings are model-specific. Do not relabel SDK milliseconds as service seconds without conversion. See [timestamp regression tests](../tests/test_paraformer_timestamp_contract.py) and the model sources below.

### Consuming SenseVoice Alignment

For this toolkit's SenseVoice path, request `output_timestamp=True` in `generate()`. Pair the returned `words` with `timestamp` in **milliseconds**. These are model alignment units: English subwords can merge into words, while other languages can retain character units. Neither the raw rich-tagged text nor `rich_transcription_postprocess(text)` is a character-by-character index into the timestamps. Display postprocessing and text replacements do not realign audio.

For Korean, SenseVoice can return several pieces for one space-separated word, such as `접`, `시`, `의` for `접시의`. Pass `merge_korean_subwords=True` to `generate()` to join a Hangul piece to the preceding Hangul piece of the same word. Each joined unit keeps the first start and the last end. A `▁` marker, punctuation, digits and other scripts still start a new unit, so `4위` stays `4`, `위`. The default is `False`, which keeps the units above.

Use this helper on each result that has alignment fields. The length check prevents silent truncation; missing fields require explicit application handling, not invented timestamps.

```python
def sensevoice_word_intervals(result):
    words, timestamps = result.get("words"), result.get("timestamp")
    if words is None or timestamps is None:
        raise ValueError("This result has no word/timestamp alignment")
    if len(words) != len(timestamps):
        raise ValueError("Word/timestamp count mismatch")
    return [
        {"word": word, "start_ms": start_ms, "end_ms": end_ms}
        for word, (start_ms, end_ms) in zip(words, timestamps)
    ]
```

Call `sensevoice_word_intervals(result)` for a dictionary from `model.generate(..., output_timestamp=True)`. Empty aligned lists return an empty list; a no-speech result without `words` raises instead. Keep display-text cleanup separate from the aligned sequence.

A fixed-checkpoint check on FunASR 1.4.15 produced 242 paired units for the public Chinese sample with ITN and 217 without ITN. An English sample had 84 display characters but 16 paired units. These results illustrate the consumption contract, not timestamp precision, transcription accuracy or a fix for every special-symbol case. See the [reproducible inputs and boundaries](https://github.com/QwenAudio/SenseVoice/issues/215#issuecomment-5615363096). This is not native Nano Transformers output and does not add speaker identity.

## Language, Hotwords, and Alignment Are Model-Specific

| Implementation | Runtime controls in this checkout |
|---|---|
| [SeACo-Paraformer](../funasr/models/seaco_paraformer/model.py) | `hotword` (singular), fallback `None`: a whitespace-separated string, local `.txt` path, or supported URL. This parser expects a string, not Nano's list form. The `paraformer-zh` ModelScope alias maps to this implementation's checkpoint. |
| [Paraformer](../funasr/models/paraformer/model.py) | `pred_timestamp` takes precedence when supplied; otherwise `output_timestamp` falls back to `False`. A checkpoint's saved options may enable timestamps. Do not generalize one Paraformer variant's hotword/timestamp behavior to all variants. |
| [SenseVoice](../funasr/models/sense_voice/model.py) | `language="auto"`; language tokens include `zh`, `en`, `yue`, `ja`, `ko`. Unknown hints fall back to the auto token. `use_itn=False`; explicit `text_norm` overrides it. `output_timestamp=False`; enabling it uses this implementation's CTC alignment path. Generic decoder hotwords are not consumed here. |
| [Fun-ASR-Nano](../funasr/models/fun_asr_nano/model.py) | `hotwords=[]` (plural, list of strings), `language=None`, `itn=True`. Language is inserted into a text prompt, not normalized through the SenseVoice token table. CTC timestamps depend on loaded components and complete checkpoint weights, not just an output flag. |
| [Qwen3-ASR adapter](../funasr/models/qwen3_asr/model.py) | `language=None`; `auto` becomes `None`, and implemented ISO aliases such as `zh`/`en` map to full language names. `context=""` is the contextual prompt, not `hotword`. `return_time_stamps=False` or `output_timestamp=False`; either enables a request for timestamps, but a `forced_aligner` must have been configured at construction. Without it, the adapter warns and skips timestamps. |

These are control conventions, not promises of language coverage, accuracy, or identical checkpoint contents across hubs. Nano disables CTC output when required tensors are missing; see [checkpoint validation](../funasr/models/fun_asr_nano/checkpoint_utils.py). MOSS-Transcribe-Diarize is a third-party **OpenMOSS** model with native joint transcription/diarization and a separate schema/dependency path: use the [MOSS guide](moss_transcribe_diarize.md), not the external VAD/CAM++ example above.

### Text-Level Hotword Correction

The wrapper also supports `postprocess_hotwords` (string/list/dict) and `postprocess_hotword_file` in `generate()`. Explicit mappings can use `{"wrong": "right"}` or a file line `wrong=>right`. `postprocess_hotword_threshold=0.85`, `postprocess_hotword_fuzzy=True`, and `return_postprocess_hotword_matches=False` are the fallbacks. Fuzzy matching may require `pypinyin` and `rapidfuzz`; setting `postprocess_hotword_fuzzy=False` selects explicit replacement only.

This runs **after decoding**, updates text and sentence text, and intentionally leaves timestamps aligned to the original recognition. It neither biases the acoustic decoder nor re-aligns replacements. Inspect replacement details before using corrected text for word-level subtitles. Pass these options per call: `generate()` sends its `cfg`, not the construction defaults, to this postprocessor. See [implementation](../funasr/utils/postprocess_hotwords.py) and [tests](../tests/test_postprocess_hotwords.py).

## Streaming Cache Lifecycle

The following example is specifically for the local **Paraformer streaming** checkpoint, not an offline ASR model made streaming by `cache={}`. Invoke it with the model directory and a nonempty mono 16 kHz audio file. It follows the [upstream repository demo](../examples/industrial_data_pretraining/paraformer_streaming/demo.py) and [streaming implementation](../funasr/models/paraformer_streaming/model.py).

```python
import argparse
from pathlib import Path
import soundfile as sf
from funasr import AutoModel

parser = argparse.ArgumentParser()
parser.add_argument("model_dir")
parser.add_argument("audio")
args = parser.parse_args()
model_dir = Path(args.model_dir).expanduser().resolve(strict=True)
if not model_dir.is_dir():
    raise ValueError("model_dir must be a complete local streaming model directory")
speech, sample_rate = sf.read(args.audio, dtype="float32")
if sample_rate != 16000 or speech.ndim != 1 or len(speech) == 0:
    raise ValueError("Expected nonempty mono 16 kHz audio")
model = AutoModel(model=str(model_dir), device="cpu", disable_update=True)
chunk_size = [0, 10, 5]
stride = chunk_size[1] * 960
cache = {}
for start in range(0, len(speech), stride):
    end = min(start + stride, len(speech))
    result = model.generate(
        input=speech[start:end], cache=cache, is_final=end == len(speech),
        chunk_size=chunk_size, encoder_chunk_look_back=4,
        decoder_chunk_look_back=1, batch_size=1,
    )
    print(result)
```

For this implementation, `chunk_size` falls back to `[0, 10, 5]` and `is_final` to `False`. The middle value times 960 gives the input stride: 9600 samples at 16 kHz is 600 ms. Both `encoder_chunk_look_back` and `decoder_chunk_look_back` default to **0** in source; **4** and **1** above are explicit demo settings, not wrapper defaults.

Create a new `cache={}` per stream, pass the same dictionary on every ordered chunk, keep chunk/look-back settings fixed, and set `is_final=True` on the last chunk to flush buffered state. Paraformer streaming currently reinitializes its cache after finalization; discard it anyway when ending, cancelling, or starting a different stream. Do not share caches across recordings or simultaneous users. Keep `batch_size=1`: this implementation asserts one waveform per call. Returned text is for the decoded chunks in that call, not a guaranteed cumulative transcript; retain outputs in the application and join them as they are, because a chunk that starts a new English word begins with the space in front of it. WebSocket session protocols and server-side buffering are separate from this dictionary lifecycle.

## Reproducibility and Offline Use

1. Pin the SDK version/commit and dependency versions separately from model artifacts. Record the hub, full model ID, resolved upstream revision, configuration, and weight hashes for ASR and every auxiliary model. An alias or moving `master` is not a reproducible pin.
2. The generic loaders in this source tree forward `model_revision` to ModelScope and Hugging Face. With `hub="hf"`, omitting the revision calls `snapshot_download(model)`. A branch, tag or full commit SHA calls `snapshot_download(model, revision=model_revision)`. An explicit `"master"` requests a branch named master. Older releases may ignore the revision. To reproduce across releases, download a pinned snapshot first and pass its local directory. Check adapters with their own loading logic separately.
3. For offline operation, prepare and verify complete local snapshots while online, including tokenizer/frontend files, configuration, weights, nested encoders/LLMs, and optional aligners. Pass existing local directories for all components. Local paths bypass generic hub resolution, but nested model code can still contact services or need missing dependencies; test under an actual network restriction.
4. `disable_update=True` only skips the package update check. `check_latest=False` is not an offline guarantee, and these generic helpers do not provide a universal `local_files_only` switch. URL audio and URL hotword inputs still require network access. Cached hub aliases may still trigger hub requests. In this checkout, set `FUNASR_MODELSCOPE_LOCAL_ONLY=1` in the backend process to use only cached ModelScope snapshots by ID or alias. Preload the main and auxiliary models with the same revision and cache location. Pair it with `disable_update=True`. This setting leaves Hugging Face, custom adapters, remote code and URL inputs unchanged. See [the LocalAI example](localai.md) for the two-model setup and a workaround for 1.4.29.
5. Keep `trust_remote_code=False` unless audited model code requires otherwise. ModelScope's generic loader can import `remote_code` (default `"model"`) when trusted; both generic hub loaders can install a model's `requirements.txt` when trusted, while their code-import behavior is not identical. A local snapshot is not automatically safe code.

The FunASR software is [MIT-licensed](../LICENSE); model weights, datasets, third-party adapters, and dependencies can have different licenses. Review the selected model's own license and usage conditions before redistribution or deployment.

## SDK and Service Boundaries

| Interface | Contract to use |
|---|---|
| Python `AutoModel` | In-process model configuration, waveform inputs, streaming dictionaries, and model-specific Python results described here. No `base_url`, API key, or HTTP `response_format` contract. |
| `funasr-server` | Packaged [CLI](../funasr/bin/server.py) creates [the server app](../funasr/bin/_server_app.py). Its `/v1/audio/transcriptions` endpoint is an OpenAI-style speech subset; `/asr` is a separate service-specific endpoint. Form fields, defaults, units, and speaker behavior belong to that server, not `generate()`. |
| Example OpenAI-compatible server | [The example server](../examples/openai_api/server.py) is a different implementation from the packaged app. Use its [OpenAPI reference](../examples/openai_api/OPENAPI.md), [client recipes](../examples/openai_api/CLIENTS.md), and [security/gateway guide](../examples/openai_api/SECURITY.md), then compare the deployed server's live `/openapi.json`. Do not assume their defaults or response fields are identical. |
| vLLM | `AutoModelVLLM`, FunASR's model-specific services, and native `vllm serve` are distinct entry points. Neither the SDK's `cache` nor a transcription HTTP endpoint proves realtime-session compatibility. Follow the [vLLM guide](vllm_guide.md) for the chosen route and checkpoint format. |
| Qwen-Audio-Jev split engine | Pass a decision dictionary or list of dictionaries to `AutoModelVLLM.generate(inputs, key=..., jev_base_dir=...)`. Each row contains `key` and `decision`. The [Jev batch example](../examples/qwen_audio_jev/README.md#jev-vllm) shows how to read the answer to a Choice question. |
| llama.cpp / GGUF | Separate C++ executables and GGUF artifacts, not the Python `AutoModel` kwargs or result schema. Use the [runtime guide](../runtime/llama.cpp/README.md). VAD alone is not speaker diarization. |

The [Hydra inference entry point](../funasr/bin/inference.py) constructs `AutoModel` from configuration and calls `generate()`; it does not turn every CLI/config key into an HTTP form field. Before exposing any service, enforce authentication, TLS, upload limits, timeouts, and access restrictions at the appropriate boundary. A placeholder OpenAI-client API key is not access control.
