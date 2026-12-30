# FunASR Agent 연동

[English](agent_integration.md) | [中文](agent_integration_zh.md) | [日本語](agent_integration_ja.md)

애플리케이션에 필요한 인터페이스를 선택하세요. HTTP 파일 전사, 로컬 MCP 도구,
데스크톱 녹음, 로컬 자막 파이프라인은 지원 모델, 옵션, 반환 필드가 모두 같지 않습니다.
프로세스 안에서 직접 추론하려면 [Python SDK(영문)](python_api.md)를 사용하세요.

Python으로 음성 에이전트를 개발한다면 HTTP 서버를 시작하지 않고 [Pipecat으로 로컬 전사](#pipecat)를 실행할 수 있습니다. [LiveKit Agents에서 응답 시점 결정하기](#livekit-agents).

[LangChain으로 녹음에서 키워드 찾기](#langchain)

## HTTP 서버

**터미널 1 · HTTP 서버 설치.** 빈 디렉터리에서 POSIX 셸을 엽니다. PyPI 패키지에 `funasr-server`가 포함되어 있습니다.
이미 PyTorch와 torchaudio가 함께 작동하는 환경이라면 `pip install funasr` 줄부터 시작하세요.
CUDA를 사용하려면 [설치 가이드(영문)](installation/installation.md)에서 호환되는 패키지를 확인하세요.

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install torch torchaudio
python -m pip install funasr fastapi uvicorn python-multipart
python -m pip check
```

CPU에서 SenseVoice를 시작합니다. 처음 실행하면 음성 인식 모델과 음성 구간 탐지 모델을 다운로드합니다.
클라이언트를 테스트하는 동안 이 터미널을 열어 두세요.

```bash
funasr-server --host 127.0.0.1 --device cpu --model sensevoice --port 8000
```

**CUDA로 시작하려면** 터미널 1의 CPU 서버를 중지한 뒤 같은 포트를 사용하세요.

```bash
funasr-server --host 127.0.0.1 --device cuda --model sensevoice --port 8000
```

- 파일 업로드에는 `/v1/audio/transcriptions`를 사용합니다.
- 실행 중인 서비스의 스키마는 `/openapi.json`에 있습니다.
- Swagger UI는 `/docs`에 있습니다. 이 경로는 FunASR 웹사이트의 문서 디렉터리가 아닙니다.

상태 확인이나 모델 목록 응답이 성공해도 대상 모델의 실제 전사가 성공했다는 뜻은 아닙니다.

패키지의 `funasr-server`와 [예제 HTTP 서버(영문)](../examples/openai_api/README.md#api-contract)는
기본값, 별칭, 응답 스키마가 다릅니다. 시작할 때뿐 아니라 요청에도 `model`을 지정하세요.
영어 음성을 전사하려면 `/v1/models` 목록에 `paraformer-en`이 있는지 확인하고 선택하세요.
사용자 지정 모델은 적절한 `--hub`와 `--model-path`로 설정하고 요청에는 `model="custom"`을 사용하세요.
임의의 모델 ID가 자동으로 `--model`의 내장 별칭이 되는 것은 아닙니다.

SenseVoice의 HTTP 표시 텍스트에서는 리치 태그가 제거됩니다.
이 서비스는 감정이나 이벤트를 전용 필드로 반환하는 API가 아닙니다.
기본 Fun-ASR-Nano는 중국어·영어·일본어 및 중국어 방언·지역 억양의 평가 경로이고,
31개 언어를 다루는 Fun-ASR-MLT-Nano는 **별도 checkpoint**입니다.
기본 Nano의 범위가 한국어 지원을 뜻하지 않으며, HTTP 인터페이스만으로 타임스탬프를 보장할 수도 없습니다.
[모델 선택](model_selection_ko.md)과 [배포 방식](deployment_matrix_ko.md)에서 실제 경로를 확인하세요.

[MOSS-Transcribe-Diarize(영문)](moss_transcribe_diarize.md)는 OpenMOSS가 제공하는 제3자 모델이며
별도의 배포 요건이 있습니다. 네이티브 화자 라벨은 녹음 내 익명 라벨이지 실제 인물의 신원이 아닙니다.
외부 VAD나 외부 화자 모델이 필요하지 않으므로 해당 단계를 추가하지 마세요.
모든 클라이언트가 모델의 전체 출력을 표시한다고 가정해서도 안 됩니다.

로컬 서버는 아래 SDK의 임시 API 키를 인증하지 않습니다.
네트워크에 공개하기 전에 [보안 가이드(영문)](../examples/openai_api/SECURITY.md)에 따라
TLS, 인증, 업로드 크기 제한, 요청 속도 제한을 추가하세요. CORS는 인증이 아닙니다.

## SDK와 curl

**터미널 2 · 실제 음성 전사 확인.** 같은 디렉터리에서 서버를 확인하고 공개된 표준 중국어 음성을
`sample.wav`로 다운로드합니다. 같은 이름의 파일을 덮어씁니다. 마지막 요청은 음성을 로컬 서버로 보냅니다.

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
```

```bash
curl -fsSL https://isv-data.oss-cn-hangzhou.aliyuncs.com/ics/MaaS/ASR/test_audio/asr_example_zh.wav -o sample.wav && \
curl -fsS http://127.0.0.1:8000/v1/audio/transcriptions \
  -F file=@sample.wav \
  -F model=sensevoice \
  -F response_format=verbose_json
```

응답의 `text`에 `欢迎大家来体验达摩院推出的语音识别模型` 같은 문장이 표시됩니다. 문장 부호는 달라질 수 있습니다.
서버가 SenseVoice를 미리 로드했더라도 요청에 `model=sensevoice`를 지정하세요.
자신의 녹음을 사용하려면 `@sample.wav`의 파일 이름을 바꾸고 마지막 요청만 실행하세요.

기존 환경을 사용하는 경우 각 터미널에서 해당 환경을 활성화하고 아래의 `. .venv/bin/activate`는 건너뛰세요.

터미널 2에서 같은 환경을 활성화하고 OpenAI 클라이언트를 설치합니다. 앞에서 받은 `sample.wav`로 같은 요청을 Python에서 보냅니다.

```bash
. .venv/bin/activate
python -m pip install openai
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-development")
with open("sample.wav", "rb") as audio:
    result = client.audio.transcriptions.create(
        model="sensevoice",
        file=audio,
        response_format="verbose_json",
    )
print(result.text)
for segment in getattr(result, "segments", []):
    print(segment)
```

SenseVoice에서 `verbose_json`을 지정하면 VAD에 발화 구간을 요청합니다. 화자 분리나 리치 태그 복구는 수행하지 않으며
단어 단위 시각이나 정렬도 보장하지 않습니다. 예제 서버는 `sentence_info`를 구간으로
변환하고, 해당 정보가 없으면 빈 목록을 반환합니다. 패키지 서버는 대략적인 대체 구간을 만들 수 있습니다.
두 서버 모두 구간 시각과 녹음 길이 `duration`을 초 단위로 반환합니다. 길이를 알 수 없으면 0을 반환합니다.
예제 서버의 추론 시간은 `inference_time`으로 확인하세요.
시각을 사용하기 전에 [클라이언트 응답 계약(영문)](../examples/openai_api/CLIENTS.md#response-formats)을 확인하세요.
`json`과 `text`는 더 단순한 응답 형식입니다.
`spk=true` 화자 처리는 패키지 API에 속하며 예제 서버의 요청 스키마에는 없습니다.
[화자 라벨과 신원 식별의 차이(영문)](speaker_emotion.md)도 참고하세요.

## 워크플로 연동

Dify/n8n 등의 HTTP 노드에서 전사 엔드포인트로 `POST` multipart 요청을 보냅니다.
바이너리 파일 필드 이름은 `file`이고 텍스트 필드는 `model`과 `response_format`입니다.
`file` 필드에 오디오 URL을 넣는 것은 오디오 바이트를 업로드하는 것과 다릅니다.
컨테이너 안의 `localhost`는 FunASR 호스트가 아니라 해당 컨테이너 자신을 가리킵니다.
의도한 게이트웨이를 통해 접근 가능한 서비스 주소를 설정하세요.

- [Dify, n8n, webhook worker(영문)](../examples/openai_api/WORKFLOWS.md): 요청 연결 예제.
- [JavaScript / TypeScript(영문)](../examples/openai_api/JAVASCRIPT.md): SDK 및 multipart 클라이언트.
- [Postman(영문)](../examples/openai_api/POSTMAN.md)과 [스모크 테스트](../examples/openai_api/smoke_test.py): 배포된 엔드포인트 확인.
- [Gradio(영문)](../examples/openai_api/GRADIO.md): 브라우저 업로드 및 마이크 입력.
- [OpenAPI(영문)](../examples/openai_api/OPENAPI.md): 저장소 예제 스키마와 실행 중인 패키지 서비스 스키마의 차이.

이 요청 및 응답 범위에 맞춰 호스트 프레임워크에 전사 도구를 등록하세요.
URL worker 예제는 완전한 보안 기능을 갖춘 다운로더가 아닙니다.
신뢰할 수 없는 URL을 받기 전에 목적지 허용 목록, 사설 네트워크 접근 차단,
리디렉션 검증, 크기 제한과 타임아웃을 추가하세요.
워크플로 필드 표가 두 서버 모두에 그대로 적용된다고 가정하지 말고 위의 응답 계약을 사용하세요.
이 예제는 모든 프레임워크 버전의 연동이 검증되었다는 증거나 임의의 URL이 안전하다는 보장이 아닙니다.

## MCP 서버

**저장소 스크립트를 사용할 때만 필요합니다.** 아래 MCP, 데스크톱 음성 입력, 자막 예제에는 소스가 필요합니다.
`.venv`가 있는 디렉터리에서 최신 예제를 한 번 내려받고 커밋 ID를 기록하세요.
이미 저장소가 있다면 환경을 활성화하고 저장소 루트로 이동해 스크립트를 실행하세요.

```bash
. .venv/bin/activate
git clone --depth 1 https://github.com/modelscope/FunASR.git FunASR-agent
cd FunASR-agent
git rev-parse HEAD
```

```bash
python examples/mcp_server/funasr_mcp.py
```

전사 전에 설치 가이드에 따라 PyTorch와 호환되는 오디오 특징 추출 백엔드를 준비하세요.
툴킷 설치나 MCP 핸드셰이크 성공만으로 모델 실행이 검증되지는 않습니다.
이 스크립트에는 추가 MCP SDK 패키지가 필요하지 않습니다.
MCP 클라이언트가 HTTP가 아닌 stdio로 스크립트를 시작합니다.
준비된 Python 환경과 체크아웃의 절대 경로를 설정하세요.

```json
{
  "mcpServers": {
    "funasr": {
      "command": "/path/to/.venv/bin/python",
      "args": ["/path/to/FunASR-agent/examples/mcp_server/funasr_mcp.py"],
      "env": {
        "FUNASR_DEVICE": "cpu",
        "FUNASR_MODEL": "iic/SenseVoiceSmall"
      }
    }
  }
}
```

`transcribe_audio`는 서버에서 볼 수 있는 기존 로컬 `audio_path`를 받습니다.
컨테이너에 읽기 전용으로 마운트된 경로도 사용할 수 있지만 URL이나 실시간 스트림은 받지 않습니다.
첫 호출에서 가중치를 다운로드하고 로드할 수 있습니다.
언어 힌트는 `auto`, `zh`, `yue`, `en`, `ja`, `ko`입니다.
`FUNASR_MODEL`을 바꾸어도 도구 스키마가 바뀌지 않으며 다른 모델이 해당 VAD 경로와 호환된다는 보장도 없습니다.

결과는 MCP `content`의 `type=text`로 형식화되며 선택적으로 구간 정보를 포함합니다.
HTTP 응답 객체가 아닙니다. 최상위 전사 텍스트에서 리치 태그를 제거하지만,
선택적 구간 텍스트는 모델 출력에서 복사합니다.
`FUNASR_DEVICE`의 기본값은 `cpu`, `FUNASR_MODEL`의 기본값은 `iic/SenseVoiceSmall`입니다.
[MCP 소스와 컨테이너 설정](../examples/mcp_server/README.md)에서 클라이언트 설정과 마운트 방법을 확인하세요.
어시스턴트와 서버가 접근할 수 있는 파일을 제한해야 합니다. 로컬 도구 자체가 파일 시스템 권한 경계는 아닙니다.

## LangChain

Python 3.12와 [PyTorch, torchaudio](installation/installation.md)를 준비하고 [FunASR](https://github.com/modelscope/FunASR) 저장소 루트에서 영어 예제를 실행하세요. 처음 실행할 때 ModelScope에서 약 940 MB를 다운로드합니다. API 키나 서버가 필요 없습니다.

```bash
python -m pip install funasr langchain-core
python examples/langchain/search_audio.py --query gold
```

CPU에서 `gold`가 포함된 발화 구간은 0.80초부터 7.16초까지였습니다. `--audio meeting.wav`를 추가하고 검색어를 바꾸면 직접 녹음한 파일을 검색할 수 있습니다. [LangChain 문서와 검색 도구](https://github.com/modelscope/FunASR/tree/main/examples/langchain)를 재사용하면 전사를 반복하지 않고 검색할 수 있습니다. 시간은 발화 구간 전체를 나타냅니다.

## LiveKit Agents

사용자가 문장 중간에 잠깐 멈추면 조금 더 기다려야 할 수 있습니다. [LiveKit Agents](https://github.com/livekit/agents)에서 Jev-Tiny를 사용하면 CPU에서 음성만으로 발화 종료 여부를 판단할 수 있습니다. 기존 음성 인식 서비스는 그대로 사용하세요.

[Tiny CPU 환경과 가중치](https://github.com/QwenAudio/Qwen-Audio-Jev#try-tiny-on-cpu)를 준비한 뒤 **Qwen-Audio-Jev** 저장소의 루트에서 실행합니다. 방을 만들거나 마이크 또는 API 키를 준비할 필요가 없습니다.

```bash
python -m pip install '.[hf]' livekit-agents livekit-plugins-silero
python examples/tasks/turn_completion/livekit_turn.py --checkpoint checkpoints/jev-tiny
```

두 녹음 끝에 똑같이 200밀리초의 무음을 추가했습니다. CPU 실행 예시에서 샘플 4의 점수는 0.124(`wait`), 샘플 1은 0.998(`reply`)이었습니다. `--audio my.wav`를 추가하면 7.8초 이하의 16 kHz 모노 PCM16 WAV를 시험할 수 있습니다.

[AgentSession 연동 예시](https://github.com/QwenAudio/Qwen-Audio-Jev/blob/main/examples/tasks/turn_completion/README.md#livekit-agents)에서는 로컬 VAD로 멈춤을 감지하고 점수가 낮으면 더 오래 기다립니다. 점수 계산이 실패하거나 제한 시간을 넘기면 기존 VAD 설정을 따릅니다.

## Pipecat

[Pipecat](https://docs.pipecat.ai/api-reference/server/services/stt/funasr)에서 같은 Python 프로세스의
[SenseVoiceSmall](https://github.com/QwenAudio/SenseVoice)을 호출해 발화 단위로 전사합니다.
이 CPU 예제에는 마이크와 HTTP 서버가 필요하지 않습니다. Python 3.11 이상을 사용하세요.
처음 실행하면 Hugging Face에서 영어 녹음을 포함해 약 944 MB의 파일을 다운로드합니다.

```bash
python -m pip install "pipecat-ai[funasr]" torchaudio soundfile huggingface_hub
python -m pip check
```

다음 코드를 `transcribe.py`로 저장하고 `python transcribe.py`를 실행하세요.

```python
import asyncio
from pathlib import Path

import soundfile as sf
from huggingface_hub import snapshot_download
from pipecat.audio.utils import create_file_resampler
from pipecat.frames.frames import ErrorFrame, TranscriptionFrame
from pipecat.services.funasr.stt import FunASRSTTService


async def main():
    folder = snapshot_download("FunAudioLLM/SenseVoiceSmall")
    with sf.SoundFile(Path(folder) / "example/en.mp3") as clip:
        if clip.channels != 1:
            raise ValueError("Use a mono recording")
        audio = clip.read(dtype="int16")
        rate = clip.samplerate

    pcm = await create_file_resampler().resample(audio.tobytes(), rate, 16000)
    settings = FunASRSTTService.Settings(model=folder, language="en")
    stt = FunASRSTTService(device="cpu", settings=settings)
    async for frame in stt.run_stt(pcm):
        if isinstance(frame, ErrorFrame):
            raise RuntimeError(frame.error)
        if isinstance(frame, TranscriptionFrame):
            print(frame.text)


asyncio.run(main())
```

전사 결과 끝에 “pieces of gold”가 있는지 확인하세요. 짧은 녹음을 직접 시험하려면
`Path(folder) / "example/en.mp3"`를 모노 오디오 경로로 바꾸고 `language`에 언어 코드 또는 `"auto"`를 지정하세요.

**오디오 형식.** `run_stt`를 직접 호출할 때는 16 kHz 모노 PCM16 원시 바이트를 전달합니다.
예제에서는 48 kHz MP3를 디코딩한 뒤 한 번만 리샘플링합니다. 실시간 파이프라인에서는 오디오 프레임과
파이프라인 입력의 샘플링 주파수를 맞추고 서비스의 `sample_rate`는 생략하세요.
Pipecat이 음성 활동 감지로 발화를 구분한 뒤 각 구간을 리샘플링합니다.

### 화자가 잠시 멈추면 응답해도 될까요?

SenseVoice가 텍스트를 출력할 때 Pipecat이 대화에 어떤 내용을 전달하는지 확인할 수 있습니다. [pipecat_turn.py](../examples/qwen_audio_jev/pipecat_turn.py) 및 [speech-sample.wav](../web-pages/product-site/assets/audio/speech-sample.wav) 파일을 같은 폴더에 저장하고 그 폴더에서 실행하세요. 서로 호환되는 CPU용 PyTorch와 TorchAudio를 준비하세요. [Jev SDK](https://github.com/QwenAudio/Qwen-Audio-Jev/releases/latest) 및 [Jev-Tiny](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) 가중치(CC BY-NC-SA 4.0, 비상업적 용도 한정)를 사용합니다. API 키나 언어 모델은 필요 없습니다.

```bash
python -m pip install "pipecat-ai[funasr]" soundfile "qwen-audio-jev[hf] @ https://github.com/QwenAudio/Qwen-Audio-Jev/releases/download/sdk-v0.6.4/qwen_audio_jev-0.6.4-py3-none-any.whl"
hf download FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny --revision 63057b786f90c0faf5a98ffaa285e05c9bb76a5d --local-dir jev-tiny
python pipecat_turn.py speech-sample.wav --checkpoint ./jev-tiny
```

두 녹음 끝에 모두 1초 동안 무음을 추가합니다. CPU에서 처음 4초는 “语音。”까지 인식했지만 `stops`와 `context`는 비어 있었습니다. 5.55초 전체를 재생하자 “语音识别模型。”까지의 문장이 한 번 전달됐습니다. 종료 시 남은 텍스트가 전송될 수 있어 종료 직전에 집계합니다. 중국어 녹음(16 kHz 모노 PCM16 WAV)을 바꿔 넣고 `--cut 3`으로 자를 위치를 지정하세요. 기존 모델은 `--sensevoice /path/to/SenseVoiceSmall`로 지정하면 됩니다.

## 데스크톱 음성 입력

HTTP 서버를 실행한 상태에서 준비된 체크아웃의 다른 터미널을 사용합니다.

```bash
python -m pip install sounddevice numpy pyperclip openai pynput
python examples/voice_input/funasr_input.py --server http://127.0.0.1:8000/v1 --model sensevoice
```

스크립트는 녹음을 시작하거나 중지하고, WAV를 HTTP 서비스에 업로드한 뒤 전사 텍스트를 복사합니다.
마이크 권한과 오디오 장치 지원이 필요합니다. macOS에서는 손쉬운 사용 권한도 필요할 수 있으며,
Linux의 자동 붙여넣기는 `xdotool`을 사용합니다. 클립보드와 붙여넣기 동작은 데스크톱 세션에 따라 달라집니다.
현재 `--lang` 옵션은 파싱되지만 전사 요청에 전달되지 않아 이 경로에서 유효한 언어 제어 옵션이 아닙니다.

원격 `--server`를 지정하면 녹음이 해당 엔드포인트로 전송됩니다.
항상 완전히 오프라인이거나 오디오가 기기를 벗어나지 않는다는 보장, 고정 지연 시간 보장은 없습니다.
배포 전에 [설정 옵션](../examples/voice_input/README.md#配置选项)과
[구현](../examples/voice_input/funasr_input.py)을 확인하세요.

## 자막 생성

이것은 로컬 `AutoModel` 파이프라인이며 HTTP나 MCP 클라이언트가 아닙니다.
준비된 체크아웃에서 로컬 입력 파일과 적절한 추론 환경을 사용합니다.

```bash
python examples/subtitle/generate_subtitle.py video.mp4
python examples/subtitle/generate_subtitle.py meeting.wav --spk
python examples/subtitle/generate_subtitle.py podcast.mp3 --format vtt
python examples/subtitle/generate_subtitle.py audio.wav --device cpu
```

기본 장치는 CUDA이고 마지막 명령은 CPU를 명시적으로 선택합니다.
기본 모델은 SenseVoiceSmall이며 VAD와 문장부호 모델을 함께 사용합니다.
이 고정 파이프라인은 임의의 모델에 적용할 수 있는 범용 실행법이 아닙니다.
`--spk`는 CAM++ 익명 화자 라벨을 추가하지만 실제 신원을 확인하지 않습니다.
`--format`은 SRT/VTT를 선택하고 `--output`은 출력 경로를 지정합니다.
**기존 출력 파일은 덮어씁니다**. 이전 자막을 보존하려면 다른 경로를 지정하세요.
`--lang`은 `auto`가 아닌 언어 힌트를 추론에 전달합니다.
`--max-single-segment-time`의 단위는 밀리초이며 현재 기본값은 `60000`입니다.

`--segment-mode readable`은 인식 텍스트나 문장부호를 다시 쓰지 않고 표시용 자막을 묶습니다.
`sentence`는 모델의 원래 문장 구분을 유지합니다. 두 모드 모두 문장부호 오류를 고치거나 음소 경계를 보장하지 않습니다.
실제 타임스탬프가 있는지 확인하고 원본 오디오와 재생을 대조하세요.
시간 정보가 없으면 길이가 0인 `(0, 0)` 구간으로 대체될 수 있으며, 이는 유효성이 검증된 자막이 아닙니다.
입력 디코딩, 모델 및 의존 패키지 로딩, GPU 용량은 환경별로 검증해야 합니다.
출력 해석은 [자막 옵션(영문)](../examples/subtitle/README.md#options)과
[화자 가이드(영문)](speaker_emotion.md)를 참고하세요.
