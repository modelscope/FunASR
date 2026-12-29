# FunASR Colab 빠른 시작

**Fun-ASR-Nano / Transformers:** [네이티브 Notebook](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/colab/fun_asr_nano_transformers.ipynb)은 Transformers 5.17.0 이상, CPU, 공식 샘플과 로컬 녹음을 사용합니다. 아래 toolkit Notebook과 환경이 다릅니다。

[English](README.md) | [简体中文](README_zh.md) | [日本語](README_ja.md) | 한국어

로컬 Python 환경을 준비하지 않고 브라우저에서 바로 FunASR을 실행할 수 있습니다.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modelscope/FunASR/blob/main/examples/colab/funasr_quickstart.ipynb)

## Notebook에서 확인할 수 있는 것

- Colab에 FunASR과 런타임 의존성을 설치합니다.
- Colab GPU가 있으면 자동으로 `cuda:0`을 사용하고, 없으면 CPU를 사용합니다.
- `paraformer-zh`, VAD, 문장부호 모델로 공개 샘플 오디오를 전사합니다.
- 4단계를 건너뛰거나 파일 선택을 취소하면 5단계에서 공개 샘플의 전사 결과를 `funasr_sample.json`으로 저장할 수 있습니다.
- 직접 녹음한 음성을 사용하려면 4단계에서 Colab에 파일 하나를 업로드하세요. 5단계에서 전사 결과를 `funasr_transcript.json`으로 저장할 수 있습니다.

## 사용 메모

- 첫 실행에서는 모델 파일을 다운로드하므로 몇 분이 걸릴 수 있습니다.
- CPU runtime은 짧은 smoke test에 적합합니다. 긴 오디오에는 GPU runtime이 더 빠릅니다.
- 프로덕션 배포를 검토하려면 notebook을 먼저 실행한 뒤 [deployment matrix](../../docs/deployment_matrix.md)를 확인하세요.
- OpenAI 호환 HTTP 서비스를 테스트하려면 [examples/openai_api](../openai_api/README_ko.md)를 사용하세요.

## 문제 해결

| 증상 | 해결 방법 |
|---|---|
| Colab runtime이 끊기거나 재설정됨 | runtime에 다시 연결한 뒤 install cell을 먼저 실행하고 model cell을 다시 실행하세요. runtime이 재설정되면 설치된 Python 패키지가 유지되지 않습니다. |
| GPU를 사용할 수 없음 | `Runtime > Change runtime type > GPU`로 변경하세요. GPU가 배정되지 않아도 짧은 smoke test는 CPU로 실행할 수 있습니다. |
| 모델 다운로드가 느림 | 네트워크가 안정된 뒤 cell을 다시 실행하세요. 첫 실행은 모델 파일을 다운로드하며, 같은 runtime의 이후 실행은 더 빠릅니다. |
| 업로드한 오디오가 실패하거나 너무 큼 | 먼저 짧은 WAV/MP3로 확인하세요. 긴 오디오는 대표 구간을 잘라 Colab에서 테스트하는 것이 좋습니다. |
| 출력이 예상과 다름 | 이슈에 공유하기 전에 JSON에 개인 정보가 있는지 확인하고 삭제하세요. |

Notebook source: [funasr_quickstart.ipynb](https://github.com/modelscope/FunASR/blob/main/examples/colab/funasr_quickstart.ipynb).
