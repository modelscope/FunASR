# FunASR Colab クイックスタート

**Fun-ASR-Nano / Transformers：** [ネイティブ Notebook](https://colab.research.google.com/github/QwenAudio/Fun-ASR/blob/main/examples/colab/fun_asr_nano_transformers.ipynb) はTransformers 5.17.0 以降、CPU、公式サンプルとローカル音声を使います。下記 toolkit Notebook とは別環境です。

[English](README.md) | [简体中文](README_zh.md) | 日本語 | [한국어](README_ko.md)

ローカルの Python 環境を準備せずに、ブラウザだけで FunASR を実行できます。

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/modelscope/FunASR/blob/main/examples/colab/funasr_quickstart.ipynb)

## Notebook で試せること

- Colab に FunASR と実行時依存関係をインストールします。
- Colab の GPU が使える場合は自動で `cuda:0` を選び、なければ CPU を使います。
- `paraformer-zh`、VAD、句読点モデルで公開サンプル音声を文字起こしします。
- 手順 4 をスキップするか、ファイルの選択をキャンセルすると、手順 5 で公開サンプルの文字起こしを `funasr_sample.json` として保存できます。
- 自分の音声を試す場合は、手順 4 でファイルを 1 つだけ Colab にアップロードします。手順 5 で `funasr_transcript.json` を保存できます。

## 利用メモ

- 初回実行ではモデルファイルをダウンロードするため、数分かかる場合があります。
- CPU runtime は短い smoke test に使えます。長い音声では GPU runtime の方が高速です。
- 本番デプロイを評価する場合は、notebook が動いた後に [deployment matrix](../../docs/deployment_matrix.md) を確認してください。
- OpenAI 互換 HTTP サービスを試す場合は [examples/openai_api](../openai_api/README_ja.md) を利用してください。

## トラブルシューティング

| 症状 | 対処 |
|---|---|
| Colab runtime が切断またはリセットされる | runtime に再接続し、install cell を実行してから model cell を再実行します。runtime リセット後は Python パッケージが保持されません。 |
| GPU が使えない | `Runtime > Change runtime type > GPU` に変更します。GPU が割り当てられない場合でも、短い smoke test は CPU で実行できます。 |
| モデルのダウンロードが遅い | ネットワークが回復してから cell を再実行します。初回はモデルファイルをダウンロードし、同じ runtime の後続実行は速くなります。 |
| アップロードした音声が失敗する、または大きすぎる | まず短い WAV/MP3 で確認してください。長い音声は代表的な区間に切り出してから Colab で試します。 |
| 出力が期待と違う | issue で共有する前に JSON を確認し、個人情報を削除してください。 |

Notebook source: [funasr_quickstart.ipynb](https://github.com/modelscope/FunASR/blob/main/examples/colab/funasr_quickstart.ipynb).
