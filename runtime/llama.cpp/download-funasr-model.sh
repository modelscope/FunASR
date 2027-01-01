#!/usr/bin/env bash
# Download pre-converted FunASR GGUF models from Hugging Face (default) or ModelScope.
#   ./download-funasr-model.sh sensevoice [outdir] [q8|f16|f32|all]
#   ./download-funasr-model.sh paraformer [outdir] [q8|f16|f32|all]
#   ./download-funasr-model.sh nano [outdir] [q8_0|q4km|q5km|all]
#   ./download-funasr-model.sh nano-ctc [outdir]   # optional token timestamps only
#   ./download-funasr-model.sh fsmn-vad [outdir]
# ASR models also pull fsmn-vad.gguf (needed for built-in --vad long-audio segmentation).
set -euo pipefail
usage(){
  cat >&2 <<EOF
usage: $0 [--hub hf|modelscope] {sensevoice|paraformer|nano|nano-ctc|fsmn-vad} [outdir] [variant]
  sensevoice/paraformer variants: q8 (default), f16, f32, all
  nano variants: q8_0 (default), q4km, q5km, all
EOF
  exit 1
}
HUB=hf
if [ "${1:-}" = --hub ]; then
  [ $# -ge 3 ] || usage
  HUB=$2
  shift 2
fi
[ $# -ge 1 ] && [ $# -le 3 ] || usage
MODEL="$1"; OUT="${2:-funasr-gguf}"; VARIANT="${3:-}"
case "$MODEL" in
  sensevoice)
    REPO="FunAudioLLM/SenseVoiceSmall-GGUF"
    case "${VARIANT:-q8}" in
      q8)  FILES=(sensevoice-small-q8.gguf) ;;
      f16) FILES=(sensevoice-small-f16.gguf) ;;
      f32) FILES=(sensevoice-small.gguf) ;;
      all) FILES=(--include "*.gguf") ;;
      *) usage ;;
    esac
    ;;
  paraformer)
    REPO="FunAudioLLM/Paraformer-GGUF"
    case "${VARIANT:-q8}" in
      q8)  FILES=(paraformer-q8.gguf) ;;
      f16) FILES=(paraformer-f16.gguf) ;;
      f32) FILES=(paraformer.gguf) ;;
      all) FILES=(--include "*.gguf") ;;
      *) usage ;;
    esac
    ;;
  nano)
    REPO="FunAudioLLM/Fun-ASR-Nano-GGUF"
    case "${VARIANT:-q8_0}" in
      q8|q8_0) FILES=(funasr-encoder-f16.gguf qwen3-0.6b-q8_0.gguf) ;;
      q4|q4km) FILES=(funasr-encoder-f16.gguf qwen3-0.6b-q4km.gguf) ;;
      q5|q5km) FILES=(funasr-encoder-f16.gguf qwen3-0.6b-q5km.gguf) ;;
      all) FILES=(--include "*.gguf") ;;
      *) usage ;;
    esac
    ;;
  nano-ctc)
    [ -z "$VARIANT" ] || usage
    REPO="FunAudioLLM/Fun-ASR-Nano-GGUF"
    FILES=(timestamps/funasr-ctc-f16.gguf)
    ;;
  fsmn-vad|vad)
    [ -z "$VARIANT" ] || usage
    REPO="FunAudioLLM/fsmn-vad-GGUF"
    FILES=(fsmn-vad.gguf)
    ;;
  *) usage ;;
esac
case "$HUB" in
  hf)
    if command -v hf >/dev/null 2>&1; then CLI=hf
    elif command -v huggingface-cli >/dev/null 2>&1; then CLI=huggingface-cli
    else echo "error: need the Hugging Face CLI: pip install -U huggingface_hub" >&2; exit 1; fi
    ;;
  modelscope)
    if ! command -v modelscope >/dev/null 2>&1; then
      echo "error: need the ModelScope CLI: pip install -U modelscope" >&2
      exit 1
    fi
    CLI=modelscope
    ;;
  *) usage ;;
esac

mkdir -p "$OUT"
echo "downloading $REPO with $CLI ..."
"$CLI" download "$REPO" "${FILES[@]}" --local-dir "$OUT"
# The optional alignment head needs no VAD or decoder download.
if [ "$MODEL" = nano-ctc ]; then
  file="$OUT/${FILES[0]}"
  if [ ! -s "$file" ]; then
    echo "error: missing or empty $file" >&2
    exit 1
  fi
  if command -v sha256sum >/dev/null 2>&1; then
    digest=$(sha256sum <"$file")
  else
    digest=$(shasum -a 256 <"$file")
  fi
  if [ "${digest%% *}" != 6d6cfdf0a1deaa84e753e9c6683ee602bd2dc20f403eff803ff660ede11f4d1f ]; then
    echo "error: unexpected SHA-256 for $file" >&2
    exit 1
  fi
  echo "done -> $file"
  exit 0
fi
if [ "$MODEL" != "fsmn-vad" ] && [ "$MODEL" != "vad" ]; then
  echo "downloading FSMN-VAD (for --vad long-audio segmentation) ..."
  "$CLI" download FunAudioLLM/fsmn-vad-GGUF fsmn-vad.gguf --local-dir "$OUT"
fi

shopt -s nullglob
GGUF_FILES=("$OUT"/*.gguf)
shopt -u nullglob
if [ ${#GGUF_FILES[@]} -eq 0 ]; then
  echo "error: no GGUF files found in $OUT" >&2
  exit 1
fi
# A previous download in the same directory can leave unrelated files behind.
if [ "${FILES[0]}" != --include ]; then
  for file in "${FILES[@]}" fsmn-vad.gguf; do
    if [ ! -f "$OUT/$file" ]; then
      echo "error: missing $OUT/$file" >&2
      exit 1
    fi
  done
fi
echo "done -> $OUT"
printf '%s\n' "${GGUF_FILES[@]}"
