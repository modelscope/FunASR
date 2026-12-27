#!/usr/bin/env bash
# Fetch only the assets used by the C++ SenseVoiceSmall recognizer.
set -euo pipefail
dest=${1:?Usage: bash prepare-offline-cpu.sh MODEL_DIRECTORY}
mkdir -p -- "$dest"
cd -- "$dest"
base=https://modelscope.cn/models/iic/SenseVoiceSmall-onnx/resolve/v2.0.5
partial=
trap 'if [[ -n "$partial" ]]; then rm -f -- "$partial"; fi' EXIT
while read -r digest file; do
  if [[ -e "$file" || -L "$file" ]]; then
    printf '%s  %s\n' "$digest" "$file" | sha256sum -c -
    continue
  fi
  partial=$(mktemp "./.$file.XXXXXXXX")
  curl -fsSL --retry 3 --connect-timeout 20 --max-time 600 "$base/$file" -o "$partial"
  printf '%s  %s\n' "$digest" "$partial" | sha256sum -c -
  mv -- "$partial" "$file"
  partial=
done <<'SHA256'
29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5  am.mvn
f71e239ba36705564b5bf2d2ffd07eece07b8e3f2bbf6d2c99d8df856339ac19  config.yaml
a2594fc1474e78973149cba8cd1f603ebed8c39c7decb470631f66e70ce58e97  tokens.json
21dc965f689a78d1604717bf561e40d5a236087c85a95584567835750549e822  model_quant.onnx
SHA256
