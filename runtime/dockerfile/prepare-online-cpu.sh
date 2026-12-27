#!/usr/bin/env bash
# Stage the four quantized Paraformer two-pass components for a disconnected run.
set -euo pipefail
dest=${1:?Usage: bash prepare-online-cpu.sh MODEL_DIRECTORY}
mkdir -p -- "$dest"
cd -- "$dest"
partial=
trap 'if [[ -n "$partial" ]]; then rm -f -- "$partial"; fi' EXIT

fetch_model() {
  local folder=$1 base="https://modelscope.cn/models/iic/$2/resolve/$3"
  local digest file path
  mkdir -p -- "$folder"
  while read -r digest file; do
    path="$folder/$file"
    if [[ ! -e "$path" && ! -L "$path" ]]; then
      partial=$(mktemp "$folder/.$file.XXXXXXXX")
      curl -fsSL --retry 3 --connect-timeout 20 --max-time 600 "$base/$file" -o "$partial"
      printf '%s  %s\n' "$digest" "$partial" | sha256sum -c -
      mv -- "$partial" "$path"
      partial=
    else
      printf '%s  %s\n' "$digest" "$path" | sha256sum -c -
    fi
  done
}

fetch_model vad speech_fsmn_vad_zh-cn-16k-common-onnx v2.0.4 <<'SHA256'
6820fef9687708c4fc3fab2530179c8fcea6262daa25514380056cd8f6eb1754  am.mvn
486861ca26ddb79081663b6179cb204c6bfae71c52f04aafc48a9e9d8dde1e93  config.yaml
5289eb2aa3c9af2d7a4284bcfa7c3ceb81d360814ed4203239b6c5d0569da8a1  model_quant.onnx
SHA256

fetch_model online speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-online-onnx v2.0.5 <<'SHA256'
29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5  am.mvn
35e6bf41f8c7eaf9a0f787af7fdc8fc5ed75fa8009ade7d3c2f3ef5bce20c648  config.yaml
873d21ee80c7345bfc27944b843699fe16bba021fd020747d38aef2dfc103681  decoder_quant.onnx
dd4121cf45102018c26f9256f0b862df416edfcd06b0863ef4ce378a63c7d5e2  model_quant.onnx
2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127  tokens.json
SHA256

fetch_model offline speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx v2.0.5 <<'SHA256'
29b3c740a2c0cfc6b308126d31d7f265fa2be74f3bb095cd2f143ea970896ae5  am.mvn
4f35265cc3c6dd906a2668b62847183e441310d82df6438bace9b8f6dab3bf7d  config.yaml
80fa5c8a87f5ae77ea2dc233ad220b9415343c8681d538e59f019f2acc837694  model_quant.onnx
2b20c2b12572d682afff84ce1c8d560f67b8b32a4c1f21567411d141ed352127  tokens.json
SHA256

fetch_model punc punc_ct-transformer_zh-cn-common-vad_realtime-vocab272727-onnx v2.0.5 <<'SHA256'
4b57cf5d7a3310937ac2d73aa0ea89770e022d62c99dcf3e247f7dbeb0b0260d  config.yaml
a167b716ac5ade229b45c0e5c8fafc935cf65abda8b37597c781332ec2970a89  model_quant.onnx
c960ab87bccea4aa15cf49a59f71973c2c330b46668048cd8da253749ec71ee3  tokens.json
SHA256
