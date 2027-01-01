#!/usr/bin/env bash
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
build_dir="${BUILD_DIR:-$here/build}"
if [[ -z "${ONNXRUNTIME_DIR:-}" ]]; then
  candidates=("$here"/../onnxruntime/onnxruntime-linux-*/include/onnxruntime_cxx_api.h)
  if [[ ${#candidates[@]} -ne 1 || ! -f "${candidates[0]}" ]]; then
    echo "Set ONNXRUNTIME_DIR to the extracted ONNX Runtime C/C++ package." >&2
    exit 1
  fi
  ONNXRUNTIME_DIR="${candidates[0]%/include/*}"
fi

cmake -S "$here" -B "$build_dir" \
  -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}" \
  -DONNXRUNTIME_DIR="$ONNXRUNTIME_DIR" "$@"
cmake --build "$build_dir" --target paraformer-server --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
