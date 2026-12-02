#!/usr/bin/env bash
# Build an importable BT6 Core ML archive on macOS.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "usage: $0 net.pb.gz output-dir [batch-sizes] [policy-head]" >&2
  exit 2
fi
tools="$(cd "$(dirname "$0")" && pwd)"
net="$1"
out="$2"
sizes="${3:-1}"
policy="${4:-vanilla}"
precision=()
suffix=int8
if [[ "${BT6_ANE:-0}" == 1 ]]; then
  precision+=(--ane)
  suffix=int8-ane
fi
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

checkout() {
  git init -q "$tmp/$1"
  git -C "$tmp/$1" fetch -q --depth 1 "$2" "$3"
  git -C "$tmp/$1" checkout -q FETCH_HEAD
}

checkout lc0 https://github.com/Kovax007/lc0.git 34d3924feb12fcfbf46ff1af63a09b40c11a6035
checkout ceres https://github.com/lepned/Ceres.git 58304b94e16b494accc02716af768c62329c6a10
checkout train https://github.com/lepned/CeresTrain.git 8a7d72eff07020fc0ecf2dfe195182138c392095
lc0="$tmp/lc0"
src="$lc0/src"
python "$lc0/scripts/compile_proto.py" --proto_path="$lc0" --cpp_out="$tmp" "$lc0/proto/net.proto"
"${CXX:-c++}" -std=c++20 -O2 -ffp-contract=off -I"$src" -I"$tmp" \
  "$tools/bt6_buffers.cc" "$src/neural/backends/lc0ex-cuda/bt6_native_buffers.cc" \
  "$src/utils/protomessage.cc" "$src/utils/logging.cc" -o "$tmp/bt6_buffers"

python "$tools/bt6_to_coreml.py" --net "$net" --extractor "$tmp/bt6_buffers" \
  --cerestrain "$tmp/train/src/CeresTrainPy" --out "$tmp/model" \
  --exporter "$tmp/ceres/src/Ceres.Chess/NNEvaluators/Base/TensorRT/Plugins/bt6/tools/kovax_bt6/bt6_export_onnx.py" \
  --batch-sizes "$sizes" --policy-head "$policy" ${precision[@]+"${precision[@]}"}

name="$(basename "$net" .pb.gz)-$suffix"
mkdir -p "$out" "$tmp/compiled" "$tmp/archive/$name.lc0coreml"
xcrun coremlcompiler compile "$tmp/model/$name.mlpackage" "$tmp/compiled" \
  --platform iOS --deployment-target 18.0
mv "$tmp/compiled/$name.mlmodelc" "$tmp/archive/$name.lc0coreml/model.mlmodelc"
cp "$tmp/model/lc0coreml.json" "$tmp/archive/$name.lc0coreml/"
aa archive -d "$tmp/archive" -o "$out/$name.lc0coreml.aar"
