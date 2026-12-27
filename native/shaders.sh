#!/bin/sh
set -eu
cd "$(dirname "$0")"
out=${1:?provide a new output directory}
mkdir "$out"
for id in 0 1 2 3 4 5; do
    glslangValidator -V --target-env vulkan1.3 -DOP="$id" ops.comp -o "$out/$id.spv"
    spirv-val --target-env vulkan1.3 "$out/$id.spv"
done
shasum -a 256 "$out"/*.spv
