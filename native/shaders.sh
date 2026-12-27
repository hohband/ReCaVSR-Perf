#!/bin/sh
set -eu
cd "$(dirname "$0")"
out=${1:?provide a new output directory}
case ${2:-vector} in
    vector) set -- ;;
    scalar) set -- -DASTRA_SCALAR_NORM=1 ;;
    *) echo 'expected vector or scalar' >&2; exit 2 ;;
esac
mkdir "$out"
for id in 0 1 2 3 4 5; do
    glslangValidator -V --target-env vulkan1.3 -DOP="$id" "$@" ops.comp -o "$out/$id.spv"
    spirv-val --target-env vulkan1.3 "$out/$id.spv"
done
shasum -a 256 "$out"/*.spv
