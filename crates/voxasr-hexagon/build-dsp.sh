#!/bin/sh
# Compile dsp/voxasr_htp_skel.c into Hexagon HVX 128B shared objects
# (dsp/libvoxasr_htp_v73.so, v75.so, v79.so) using upstream LLVM clang + ld.lld.
# The compiled ELF32 Hexagon shared objects are committed so building voxasr
# needs no cross-compiler (matching crates/voxasr-vk/build-shaders.sh).
#
#   build-dsp.sh          rebuild dsp/libvoxasr_htp_v{73,75,79}.so
#   build-dsp.sh --check  fail if any committed .so differs from a fresh build
set -eu

cd "$(dirname "$0")"

ARCHS="73 75 79"
CLANG="${CLANG:-clang}"
LLD="${LLD:-ld.lld}"

out="dsp"
if [ "${1:-}" = "--check" ]; then
    out="$(mktemp -d)"
    trap 'rm -rf "$out"' EXIT
fi

objdir="$(mktemp -d)"
trap 'rm -rf "$objdir"; [ "${1:-}" = "--check" ] && rm -rf "$out"' EXIT

for arch in $ARCHS; do
    so="libvoxasr_htp_v${arch}.so"
    obj="${objdir}/voxasr_htp_v${arch}.o"
    "$CLANG" \
        --target=hexagon-unknown-none-elf \
        "-mv${arch}" \
        -mhvx \
        -mhvx-length=128b \
        -mhvx-ieee-fp \
        -std=c11 \
        -O3 \
        -fPIC \
        -ffreestanding \
        -nostdlib \
        -fno-builtin \
        -fno-stack-protector \
        -fvisibility=hidden \
        -ffunction-sections \
        -fdata-sections \
        -Wall \
        -Wextra \
        -Werror \
        -Idsp \
        -c dsp/voxasr_htp_skel.c \
        -o "$obj"

    "$LLD" \
        -shared \
        -Bsymbolic \
        --hash-style=sysv \
        -z max-page-size=4096 \
        --no-undefined \
        --gc-sections \
        --build-id=none \
        -soname "$so" \
        -o "${out}/${so}" \
        "$obj"
done

if [ "${1:-}" = "--check" ]; then
    stale=0
    for arch in $ARCHS; do
        so="libvoxasr_htp_v${arch}.so"
        if ! cmp -s "${out}/${so}" "dsp/${so}"; then
            echo "stale: dsp/${so} (run crates/voxasr-hexagon/build-dsp.sh)" >&2
            stale=1
        fi
    done
    exit "$stale"
fi
