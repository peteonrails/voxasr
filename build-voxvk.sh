#!/bin/sh
# Build the trusted Vulkan layer with cargo and stage it for Bazel.
set -e
cd "$(dirname "$0")"
nice cargo build --offline --release -p voxvk -j 8
mkdir -p voxvk/lib
cp target/release/libvoxvk.so voxvk/lib/libvoxvk.so
