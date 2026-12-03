#!/usr/bin/env bash
set -euo pipefail

# Build the queue output cache and thumbnail patches from ComfyUI_frontend.
dest=$(realpath -m "${1:?usage: build-session-frontend.sh OUTPUT_DIRECTORY}")
if [[ -e "$dest" ]]; then
    echo "Choose a new output directory: $dest" >&2
    exit 1
fi
src=$(mktemp -d)
trap 'rm -rf "$src"' EXIT
git -C "$src" init -q
git -C "$src" remote add origin https://github.com/Comfy-Org/ComfyUI_frontend.git
outputs=d0a165a171bfcc559f5bb6b0594f63073fbbd428
thumbnails=397e4b4e68b25b9575cc39bb2d115f6e2fa1dcdf
git -C "$src" fetch --quiet --depth=2 origin "$outputs" "$thumbnails"
cd "$src"
git checkout --quiet --detach "$outputs"
git diff "$thumbnails^" "$thumbnails" | git apply
pnpm install --frozen-lockfile
pnpm build:dist
mkdir -p "$(dirname "$dest")"
mv dist "$dest"
