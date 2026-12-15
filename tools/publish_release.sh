#!/usr/bin/env bash
set -euo pipefail
# Usage: ./tools/publish_release.sh <tag> <title> <file1> [file2 ...]
# Example: ./tools/publish_release.sh nikki-003-example-v1.0 "003 · Example v1.0" path/to/nikki-003-example-4k.mp4

if [ "$#" -lt 3 ]; then
  echo "Usage: $0 <tag> <title> <file1> [file2 ...]"
  exit 1
fi

TAG="$1"
TITLE="$2"
shift 2

gh release create "$TAG" "$@" \
  --title "$TITLE" \
  --notes "Wallpaper release assets for \`$TAG\`. Import the 4K MP4 or extracted interactive folder directly into Muro on macOS."
