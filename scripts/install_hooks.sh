#!/usr/bin/env bash
# Install the tracked git hooks from scripts/hooks/ into this clone's hooks folder.
# Usage: bash scripts/install_hooks.sh   (safe to re-run)
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${root}"
hooks_dir="$(git rev-parse --git-path hooks)"
mkdir -p "${hooks_dir}"

for src in scripts/hooks/*; do
    name="$(basename "${src}")"
    install -m 0755 "${src}" "${hooks_dir}/${name}"
    echo "installed ${hooks_dir}/${name}"
done
