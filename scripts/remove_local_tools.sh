#!/usr/bin/env bash
# Remove the local paper-build tools listed in docs/LOCAL_TOOLS.md.
# Usage: bash scripts/remove_local_tools.sh [--dry-run]
# It never deletes the repository, Homebrew itself, or anything not listed there.
set -euo pipefail

dry=0
if [ "${1:-}" = "--dry-run" ]; then
    dry=1
elif [ -n "${1:-}" ]; then
    echo "usage: $0 [--dry-run]" >&2
    exit 2
fi

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cache="${HOME}/Library/Caches/TectonicProject.Tectonic"
deps="brotli cairo fontconfig freetype gettext graphite2 harfbuzz icu4c@79 json-c libpng libunistring libx11 libxau libxcb libxdmcp libxext libxrender lzo pcre2 pixman xorgproto"

if ! command -v brew >/dev/null 2>&1; then
    echo "Homebrew not found; nothing to do." >&2
    exit 1
fi
cellar="$(brew --cellar)"

paths=("${cellar}/tectonic" "${cache}")
for d in ${deps}; do
    paths+=("${cellar}/${d}")
done

# Total size in KiB of the listed paths that exist.
total_kib() {
    local sum=0 p k
    for p in "${paths[@]}"; do
        if [ -e "${p}" ]; then
            k="$(du -sk "${p}" | cut -f1)"
            sum=$((sum + k))
        fi
    done
    echo "${sum}"
}

echo "Listed in docs/LOCAL_TOOLS.md:"
for p in "${paths[@]}"; do
    if [ -e "${p}" ]; then
        printf '  %-8s %s\n' "$(du -sh "${p}" | cut -f1)" "${p}"
    else
        printf '  %-8s %s\n' "absent" "${p}"
    fi
done
echo "Dependencies are removed only if brew autoremove finds nothing else needs them."

# brew autoremove acts on all orphaned formulae, so check that it would only
# remove formulae listed here.
would_remove() {
    brew autoremove --dry-run 2>/dev/null | grep -vE '^==>' | tr ' ' '\n' | sed '/^$/d' || true
}

before="$(total_kib)"

if [ "${dry}" -eq 1 ]; then
    echo
    echo "Dry run. Would run:"
    echo "  brew uninstall tectonic"
    echo "  brew autoremove   (only if it removes listed formulae only)"
    echo "  rm -rf ${cache}"
    echo "  brew cleanup tectonic ${deps}"
    echo "Formulae orphaned right now (before uninstalling tectonic): $(would_remove | tr '\n' ' ')"
    echo "Formulae that nothing but tectonic needs:"
    for d in ${deps}; do
        if [ -z "$(brew uses --installed "${d}" | grep -vx tectonic || true)" ]; then
            echo "  ${d}"
        fi
    done
    echo "Space held by the listed paths: $((before / 1024)) MiB"
    echo "Nothing was removed."
    echo "To delete the repository folder afterwards, run: rm -rf \"${repo}\""
    exit 0
fi

printf 'Remove the items above? [y/N] '
read -r answer
case "${answer}" in
    y|Y|yes|YES) ;;
    *) echo "Aborted; nothing removed."; exit 0 ;;
esac

if brew list --formula tectonic >/dev/null 2>&1; then
    brew uninstall tectonic
fi

extra=""
for f in $(would_remove); do
    case " ${deps} " in
        *" ${f} "*) ;;
        *) extra="${extra} ${f}" ;;
    esac
done
if [ -n "${extra}" ]; then
    echo "Skipping brew autoremove: it would also remove unlisted formulae:${extra}"
else
    brew autoremove
fi

rm -rf "${cache}"
# shellcheck disable=SC2086
brew cleanup tectonic ${deps}

after="$(total_kib)"
echo "Space freed from the listed paths: $(((before - after) / 1024)) MiB"
echo "To delete the repository folder, run: rm -rf \"${repo}\""
