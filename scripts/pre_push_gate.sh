#!/usr/bin/env bash
# Pre-push gate. Prints each check and exits non-zero if any check fails.
# Usage: scripts/pre_push_gate.sh [base]   (base defaults to origin/main)
set -uo pipefail

base="${1:-origin/main}"
range="${base}..HEAD"
limit=$((5 * 1024 * 1024))
fail=0

# A check passes when its command prints nothing.
check_empty() {
    local name="$1" cmd="$2" out
    echo "\$ ${cmd}"
    out="$(eval "${cmd}" 2>&1)"
    if [ -n "${out}" ]; then
        printf '%s\n' "${out}"
        echo "FAIL: ${name}"
        fail=1
    else
        echo "ok: ${name}"
    fi
}

if ! git rev-parse --verify --quiet "${base}" >/dev/null; then
    echo "FAIL: base ${base} not found"
    exit 2
fi

check_empty "authors and messages" \
    "git log --format='%an <%ae>%n%B' ${range} | grep -iE 'cl[a]ude|anthr[o]pic'"
check_empty "tracked file names" \
    "git ls-files | grep -iE 'cl[a]ude'"
check_empty "current tree contents" \
    "git grep -iE 'cl[a]ude|anthr[o]pic'"
check_empty "diffs of unpushed commits" \
    "git log -p ${range} | grep -iE 'cl[a]ude|anthr[o]pic'"
check_empty "clean git status" \
    "git status --porcelain"
check_empty "attribution in message, author or committer" \
    "git log --format='%an <%ae>%n%cn <%ce>%n%B' ${range} | grep -iE 'cl[a]ude|anthr[o]pic|co-author[e]d-by|cl[a]ude-session|cl[a]ude\\.ai/code|generated with'"
check_empty "attribution in diffs" \
    "git log -p ${range} | grep -iE 'co-author[e]d-by|cl[a]ude-session|cl[a]ude\\.ai/code'"

echo "\$ blob sizes in ${range} (limit ${limit} bytes)"
big="$(git rev-list --objects "${range}" | cut -d' ' -f1 \
    | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize)' \
    | awk -v lim="${limit}" '$1 == "blob" && ($3 + 0) > lim {print $2, $3}')"
if [ -n "${big}" ]; then
    while read -r sha size; do
        echo "${size} $(git rev-list --objects "${range}" | awk -v s="${sha}" '$1 == s {print $2; exit}')"
    done <<<"${big}"
    echo "FAIL: file over 5 MB"
    fail=1
else
    echo "ok: no file over 5 MB"
fi

if [ "${fail}" -ne 0 ]; then
    echo "GATE FAILED"
    exit 1
fi
echo "GATE PASSED"
