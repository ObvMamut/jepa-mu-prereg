#!/usr/bin/env bash
# G1 freeze: fill → checks → one commit → annotated tag. No push (separate step).
set -euo pipefail
REPO=/home/mamut/all/programming/JEPA-RESEARCH
SP=/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad/g1
cd "$REPO"
log() { echo "== $* ($(date -u +%FT%TZ))"; }

log "0. preconditions"
[ "$(git rev-parse --abbrev-ref HEAD)" = phase1-p0 ]
! git rev-parse -q --verify refs/tags/prereg-v1 >/dev/null
st=$(git status --porcelain | grep -v '^?? data/' || true)
expected=$' M prereg/preregistration.md\n M tests/test_prereg.py\n?? prereg/MANIFEST-v1.sha256'
[ "$st" = "$expected" ] || { echo "unexpected status:"; echo "$st"; exit 1; }
mapfile -t CERT < <(cut -c67- prereg/MANIFEST-v1.sha256)
[ "${#CERT[@]}" -eq 124 ]
git diff --quiet f21e44b HEAD -- "${CERT[@]}"
git diff --quiet HEAD -- "${CERT[@]}"
sha256sum -c --quiet prereg/MANIFEST-v1.sha256
echo "certified bytes unchanged since f21e44b (HEAD and working tree); sha256sum -c OK"

log "1. fill the three placeholders"
DATE=$(date -u +%F)
.venv/bin/python -I "$SP/fill_freeze.py" . "$DATE"
! grep -q TBD-FREEZE prereg/preregistration.md

log "2. checks at the freeze tree"
uv run --frozen pytest -q tests/test_prereg.py
make check > "$SP/make-check-freeze.log" 2>&1 || { tail -20 "$SP/make-check-freeze.log"; exit 1; }
tail -3 "$SP/make-check-freeze.log"
uv run --frozen python -I -m jepa_mu.mu.verify --hash-only
echo "verify --hash-only rc 0"
git diff --check

log "3. the freeze commit"
git add prereg/preregistration.md prereg/MANIFEST-v1.sha256 tests/test_prereg.py
git commit -q -m "prereg: freeze mu pipeline + predictions (gate 1)"
C=$(git rev-parse HEAD)
git diff --quiet f21e44b "$C" -- "${CERT[@]}"
echo "freeze commit $C; git diff --quiet f21e44b $C over the 124 certified paths: exit 0"
[ -z "$(git status --porcelain | grep -v '^?? data/' || true)" ]

log "4. the tag"
M=$(sha256sum prereg/MANIFEST-v1.sha256 | cut -c1-64)
P=$(sha256sum prereg/preregistration.md | cut -c1-64)
D=$(date -u)
git tag -a prereg-v1 \
  -m "$C; $D; sha256(MANIFEST-v1)=$M" \
  -m "Gate-1 freeze of the mu pipeline, its P0 predictions and the pre-registration (05 §4.3)." \
  -m "sha256(prereg/preregistration.md)=$P" \
  -m "Times are the laptop clock, measured about 328 s behind GitHub's server clock on 2026-11-18; the GitHub receipt time is the external timestamp."
git cat-file -p prereg-v1
echo "tag object $(git rev-parse prereg-v1)"
log "done"
