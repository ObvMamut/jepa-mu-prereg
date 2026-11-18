#!/usr/bin/env zsh
# P0: μ's first contact with real data (plan Task 14 Steps 5–7). Run from the repo root.
# Aborts before predict if any frozen-set file is dirty or the outputs already exist.
set -u
REPO=/home/mamut/all/programming/JEPA-RESEARCH
SP=/tmp/claude-1000/-home-mamut-all-programming-JEPA-RESEARCH/f2209685-d374-4316-a08a-0b70341d1b3f/scratchpad
cd $REPO || exit 90
ts() { date -u +%FT%TZ }

echo "== P0 start $(ts)  HEAD=$(git rev-parse HEAD)"
[[ -e prereg/mu-v1 || -e prereg/predictions-v1.csv ]] && { echo "outputs exist; refusing"; exit 91 }

FROZEN=$(uv run --frozen python -I -c "from jepa_mu.mu.verify import REPO_ROOT, frozen_paths
print('\n'.join(str(p.relative_to(REPO_ROOT)) for p in frozen_paths()))") || exit 92
DIRTY=$(git status --porcelain -- ${(f)FROZEN} data/manifests uv.lock)
[[ -n $DIRTY ]] && { echo "dirty frozen/manifest files:"; echo $DIRTY; exit 93 }
echo "== frozen set clean ($(echo $FROZEN | wc -l) files)"

echo "== env"
uv run --frozen python -I -c "
import sys, platform, numpy, scipy, threadpoolctl, yaml
print('python', sys.version.split()[0]); print('numpy', numpy.__version__); print('scipy', scipy.__version__)
print('threadpoolctl', threadpoolctl.__version__, 'pyyaml', yaml.__version__); print('platform', platform.platform())
for p in threadpoolctl.threadpool_info(): print('pool', p.get('internal_api'), p.get('version'), p.get('num_threads'), p.get('filepath'))
"
lscpu | grep "Model name"
sha256sum uv.lock

echo "== predict start $(ts)"
TIMEFMT=$'Elapsed (wall clock) %*E s\nMaximum resident set size %M KB'
{ time ( uv run --frozen python -I -m jepa_mu.mu.predict --data-root data --out prereg/mu-v1 > $SP/p0-predict.log 2> $SP/p0-predict.err ) } 2> $SP/p0-predict.time
rc=$?; echo "== predict rc=$rc $(ts)"; cat $SP/p0-predict.time
[[ $rc -ne 0 ]] && { tail -40 $SP/p0-predict.err; exit $rc }

echo "== param_report start $(ts)"
uv run --frozen python -m jepa_mu.models.param_report --out prereg/recipes-v1.csv > $SP/p0-params.log 2>&1
rc=$?; echo "== param_report rc=$rc $(ts)"; [[ $rc -ne 0 ]] && { tail -20 $SP/p0-params.log; exit $rc }

echo "== verify (full: bitwise re-run) start $(ts)"
{ time ( uv run --frozen python -I -m jepa_mu.mu.verify --data-root data --out prereg/mu-v1 > $SP/p0-verify.log 2> $SP/p0-verify.err ) } 2> $SP/p0-verify.time
rc=$?; echo "== verify rc=$rc $(ts)"; cat $SP/p0-verify.time; tail -20 $SP/p0-verify.log; tail -5 $SP/p0-verify.err
exit $rc
