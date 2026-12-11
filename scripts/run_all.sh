#!/bin/sh
# Every mission on every arm, one video + log each, then a summary.
# Usage (from the repo):  sh scripts/run_all.sh            all 4 scenarios
#                         sh scripts/run_all.sh repair     just one
cd "$(dirname "$0")/.." || exit 1
[ -f .venv/bin/activate ] && . .venv/bin/activate
SCENARIOS=${1:-"repair overhaul sabotage debris"}
mkdir -p videos
for s in $SCENARIOS; do
  for r in panda ur5e xarm7; do
    echo "=== $s on $r"
    ROVER_PERCEPTION=vision python mission.py --scenario $s --robot $r --policy mpc --perception truth \
      --video videos/${s}_${r}.mp4 > videos/${s}_${r}.txt 2>&1
    grep -E "^\s+\[|^MISSION (PASS|FAIL)" videos/${s}_${r}.txt
  done
done
echo
echo "=== SUMMARY"
for f in videos/*.txt; do printf "%-28s %s\n" "$(basename $f .txt)" "$(grep -E '^MISSION (PASS|FAIL)' $f)"; done
command -v open >/dev/null && open videos
