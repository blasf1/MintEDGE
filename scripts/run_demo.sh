#!/bin/bash
# Extra runs for the demo, on top of run_all.sh: more seeds, the radio
# (bandwidth and path loss), server capacity, and another operator and city.
# Every run is done for both policies. Run from the root of the repo, with
# the Python environment active:
#     bash scripts/run_demo.sh        (4 runs at a time)
#     bash scripts/run_demo.sh 8      (8 runs at a time, needs about 8 cores)
# 20 runs of 1200 s, so about 1.5 hours on 4 cores. The first Enschede run
# downloads the map, so it needs internet. The summary of all results,
# including the ones from run_all.sh, goes to results/summary.txt.

parallel=${1:-4}
mkdir -p results/logs

enschede="NORTH=52.2978 SOUTH=52.1796 EAST=6.9519 WEST=6.7456"
server="'MAX_POWER':696,'IDLE_POWER':222,'BOOT_TIME':20"

# one experiment per line: the settings changes and a short name for the file
experiments=(
  # same scenario, other seeds, to show the default result is not a one-off
  "--seed 2"
  "--seed 3"
  # radio: less bandwidth per base station (default 100 MHz)
  "BS_BANDWIDTH=20e6 --name bw20MHz"
  "BS_BANDWIDTH=50e6 --name bw50MHz"
  # radio: worse path loss, so lower SNR at the same distance (default 2.0)
  "PATHLOSS_EXPONENT=2.2 --name pathloss2.2"
  "PATHLOSS_EXPONENT=2.5 --name pathloss2.5"
  # server capacity: half and double (default 11260532 ops/s)
  "SERVERS=[{$server,'MAX_CAPACITY':5630266}] --name cap-half"
  "SERVERS=[{$server,'MAX_CAPACITY':22521064}] --name cap-double"
  # another operator in Maastricht (default vodafone)
  "PROVIDER=kpn --name kpn"
  # another city: Enschede and Hengelo, vodafone
  "$enschede --name enschede"
)

jobs=()
for e in "${experiments[@]}"; do
  jobs+=("POLICY=closest_greedy $e" "POLICY=energy_aware $e")
done

run_one() {
  set -f  # keep the [ ] in SERVERS=... as plain text
  log="results/logs/$(echo "$1" | tr -c 'A-Za-z0-9.=_' '_' | cut -c1-80).log"
  if python scripts/run.py $1 > "$log" 2>&1; then
    echo "done:   $1"
  else
    echo "FAILED: $1 (see $log)"
  fi
}
export -f run_one

# get the Enschede map first, so two runs do not download it at the same time
python - <<'PY'
import os, sys
sys.path.insert(0, os.getcwd())
import settings
from mintedge import Simulation
Simulation.create_sumo_net(None, 52.2978, 52.1796, 6.9519, 6.7456)
PY

printf '%s\0' "${jobs[@]}" | xargs -0 -P "$parallel" -I{} bash -c 'run_one "$@"' _ {}

python scripts/summary.py results/*.csv | tee results/summary.txt
