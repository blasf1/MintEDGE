#!/bin/bash
# Runs every experiment in the design plan, a few at a time, then prints the summary.
# Run from the root of the repo, with the Python environment active:
#     bash scripts/run_all.sh        (4 runs at a time)
#     bash scripts/run_all.sh 8      (8 runs at a time, needs about 8 cores)
# A 1200 s run takes about 10 to 15 minutes, so the whole set takes about an hour on 4 cores.
# Logs go to results/logs/, the summary to results/summary.txt.

parallel=${1:-4}
mkdir -p results/logs

# one experiment per line: the arguments for scripts/run.py
jobs=(
  # first results
  "POLICY=closest_greedy"
  "POLICY=energy_aware"
  # what each part adds
  "POLICY=energy_aware CONSOLIDATE=False"
  "POLICY=energy_aware IMPORTANCE_LAMBDA=0.01"
  "POLICY=energy_aware IMPORTANCE_LAMBDA=0.1"
  "POLICY=energy_aware IMPORTANCE_LAMBDA=1"
  "POLICY=energy_aware IMPORTANCE_LAMBDA=10"
  # sanity check 1: one server, light load, both policies should agree
  "POLICY=closest_greedy SHARE_OF_SERVERS=0.025 NUMBER_OF_CARS=100 --time 600"
  "POLICY=energy_aware SHARE_OF_SERVERS=0.025 NUMBER_OF_CARS=100 --time 600"
  # sanity check 2: deadline shorter than the radio delay, nothing should be on time
  "POLICY=closest_greedy SERVICES=[settings.Service('connected_vehicles',14000,10,1600,0,1e-6)] CAR_SERVICES=['connected_vehicles'] --time 300"
  "POLICY=energy_aware SERVICES=[settings.Service('connected_vehicles',14000,10,1600,0,1e-6)] CAR_SERVICES=['connected_vehicles'] --time 300"
  # load: fewer and more cars than the default 2500
  "POLICY=closest_greedy NUMBER_OF_CARS=1000"
  "POLICY=energy_aware NUMBER_OF_CARS=1000"
  "POLICY=closest_greedy NUMBER_OF_CARS=5000"
  "POLICY=energy_aware NUMBER_OF_CARS=5000"
  # fewer edge servers: 10 instead of 20
  "POLICY=closest_greedy SHARE_OF_SERVERS=0.25"
  "POLICY=energy_aware SHARE_OF_SERVERS=0.25"
)

run_one() {
  set -f  # keep the [ ] in SERVICES=... as plain text
  log="results/logs/$(echo "$1" | tr -c 'A-Za-z0-9.=_' '_' | cut -c1-80).log"
  if python scripts/run.py $1 > "$log" 2>&1; then
    echo "done:   $1"
  else
    echo "FAILED: $1 (see $log)"
  fi
}
export -f run_one

printf '%s\0' "${jobs[@]}" | xargs -0 -P "$parallel" -I{} bash -c 'run_one "$@"' _ {}

python scripts/summary.py results/*.csv | tee results/summary.txt
