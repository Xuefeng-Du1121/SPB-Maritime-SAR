#!/bin/bash
# Tier R-OOD forcing: one copernicusmarine subset per line of results/ood_m0/subset_args.txt, then manifests.
cd /home/ubuntu-a/data/spb-gate0
mkdir -p raw/forcing/ood
n=0
while read -r line; do
  [ -z "$line" ] && continue
  n=$((n+1))
  f=$(echo "$line" | sed -E 's/.*--output-filename ([^ ]+).*/\1/')
  if [ -f "raw/forcing/ood/$f" ]; then echo "skip $f"; continue; fi
  echo "[$n] $f"
  .venv/bin/copernicusmarine subset $line --disable-progress-bar < /dev/null || { echo "FAILED $f"; exit 1; }
done < results/ood_m0/subset_args.txt
for f in raw/forcing/ood/*.nc; do .venv/bin/python scripts/manifest_nc.py "$f" '{"purpose": "Tier R-OOD (results/ood_m0/windows.json)"}' > /dev/null || exit 1; done
ls raw/forcing/ood/*.manifest.json | wc -l
echo DONE
