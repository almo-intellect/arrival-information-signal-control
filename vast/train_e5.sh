#!/bin/bash
# E5: five training seeds for each of the five model types; skips models that exist
source /workspace/env.sh; cd /workspace/RD2002-exp; M=/workspace/out/models; D=cloud_integration/training_data; mkdir -p $M
SEVEN=arrivals,far,zone_cars,zone_queue,green,upstream_queue,upstream_green
train() { [ -f "$M/$1.pth" ] || { python -u cloud_integration/train_visu_arterial.py --device cuda --seed "$2" --data "$D/$3" ${4:+--features $4} --out "$M/$1.tmp" > "$M/$1.log" 2>&1 && mv "$M/$1.tmp" "$M/$1.pth"; echo "$(date -u +%T) $1: $(grep '^VISU  ' "$M/$1.log")"; }; }
jobs_of() {  # every third model, so that three copies of this function cover all of them
  local k=0
  for s in 0 1 2 3 4; do
    for m in "general visu_arterial_general.npz" "single visu_arterial.npz" "notime visu_arterial_general.npz $SEVEN" \
             "turns visu_arterial_turns.npz" "turnsnoside visu_arterial_turns.npz $SEVEN,travel_time"; do
      set -- $m
      [ $(( k % 3 )) -eq "$PART" ] && train "$1_s$s" "$s" "$2" "$3"
      k=$(( k + 1 ))
    done
  done
}
for PART in 0 1 2; do (PART=$PART; jobs_of) & done
wait
echo "TRAINING FINISHED: $(ls $M/*.pth | wc -l) models"
