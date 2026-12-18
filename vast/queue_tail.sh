#!/bin/bash
# After E5's runs: E4's arms that need no graphics card; then the accuracy of the E5 models; then DONE when everything has ended
source /workspace/env.sh; cd /workspace/RD2002-fm; export HF_HUB_OFFLINE=1
sleep 5; while pgrep -f "[q]ueue_e5.sh" > /dev/null; do sleep 2; done; rm -f /workspace/out/DONE
( export LIBSUMO_AS_TRACI=quiet; python -u cloud_integration/campaign.py --workers 47 --max-hours 5 --stage fm_anchor_cpu fm_controls_cpu ) >> /workspace/out/queue.log 2>&1
while pgrep -f "[q]ueue_fm.sh|[q]ueue_e1.sh" > /dev/null; do sleep 10; done
python -u cloud_integration/heldout.py --sizes >> /workspace/out/e1.log 2>&1   # adds models that were not trained yet in the first pass
touch /workspace/out/DONE
