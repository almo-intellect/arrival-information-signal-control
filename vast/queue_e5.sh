#!/bin/bash
# E5, the closed-loop runs with five training seeds: waits for the training and for campaign A's queue to end
source /workspace/env.sh; cd /workspace/RD2002-exp
until grep -q "TRAINING FINISHED: 25 models" /workspace/out/training.log && ! pgrep -f "bash [v]ast/queue_a.sh" > /dev/null; do sleep 10; done
grep -q '"use": "libsumo"' /workspace/out/interface.json && export LIBSUMO_AS_TRACI=quiet
python -u cloud_integration/campaign.py --workers "${WORKERS:?}" --max-hours 5 --stage ${STAGES:-seeds_main seeds_turning seeds_notime} >> /workspace/out/queue.log 2>&1
[ -n "$KEEP" ] || touch /workspace/out/DONE
