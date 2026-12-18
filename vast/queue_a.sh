#!/bin/bash
# Campaign A. Every stage skips the runs already stored, so this script can simply be started again.
source /workspace/env.sh; cd /workspace/RD2002-exp; touch /workspace/out/QUEUE_STARTED
WORKERS=${WORKERS:?set it to the threads this machine really gives}
[ -f /workspace/out/interface.json ] || python -u cloud_integration/campaign.py --stage check --workers 6
grep -q '"use": "libsumo"' /workspace/out/interface.json && export LIBSUMO_AS_TRACI=quiet
python -u cloud_integration/campaign.py --workers "$WORKERS" --max-hours "${STAGE_HOURS:-8}" \
  --stage ${STAGES:-pilot core more tune tuned simple oracle standard plans best_plans sensitivity}
[ -n "$KEEP" ] || touch /workspace/out/DONE
