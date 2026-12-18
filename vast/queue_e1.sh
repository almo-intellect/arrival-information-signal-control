#!/bin/bash
# E1: the general test hours first; the streets need the bins recorded after campaign A's queue has ended
source /workspace/env.sh; cd /workspace/RD2002-fm; export HF_HUB_OFFLINE=1; L=/workspace/out/e1.log
python -u cloud_integration/heldout.py --datasets general >> $L 2>&1
while pgrep -f "bash [v]ast/queue_a.sh" > /dev/null; do sleep 10; done
grep -q '"use": "libsumo"' /workspace/out/interface.json && export LIBSUMO_AS_TRACI=quiet
python -u cloud_integration/campaign.py --stage record --workers 30 >> $L 2>&1
python -u cloud_integration/heldout.py --datasets base short long slow fast mixed six miss20 far_dead turns20 turns35 mixed_turns cross1_turns wide_turns >> $L 2>&1
