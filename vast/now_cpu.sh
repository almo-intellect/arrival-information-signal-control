#!/bin/bash
source /workspace/env.sh; cd /workspace/RD2002-fm; export LIBSUMO_AS_TRACI=quiet
python -u cloud_integration/campaign.py --workers 50 --max-hours 2 --stage corrected >> /workspace/out/queue.log 2>&1
