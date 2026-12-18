#!/bin/bash
# The test runs of campaign B that need no graphics card, one part after the other; finished runs are skipped, so it can be restarted.  b_test.sh <workers> <parts...>
source /workspace/env.sh; cd /workspace/RD2002-test; export LIBSUMO_AS_TRACI=quiet
W=$1; shift
for part in "$@"; do
  python -u cloud_integration/campaign_b.py --file $part --jobs /workspace/out/b/test/test_$part.json --workers $W >> /workspace/out/b/$part.log 2>&1
done
echo "$(date -u +%T) parts $* finished" >> /workspace/out/b/test.log
