#!/bin/bash
# E4's simulations with the foundation model, through the graphics card's sharing service (12 repeated runs gave identical waits).
# Finished runs are skipped, so it can be restarted. E1's passes have ended before this version was started.
source /workspace/env.sh; cd /workspace/RD2002-fm; export HF_HUB_OFFLINE=1
L=/workspace/out/fm.log; say() { echo "$(date -u +%T) $*" >> $L; }
grep -q '"use": "libsumo"' /workspace/out/interface.json && export LIBSUMO_AS_TRACI=quiet
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
pgrep -f "nvidia-cuda-[m]ps-control" > /dev/null || nvidia-cuda-mps-control -d
say "E4 continues through the sharing service, ${FM_WORKERS:-16} workers"
python -u cloud_integration/campaign.py --workers "${FM_WORKERS:-16}" --max-hours 12 --stage fm_anchor fm_primary fm_secondary >> $L 2>&1
say "E4 simulations with the foundation model done"
