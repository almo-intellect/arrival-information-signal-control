#!/bin/bash
# runs of campaign B that use the graphics card, several at a time through its sharing service:  b_fm.sh <code folder> <file> <jobs.json> <workers>
source /workspace/env.sh; cd $1; export HF_HUB_OFFLINE=1 LIBSUMO_AS_TRACI=quiet
export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-pipe CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log; mkdir -p $CUDA_MPS_PIPE_DIRECTORY $CUDA_MPS_LOG_DIRECTORY
pgrep -f "nvidia-cuda-[m]ps-control" > /dev/null || nvidia-cuda-mps-control -d
exec python -u cloud_integration/campaign_b.py --file $2 --jobs $3 --workers $4 > /workspace/out/b/$2.log 2>&1
