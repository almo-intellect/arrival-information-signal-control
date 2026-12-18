#!/bin/bash
# Adds the foundation model to the rented machine: package at the commit used in October, weights at fixed versions
set -e -o pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1
source /workspace/env.sh; cd /workspace/RD2002-fm
command -v git > /dev/null || apt-get install -y -qq --no-install-recommends git >> /workspace/logs/apt.log 2>&1
pip install --no-cache-dir -q "git+https://github.com/mistralai/timestral.git@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff" 2>&1 | grep -v WARNING || true
mkdir -p cloud_integration/results && ln -sfn /workspace/out cloud_integration/results/campaign
mkdir -p /workspace/out/models && cp -n models_city/cityft.pth models_city/cityscratch.pth /workspace/out/models/
python - <<'P'
import importlib.metadata as m, sys
sys.path[:0] = ["cloud_integration", "."]
import torch
from huggingface_hub import snapshot_download
from extra_forecasters import TIMESTRAL_REVISIONS
print("torch", torch.__version__, "cuda", torch.cuda.get_device_name(0), "timestral", m.version("timestral"))
for size, revision in TIMESTRAL_REVISIONS.items():
    snapshot_download(f"mistralai/Timestral-{size}", revision=revision)
    print("weights", size, revision[:12])
P
echo "FM SETUP OK"
