#!/bin/bash
# Environment for campaign A on the rented machine; run once after the upload
set -e -o pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1  # a throw-away container: its system Python is ours
cd /workspace/RD2002-exp
# libraries the SUMO binary is linked against
(apt-get update -qq && apt-get install -y -qq --no-install-recommends libx11-6 libxext6 libxrender1 libxcursor1 libxft2 \
  libxfixes3 libxrandr2 libxi6 libsm6 libfontconfig1 libgl1 libglu1-mesa libgomp1) > /workspace/logs/apt.log 2>&1
pip install --no-cache-dir -q numpy eclipse-sumo==1.24.0 traci==1.24.0 sumolib==1.24.0
pip install --no-cache-dir -q libsumo==1.24.0 || echo "libsumo not installed: TraCI will be used"
export SUMO_HOME=$(python -c "import sumo; print(sumo.SUMO_HOME)")
echo "export SUMO_HOME=$SUMO_HOME" > /workspace/env.sh
"$SUMO_HOME/bin/sumo" --version | head -1
python -c "import torch, numpy, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'numpy', numpy.__version__)"
nproc; lscpu | grep "Model name"; free -g | sed -n 2p
mkdir -p /workspace/out cloud_integration/results && ln -sfn /workspace/out cloud_integration/results/campaign
python cloud_integration/fit_ridge.py
python cloud_integration/campaign.py --list
echo "SETUP OK"
