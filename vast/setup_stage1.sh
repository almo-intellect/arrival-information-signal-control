#!/bin/bash
# Environment for Stages 1-2 on a freshly rented machine (the first one was deleted on 18 Dec 2026 when its
# graphics card stayed busy). Run once, BEFORE vast/stage1_launch.sh: it must not create /workspace/RD2002-exp (the launch refuses
# to overwrite it). Installs the libraries the SUMO binary is linked against, a C compiler (gate A, planner.c), SUMO 1.24 and its
# Python packages and scipy, at the versions the first machine recorded in vast_results/campaign_a/final/out/provenance.jsonl
# (numpy 2.4.3, scipy 1.18.1; torch 2.11.0+cu128 and Python 3.12 come with the image), and writes /workspace/env.sh.
set -e -o pipefail
export PIP_BREAK_SYSTEM_PACKAGES=1  # a throw-away container: its system Python is ours
mkdir -p /workspace/out /workspace/logs
(apt-get update -qq && apt-get install -y -qq --no-install-recommends libx11-6 libxext6 libxrender1 libxcursor1 libxft2 \
  libxfixes3 libxrandr2 libxi6 libsm6 libfontconfig1 libgl1 libglu1-mesa libgomp1 build-essential) > /workspace/logs/apt.log 2>&1
pip install --no-cache-dir -q numpy==2.4.3 scipy==1.18.1 eclipse-sumo==1.24.0 traci==1.24.0 sumolib==1.24.0 libsumo==1.24.0 \
  > /workspace/logs/pip.log 2>&1
export SUMO_HOME=$(python -c "import sumo; print(sumo.SUMO_HOME)")
echo "export SUMO_HOME=$SUMO_HOME" > /workspace/env.sh
"$SUMO_HOME/bin/sumo" --version | head -1
python -c "import torch, numpy, scipy, libsumo, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__, 'cuda', torch.cuda.is_available())"
python -m pip freeze 2>/dev/null | grep -iE "^(torch|numpy|scipy|eclipse|libsumo|traci|sumolib)" | tr '\n' ' '; echo
echo "gcc $(gcc -dumpversion); nproc $(nproc); $(lscpu | grep 'Model name' | sed 's/  */ /g')"; free -g | sed -n 2p
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
echo "SETUP OK"
