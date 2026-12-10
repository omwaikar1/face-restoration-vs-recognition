#!/bin/bash
# Overnight chain on the AWS instance (version 2, started while Phase 3 training was already running):
#   wait for the Phase 3 training -> student evaluation on LFW (1 h limit) -> Phase 4 on TinyFace (2 h limit)
#   -> shut the instance down.
# Shutdown happens whether or not a step failed, so a crash cannot leave the instance billing all night.
# Results stay on the instance's disk (a stopped instance keeps it). Progress is in ~/fr/overnight.log.
cd ~/fr
echo "chain v2 started $(date)" >> overnight.log
while pgrep -f "phase3.py train" >/dev/null; do sleep 30; done
echo "train ended $(date)" >> overnight.log
timeout 1h /opt/pytorch/bin/python scripts/phase3.py eval --stride 4 --levels x16 x32 hard > phase3_eval.log 2>&1
echo "phase3 eval exit $? $(date)" >> overnight.log
timeout 2h /opt/pytorch/bin/python scripts/phase4.py --ids 1000 > phase4.log 2>&1
echo "phase4 exit $? $(date)" >> overnight.log
sync
sudo shutdown -h now
