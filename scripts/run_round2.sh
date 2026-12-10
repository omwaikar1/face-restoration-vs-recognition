#!/bin/bash
# Round 2 of the student: fine-tune on a harsher degradation mix, then re-run the LFW evaluation and TinyFace test.
# Round-1 artifacts were moved aside (*_v1) before this started.
cd ~/fr
echo "round2 started $(date)" >> overnight.log
timeout 3h /opt/pytorch/bin/python scripts/phase3.py train --epochs 40 --batch 256 --lr 1e-3 --preset hard --init weights/student_v1.pt > phase3_train_r2.log 2>&1
echo "round2 train exit $? $(date)" >> overnight.log
timeout 1h /opt/pytorch/bin/python scripts/phase3.py eval --stride 4 --levels x16 x32 hard > phase3_eval_r2.log 2>&1
echo "round2 eval exit $? $(date)" >> overnight.log
timeout 2h /opt/pytorch/bin/python scripts/phase4.py --ids 1000 > phase4_r2.log 2>&1
echo "round2 phase4 exit $? $(date)" >> overnight.log
sync
sudo shutdown -h now
