#!/bin/bash
# E7 driver: after E5/E6/E8 finish, train 20 residuals (B0/B4 x seeds 0-9, 8 at a time), then evaluate stage B.
cd /home/ubuntu-a/data/spb-sar
export PEVA_DATA_ROOT=/home/ubuntu-a/data OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
while pgrep -f "scripts/e568.py" > /dev/null; do sleep 300; done
echo "train start $(date -Is)"
for b in B4 B0; do for s in 0 1 2 3 4 5 6 7 8 9; do
  [ -f runs/e7/train-$b-seed$s/DONE ] || echo "$b $s"
done; done | xargs -P 8 -L 1 bash -c 'rm -rf runs/e7/train-$0-seed$1; .venv/bin/python scripts/e7_train.py --belief $0 --seed $1 --device cpu > logs/e7-train-$0-seed$1.log 2>&1; echo "done $0 $1 $(date -Is)"'
echo "train end $(date -Is)"
while pgrep -f "e7_eval.py --stage A" > /dev/null; do sleep 120; done
E7_PROCS=8 .venv/bin/python scripts/e7_eval.py --stage B > logs/e7_eval_B.log 2>&1
echo "eval B end $(date -Is)"
