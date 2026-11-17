#!/usr/bin/env bash
# README의 모든 실험을 다시 돌려 logs/에 저장한다. CPU에서 실험 하나에 몇 분 걸린다.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
python train_reverse.py         | tee logs/reverse.txt
python train_reverse.py --no-pe | tee logs/reverse_nope.txt
for s in 0 1 2; do
  python lotto.py --csv lotto.csv --seed "$s" | tee "logs/real_s$s.txt"   # 실제 추첨 1~1250회
  python lotto.py --seed "$s"                 | tee "logs/rand_s$s.txt"   # 공정한 무작위 추첨 1200회
done
