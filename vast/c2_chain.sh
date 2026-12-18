#!/bin/bash
# After the Timestral runs at 70 and 100%: second half of Chronos-2's tuning; when both halves are done, its setting by the protocol's rule; then its test.
B=/workspace/out/b; say() { echo "$(date -u +%T) $*" >> $B/c2_chain.log; }
until grep -q "^DONE" $B/fm_more.log; do sleep 30; done; say "Timestral runs done; tuning part b starts"
bash /workspace/t/c2/vast/b_chronos.sh /workspace/t/c2 tune_c2_b $B/test/tune_c2_b.json 10
until grep -q "^DONE" $B/tune_c2_a.log; do sleep 30; done; say "tuning done"
source /workspace/env.sh; /workspace/chronosenv/bin/python /workspace/c2_pick.py > $B/c2_pick.txt 2>&1 || { say "setting NOT chosen, see c2_pick.txt"; exit 1; }
say "setting chosen: $(tail -2 $B/c2_pick.txt | head -1)"; bash /workspace/t/c2/vast/b_chronos.sh /workspace/t/c2 fm_c2 $B/test/test_c2.json 12; say "test done"
