#!/bin/bash
# Round 1 retrained with at most 30 decisions per episode (stalled DAgger episodes run to 200 and
# dominate the uncapped round-1 data). Waits for the training lane, so it never trains next to it;
# its 2D evals wait for the CPU lane, so they never add workers next to it.
source ~/runs2/common.sh
CAP=30
train_cap () {  # arm dirs...
    local a=$1; shift
    log "train $a r1cap (max $CAP per episode)"
    for x in gatv2 gcn sage; do
        $PY experiments/train_gnn.py --data "$@" --arch $x --epochs 20 --max-per-episode $CAP \
            --out $CK/${x}_${a}_r1cap.pt > $R/train_${x}_${a}_r1cap.log 2>&1
        tail -n 1 $R/train_${x}_${a}_r1cap.log
    done
    $PY experiments/train_gnn.py --data "$@" --arch gatv2 --no-vlm --epochs 20 --max-per-episode $CAP \
        --out $CK/gatv2novlm_${a}_r1cap.pt > $R/train_gatv2novlm_${a}_r1cap.log 2>&1
    tail -n 1 $R/train_gatv2novlm_${a}_r1cap.log
    touch $MK/trained_${a}_r1cap
}
eval_cap () {  # arm graph (same seeds and noise as eval2d in lane_cpu.sh)
    log "2D GNN eval $1 r1cap"
    $PY experiments/run.py --env sim2d --graph $2 --policies gnn:$CK/gatv2_$1_r1cap.pt gnn:$CK/gcn_$1_r1cap.pt \
        gnn:$CK/sage_$1_r1cap.pt gnn:$CK/gatv2novlm_$1_r1cap.pt \
        --seeds 100000:100200 --scorer mock --noise 0.1 --workers 5 --out $R/sim2d_gnn_$1_cap.jsonl
}
waitfor lane_train
train_cap gs $D/gs/round0 $D/gs/round1
train_cap full $D/full/round0 $D/full/round1
waitfor lane_cpu
eval_cap gs rarefied
eval_cap full full
log "lane cap finished"; touch $MK/lane_cap
