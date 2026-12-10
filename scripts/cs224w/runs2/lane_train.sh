#!/bin/bash
source ~/runs2/common.sh
train_all () {  # arm round dirs...
    local a=$1 r=$2; shift 2
    log "train $a $r on $*"
    for x in gatv2 gcn sage mlp; do
        $PY experiments/train_gnn.py --data "$@" --arch $x --epochs 20 --out $CK/${x}_${a}_${r}.pt > $R/train_${x}_${a}_${r}.log 2>&1
        tail -n 1 $R/train_${x}_${a}_${r}.log
    done
    $PY experiments/train_gnn.py --data "$@" --arch gatv2 --no-vlm --epochs 20 --out $CK/gatv2novlm_${a}_${r}.pt > $R/train_gatv2novlm_${a}_${r}.log 2>&1
    tail -n 1 $R/train_gatv2novlm_${a}_${r}.log
    best $a $r > $MK/best_${a}_${r}; log "best $a $r: $(cat $MK/best_${a}_${r})"
    touch $MK/trained_${a}_${r}
}
waitfor data_gs_r0;   train_all gs r0 $D/gs/round0
waitfor data_gs_r1;   train_all gs r1 $D/gs/round0 $D/gs/round1
waitfor data_full_r0; train_all full r0 $D/full/round0
waitfor data_full_r1; train_all full r1 $D/full/round0 $D/full/round1
log "lane train finished"; touch $MK/lane_train
