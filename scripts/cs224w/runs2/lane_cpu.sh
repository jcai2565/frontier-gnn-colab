#!/bin/bash
source ~/runs2/common.sh
W=5
collect () {  # arm round policy seeds
    log "collect $1 $2 ($3)"
    $PY experiments/run.py --env sim2d --graph $( [ $1 = gs ] && echo rarefied || echo full ) --policies $3 --seeds $4 \
        --scorer mock --noise-range 0 0.3 --record-dir $D/$1/$2 --workers $W --out $R/collect_$1_$2.jsonl
}
base2d () { log "2D baselines $1"; $PY experiments/run.py --env sim2d --graph $2 --policies nearest frontier frontier+vlm expert \
    --seeds 100000:100200 --scorer mock --noise 0 0.1 0.2 0.3 --workers $W --out $R/sim2d_baselines_$1.jsonl; }
eval2d () {  # arm graph
    local b; b=$(cat $MK/best_$1_r1)
    log "2D GNN eval $1 (best $b)"
    $PY experiments/run.py --env sim2d --graph $2 --policies gnn:$CK/gatv2_$1_r1.pt gnn:$CK/gcn_$1_r1.pt gnn:$CK/sage_$1_r1.pt \
        gnn:$CK/mlp_$1_r1.pt gnn:$CK/gatv2novlm_$1_r1.pt gnn:$CK/$(cat $MK/best_$1_r0)_$1_r0.pt \
        --seeds 100000:100200 --scorer mock --noise 0.1 --workers $W --out $R/sim2d_gnn_$1.jsonl
    $PY experiments/run.py --env sim2d --graph $2 --policies gnn:$CK/${b}_$1_r1.pt gnn:$CK/gatv2novlm_$1_r1.pt \
        --seeds 100000:100200 --scorer mock --noise 0 0.2 0.3 --workers $W --out $R/sim2d_gnn_$1.jsonl
}
collect gs round0 expert-eps0.2 0:3000; touch $MK/data_gs_r0
base2d gs rarefied
waitfor trained_gs_r0; collect gs round1 gnn:$CK/$(cat $MK/best_gs_r0)_gs_r0.pt 3000:4500; touch $MK/data_gs_r1
collect full round0 expert-eps0.2 0:3000; touch $MK/data_full_r0
waitfor trained_gs_r1; eval2d gs rarefied; touch $MK/eval2d_gs
base2d full full
waitfor trained_full_r0; collect full round1 gnn:$CK/$(cat $MK/best_full_r0)_full_r0.pt 3000:4500; touch $MK/data_full_r1
waitfor trained_full_r1; eval2d full full; touch $MK/eval2d_full
log "lane cpu finished"; touch $MK/lane_cpu
