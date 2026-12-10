#!/bin/bash
source ~/runs2/common.sh
W=3
hab () {  # out graph scorer extra-args...
    local out=$1 g=$2 s=$3; shift 3
    $PY experiments/run.py --env habitat --scene $SCENE --goals $GOALS --graph $g --seeds 0:50 --scorer $s --cache $CACHE \
        --workers $W --out $R/$out.jsonl "$@" 2>&1 | grep --line-buffered -v -E "$F"
}
base () {  # arm graph
    log "Habitat baselines $1"
    hab hab_base_$1 $2 mock --policies nearest frontier frontier+vlm expert --noise 0.1 0.3
    hab hab_base_$1 $2 prescored --policies frontier+vlm
    hab hab_base_$1 $2 prescored --policies frontier+vlm --scores-file scores_siglip.json
}
gnn () {  # arm graph
    local b; b=$(cat $MK/best_$1_r1)
    log "Habitat GNN eval $1 (best $b)"
    hab hab_gnn_$1 $2 mock --policies gnn:$CK/${b}_$1_r1.pt gnn:$CK/mlp_$1_r1.pt --noise 0.1 0.3
    hab hab_gnn_$1 $2 mock --policies gnn:$CK/gatv2novlm_$1_r1.pt --noise 0.1
    hab hab_gnn_$1 $2 prescored --policies gnn:$CK/${b}_$1_r1.pt gnn:$CK/mlp_$1_r1.pt
    hab hab_gnn_$1 $2 prescored --policies gnn:$CK/${b}_$1_r1.pt gnn:$CK/mlp_$1_r1.pt --scores-file scores_siglip.json
}
base gs rarefied
hab hab_base_full full prescored --policies frontier+vlm --scores-file scores_siglip.json
waitfor trained_gs_r1; gnn gs rarefied; touch $MK/hab_gs
log "Habitat baselines full (mock + Claude, merged library)"
hab hab_base_full full mock --policies nearest frontier frontier+vlm expert --noise 0.1 0.3
hab hab_base_full full prescored --policies frontier+vlm
waitfor trained_full_r1; gnn full full; touch $MK/hab_full
log "lane hab finished"; touch $MK/lane_hab
