#!/bin/bash
# GATv2 round 1 is the best closed-loop student on G_s (2D SPL 0.62 vs 0.56 for the val-regret pick, SAGE),
# but lane_hab.sh and eval2d's noise sweep only run the val-regret pick. Same commands for GATv2, appended to
# the same jsonl files. Habitat part waits for the Habitat lane; 2D part waits for the capped lane (whose
# own 2D evals wait for the CPU lane), so worker counts never stack.
source ~/runs2/common.sh
W=3
hab () {  # out graph scorer extra-args...  (as in lane_hab.sh)
    local out=$1 g=$2 s=$3; shift 3
    $PY experiments/run.py --env habitat --scene $SCENE --goals $GOALS --graph $g --seeds 0:50 --scorer $s --cache $CACHE \
        --workers $W --out $R/$out.jsonl "$@" 2>&1 | grep --line-buffered -v -E "$F"
}
hab_gat () {  # arm graph
    [ "$(cat $MK/best_$1_r1)" = gatv2 ] && { log "Habitat GATv2 $1: already the best, skip"; return; }
    log "Habitat GATv2 eval $1"
    hab hab_gnn_$1 $2 mock --policies gnn:$CK/gatv2_$1_r1.pt --noise 0.1 0.3
    hab hab_gnn_$1 $2 prescored --policies gnn:$CK/gatv2_$1_r1.pt
    hab hab_gnn_$1 $2 prescored --policies gnn:$CK/gatv2_$1_r1.pt --scores-file scores_siglip.json
}
sweep_gat () {  # arm graph (as the second run in eval2d)
    [ "$(cat $MK/best_$1_r1)" = gatv2 ] && { log "2D GATv2 sweep $1: already the best, skip"; return; }
    log "2D GATv2 noise sweep $1"
    $PY experiments/run.py --env sim2d --graph $2 --policies gnn:$CK/gatv2_$1_r1.pt \
        --seeds 100000:100200 --scorer mock --noise 0 0.2 0.3 --workers 5 --out $R/sim2d_gnn_$1.jsonl
}
waitfor lane_hab
hab_gat gs rarefied
hab_gat full full
waitfor lane_cap
sweep_gat gs rarefied
sweep_gat full full
log "lane gat finished"; touch $MK/lane_gat
