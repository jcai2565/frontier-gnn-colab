set -u
cd ~/staging/ng_stable
PY=~/micromamba/envs/habitat/bin/python
SCENE=~/habitat_data/mp3d_example/17DRP5sb8fy/17DRP5sb8fy.glb
CACHE=~/vlm_cache/17DRP5sb8fy
R=~/runs2; MK=~/runs2/mk; CK=~/ckpt2; D=~/data/il2
F="^\[|^ +GL_|^Using|^ +(no|nv)-|^OpenGL|^Renderer|^I[0-9]{4}|^W[0-9]{4}"
GOALS="bed toilet sofa tv_monitor sink"
waitfor () { while [ ! -f $MK/$1 ]; do sleep 30; done; }
log () { echo "[$(date +%T)] $*"; }
best () { $PY -c "
import json,sys
a,r=sys.argv[1],sys.argv[2]
print(min(\"gatv2 gcn sage\".split(), key=lambda x: json.load(open(f\"$HOME/ckpt2/{x}_{a}_{r}.pt.json\"))[\"best_val_regret\"]))" $1 $2; }
