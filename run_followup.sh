#!/usr/bin/env bash
# Three follow-up experiments after the main run, as one command (about 4-5 h on the RTX 3060):
#   C  INT8 calibrated on all crops: ViT EWC, L2P, CODA-Prompt (seed 0, 3 orders)            ~1.5 h
#   B  EWC for ConvNeXt with a wider lambda grid (1000-30000), all orders and seeds, + INT8 C  ~1.3 h
#   A  Replay with 5 and 10 stored photos per class, both backbones, all orders and seeds     ~2 h
# Then results_cl_followup/FOLLOWUP.md compares everything with the main run.
#   bash run_followup.sh        (run it again after a power cut: it continues where it stopped)
set -e
cd "$(dirname "$0")"
HERE="$(pwd)"
DATA="${DATA:-$HERE/data}"
MAIN="${MAIN:-$HERE/results_cl}"
FU="${FU:-$HERE/results_cl_followup}"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate stonefruit
[ -f "$MAIN/report/runs_summary.csv" ] || { echo "Main results not found in $MAIN (run run_cl.sh first)"; exit 1; }
[ -f followup_summary.py ] || { echo "followup_summary.py is missing next to this script"; exit 1; }
if pgrep -f "stonefruit_cl.py" >/dev/null; then echo "A pipeline run is still going; wait for it to finish"; exit 1; fi
LAM_VIT=$(python -c "import json; print(json.load(open('$MAIN/ewc_lambda.json'))['vit_b'])")
echo "ViT EWC lambda from the main run: $LAM_VIT"
mkdir -p "$FU"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

nohup bash -c "
  echo '=== C: INT8 calibration (ViT EWC, L2P, CODA) ==='
  python stonefruit_cl.py --data '$DATA' --reuse-index '$MAIN' --out '$FU/int8_calibration' \
      --backbones vit_b --methods ewc,l2p,coda --seeds 0 --ewc-lambda $LAM_VIT \
      --int8-variants sel,sel_allcal --skip-occlusion || echo 'C did not complete'
  echo '=== B: EWC ConvNeXt, wider lambda grid ==='
  python stonefruit_cl.py --data '$DATA' --reuse-index '$MAIN' --out '$FU/ewc_convnext' \
      --backbones convnext_b --methods ewc --ewc-grid 1000,3000,10000,30000 \
      --int8-variants sel,sel_allcal || echo 'B did not complete'
  echo '=== A: replay memory 5 and 10 per class ==='
  python stonefruit_cl.py --data '$DATA' --reuse-index '$MAIN' --out '$FU/replay_memory' \
      --methods replay5,replay10 --int8-seeds '' --skip-occlusion || echo 'A did not complete'
  echo '=== Summary ==='
  python followup_summary.py --main '$MAIN' --fu '$FU'
  echo 'FOLLOW-UP ALL DONE'
" > "$FU/console.log" 2>&1 &

echo ">>> Started (process $!). You can close the terminal."
echo ">>> Watch progress:  tail -F $FU/console.log"
echo ">>> Result when done: $FU/FOLLOWUP.md"
