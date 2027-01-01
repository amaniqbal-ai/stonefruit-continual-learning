#!/usr/bin/env bash
# One command for the whole continual-learning study.
#   bash run_cl.sh            # everything: preflight (~15 min), then the full run (~10-15 h), report, figures
# It keeps running after you log out. Running it again continues where it stopped (power cut, reboot, error).
set -e
cd "$(dirname "$0")"
HERE="$(pwd)"
DATA="${DATA:-$HERE/data}"
OUT="${OUT:-$HERE/results_cl}"
ENV=stonefruit

if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found (it is needed for the '$ENV' environment)"; exit 1
fi
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate $ENV

python - <<'EOF'
import importlib.util, sys
missing = [m for m in ("torch", "timm", "onnx", "onnxruntime", "sklearn", "scipy", "pandas", "matplotlib", "cv2", "PIL")
           if importlib.util.find_spec(m) is None]
if missing:
    sys.exit("Missing Python packages in the 'stonefruit' environment: " + ", ".join(missing))
import torch
assert torch.cuda.is_available(), "PyTorch cannot see the GPU (check the NVIDIA driver: nvidia-smi)"
print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
EOF

for d in Apricot Peach; do
  [ -d "$DATA/$d" ] || { echo "Missing folder: $DATA/$d"; exit 1; }
done
ls -d "$DATA"/[Pp][Ll][Uu][Mm] >/dev/null 2>&1 || { echo "Missing folder: $DATA/Plum (or PLUM)"; exit 1; }
[ -f "$HERE/results/index.csv" ] && echo "Reusing the Paper-1 index, folds and boxes from $HERE/results" \
  || echo "No Paper-1 results/index.csv found: the index and folds will be rebuilt the same way"

FREE_GB=$(df -Pk "$HERE" | awk 'NR==2 {printf "%d", $4/1024/1024}')
echo "Free disk: ${FREE_GB} GB"
[ "$FREE_GB" -ge 8 ] || { echo "Need at least 8 GB free disk"; exit 1; }

ulimit -n "$(ulimit -Hn)" 2>/dev/null || ulimit -n 65535 2>/dev/null || true
mkdir -p "$OUT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nohup python stonefruit_cl.py --data "$DATA" --out "$OUT" "$@" > "$OUT/console.log" 2>&1 &
echo ">>> Started (process $!). You can close the terminal."
echo ">>> Watch progress:    tail -F $OUT/pipeline.log"
echo ">>> Results when done: $OUT/report/REPORT.md"
