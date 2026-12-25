#!/bin/bash -l
# GPU backend, step 1: build the second PiKachu venv, pikachu_exp/env_gpu (Python 3.8, requirements_pikachu.txt
# plus requirements_pikachu_gpu.txt = torch 2.4.1 cu121), separate from env so the CPU grid's environment is never
# touched, and report what the node offers: driver, torch version, CUDA availability, device name. Run once, on a
# GPU node (the CUDA check needs one). Idempotent: an existing env_gpu that imports torch with CUDA is kept.
# Gateway: normal QoS, 1 GPU, 4 CPUs, 16 GB, 30 min.
source "${PIK_JOBS:-/depot/antoniob/data/lin1736/tpr/GIDSREP/2-DETECTION_ASSESSMENT/RQ2/cic_2017/PIKACHU/jobs}/common.sh" || exit 1
set -uo pipefail
PIK_ENV_GPU=${PIK_ENV_GPU:-$PIK_ROOT/env_gpu}
PYG="$PIK_ENV_GPU/bin/python"
check_space
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
if [ -x "$PYG" ] && "$PYG" -c "import torch, tensorflow, gensim; assert torch.cuda.is_available()" >/dev/null 2>&1; then
    echo "[skip] $PIK_ENV_GPU already has torch with CUDA"
else
    command -v uv >/dev/null 2>&1 || { echo "[ERROR] uv not on PATH (login shell expected)"; exit 1; }
    [ -d "$PIK_ENV_GPU" ] || uv venv --python 3.8 "$PIK_ENV_GPU" || exit 1
    uv pip install --python "$PYG" -r "$PIK_DIR/requirements_pikachu.txt" || exit 1
    uv pip install --python "$PYG" -r "$PIK_DIR/requirements_pikachu_gpu.txt" || exit 1
fi
"$PYG" - <<'PYEOF'
import torch, tensorflow, gensim, numpy
print("torch", torch.__version__, "cuda build", torch.version.cuda)
print("tensorflow", tensorflow.__version__, "gensim", gensim.__version__, "numpy", numpy.__version__)
ok = torch.cuda.is_available()
print("cuda available:", ok)
if ok:
    print("device:", torch.cuda.get_device_name(0))
    x = torch.randn(256, 256, dtype=torch.float64, device="cuda")
    print("float64 matmul ok:", bool(torch.isfinite(x @ x.T).all()))
else:
    raise SystemExit("[ERROR] CUDA unavailable: see requirements_pikachu_gpu.txt for the cu118 fallback")
PYEOF
rc=$?
echo "Finished: $(date) exit=$rc"
exit $rc
