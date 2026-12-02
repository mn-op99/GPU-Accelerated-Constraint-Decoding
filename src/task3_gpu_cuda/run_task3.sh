#!/usr/bin/env bash
# =============================================================================
# Task 3 end to end: full-vocabulary constraint decoding on the GPU (CUDA).
# Meant for the H100 server. Activate the venv first (GPU_TASK_INSTRUCTIONS.txt, step 0).
#
#   1. environment check   (GPU, nvcc vs torch CUDA version, python packages)
#   2. base model           (downloaded into models/ only if files are missing)
#   3. CUDA extension       (built once into src/task3_gpu_cuda/build/)
#   4. decoding run         (--strategy full_vocab_gpu, README settings, all 166 bugs)
#   5. output summary       (footer of the log + list of result files)
#
# Usage (from anywhere):
#     bash src/task3_gpu_cuda/run_task3.sh
#
# Extra arguments go straight to src/common/run_strategy.py, e.g.
#     bash src/task3_gpu_cuda/run_task3.sh --limit 10          # first 10 bugs only
#     bash src/task3_gpu_cuda/run_task3.sh --bug Chart_1       # one bug
#
# Settings (environment variables, all optional):
#     GPU=0                     which GPU to use (sets CUDA_VISIBLE_DEVICES)
#     PYTHON=python             python interpreter of your venv
#     TORCH_CUDA_ARCH_LIST=9.0  GPU arch to compile for (default: detected; H100 = 9.0)
#     NUM_BEAMS=10  NUM_CANDIDATES=10
#
# Outputs (results/task3_gpu_cuda/):
#     full_vocab_gpu.log          per-bug log        (full_vocab_gpu_limitN.* when --limit N)
#     full_vocab_gpu.json         per-bug records + summary
#     full_vocab_gpu_ranks.jsonl  per-step rank stats (input of task 1)
#     run_task3_<timestamp>.txt   everything this script printed
#
# Keep it running after logging out:
#     nohup bash src/task3_gpu_cuda/run_task3.sh > /dev/null 2>&1 &
#     tail -f results/task3_gpu_cuda/run_task3_*.txt
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PY="${PYTHON:-python}"
command -v "$PY" >/dev/null 2>&1 || PY=python3
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"
export TOKENIZERS_PARALLELISM=false
NUM_BEAMS="${NUM_BEAMS:-10}"
NUM_CANDIDATES="${NUM_CANDIDATES:-10}"
MODEL_DIR="models/CodeLlama-7b-Instruct-hf"
ADAPTER="lora_full_function_skeleton_4096"
OUT_DIR="results/task3_gpu_cuda"

mkdir -p "$OUT_DIR"
TRANSCRIPT="$OUT_DIR/run_task3_$(date +%Y%m%d_%H%M%S).txt"
exec > >(tee -a "$TRANSCRIPT") 2>&1

step() { echo; echo "=== [$(date +%H:%M:%S)] $* ==="; }
die()  { echo "ERROR: $*" >&2; exit 1; }

echo "Task 3 end-to-end run   project root: $ROOT"
echo "python: $(command -v "$PY")   CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "transcript: $TRANSCRIPT"

# -----------------------------------------------------------------------------
step "1/5 environment check"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv \
    || die "nvidia-smi failed (no NVIDIA driver?)"
command -v nvcc >/dev/null 2>&1 \
    || die "nvcc not found: export CUDA_HOME=/usr/local/cuda-12.x; export PATH=\$CUDA_HOME/bin:\$PATH"
NVCC_VER="$(nvcc --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p')"
"$PY" - "$NVCC_VER" <<'EOF' || die "python environment not ready (see the message above)"
import sys
missing = []
for m in ("torch", "transformers", "peft", "accelerate", "huggingface_hub", "ninja", "numpy"):
    try:
        __import__(m)
    except ImportError:
        missing.append(m)
if missing:
    sys.exit(f"missing python packages: {', '.join(missing)} -> pip install -r requirements.txt")
import torch, transformers
nvcc = sys.argv[1]
print(f"torch {torch.__version__} (built for CUDA {torch.version.cuda}), "
      f"transformers {transformers.__version__}, nvcc {nvcc}")
if not torch.cuda.is_available():
    sys.exit("torch.cuda.is_available() is False (CPU-only torch build or no visible GPU)")
print("visible GPU:", torch.cuda.get_device_name(0),
      "compute capability %d.%d" % torch.cuda.get_device_capability(0))
if torch.version.cuda and nvcc and torch.version.cuda.split(".")[0] != nvcc.split(".")[0]:
    sys.exit(f"nvcc {nvcc} and torch CUDA {torch.version.cuda} have different major versions; "
             "install a matching torch wheel or point CUDA_HOME/PATH at a matching toolkit")
EOF

if [ -z "${TORCH_CUDA_ARCH_LIST:-}" ]; then
    TORCH_CUDA_ARCH_LIST="$("$PY" -c 'import torch; print("%d.%d" % torch.cuda.get_device_capability(0))')"
fi
export TORCH_CUDA_ARCH_LIST
echo "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"

# -----------------------------------------------------------------------------
step "2/5 base model ($MODEL_DIR)"
if "$PY" src/common/download_model.py --check-only; then
    echo "model already present, skipping download"
else
    echo "downloading (~13.5 GB) ..."
    "$PY" src/common/download_model.py || die "model download failed (try: huggingface-cli login)"
fi

# -----------------------------------------------------------------------------
step "3/5 build / load the CUDA extension"
"$PY" src/task3_gpu_cuda/ext_loader.py \
    || die "extension build failed (rerun with -v: $PY src/task3_gpu_cuda/ext_loader.py -v)"

# -----------------------------------------------------------------------------
step "4/5 full-vocabulary GPU decoding"
"$PY" src/common/run_strategy.py --strategy full_vocab_gpu \
    --base-model "$MODEL_DIR" --adapter "$ADAPTER" \
    --num-beams "$NUM_BEAMS" --num-candidates "$NUM_CANDIDATES" --report-stats \
    "$@"

# -----------------------------------------------------------------------------
step "5/5 output"
LOG="$(ls -t "$OUT_DIR"/full_vocab_gpu*.log 2>/dev/null | head -1 || true)"
if [ -n "$LOG" ]; then
    echo "summary from $LOG:"
    grep -E '^=== ' "$LOG" || true
fi
echo
echo "result files in $OUT_DIR:"
ls -la "$OUT_DIR"
echo
echo "Task 3 done. Send back: zip -r results_task3.zip $OUT_DIR"
