#!/usr/bin/env bash
# Run inside the Ascend training environment with eight visible NPUs.
set -eo pipefail
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
cd "$repo"
action=${1:-check}
case "$action" in
  -h|--help)
    cat <<'HELP'
Usage: bash tests/st/run_a3_4l8e_resume.sh check|preflight|reload|reload-diag|resume|txn-first|txn-fallback|txn-overwrite|txn-post|txn-all
Negative tests: err-meta|err-load|err-all|err-005|err-006|err-013|err-014|err-015
Set absolute paths in RL_ST_MODEL, VLLM_MODEL, RL_ST_DATA and RL_ST_RESULT_ROOT.
See docs/checkpoint_resume_4l8e.zh.md. The optional txn-* cases terminate their own jobs.
HELP
    exit 0 ;;
  check|preflight|reload|reload-diag|resume|txn-first|txn-fallback|txn-overwrite|txn-post|txn-all) ;;
  err-meta|err-load|err-all|err-005|err-006|err-013|err-014|err-015) ;;
  *) echo "Run bash $0 --help for usage" >&2; exit 2 ;;
esac
commit=$(git rev-parse --verify HEAD)
if [ ! -f tests/st/checkpoint_resume.py ]; then
  echo "Missing tests/st/checkpoint_resume.py in $repo" >&2
  exit 2
fi
: "${RL_ST_MODEL:?Set RL_ST_MODEL to the 4L8E HF training directory}"
: "${VLLM_MODEL:?Set VLLM_MODEL to the matching vLLM export or tested shared directory}"
: "${RL_ST_DATA:?Set RL_ST_DATA to the GSM8K parquet directory}"
: "${RL_ST_RESULT_ROOT:?Set RL_ST_RESULT_ROOT to a writable result directory}"
export RL_ST_MODEL VLLM_MODEL RL_ST_DATA RL_ST_RESULT_ROOT
for path in "$RL_ST_MODEL" "$VLLM_MODEL" "$RL_ST_DATA" "$RL_ST_RESULT_ROOT"; do
  if [[ "$path" != /* ]]; then
    echo "Use absolute paths for the model, data and result directories." >&2
    exit 2
  fi
done
export RL_ST_RESUME_MODEL=deepseek_v41_flash RL_ST_V41_MODE=validation_crop
export RL_ST_BACKEND=host HYPER_PARALLEL_PLATFORM=torch
export RL_ST_DEVICES=${RL_ST_DEVICES:-0,1,2,3,4,5,6,7}
export ASCEND_RT_VISIBLE_DEVICES="$RL_ST_DEVICES"
export RL_ST_TIMEOUT=${RL_ST_TIMEOUT:-3600} RL_ST_HCCL_BASE_PORT=${RL_ST_HCCL_BASE_PORT:-62000}
export DEEPSEEK_V41_RUNTIME=${DEEPSEEK_V41_RUNTIME:-compat}
export HF_MODEL="$RL_ST_MODEL" TRAIN_DATA="$RL_ST_DATA/train.parquet"
export EP=1 EDP_SHARD=1 CP=1 PCP=1 GLOBAL_PROMPTS=16 STEPS=4
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset RANK LOCAL_RANK WORLD_SIZE LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT ENABLE_DEEPSEEK_V4_BRIDGE
mkdir -p "$RL_ST_RESULT_ROOT"
stamp=$(date +%Y%m%d-%H%M%S)-$$
log="$RL_ST_RESULT_ROOT/$action-$stamp.log"
echo "Console log: $log"
exec > >(tee "$log") 2>&1
echo "Action=$action  commit=$commit  runtime=$DEEPSEEK_V41_RUNTIME"
echo "HF=$RL_ST_MODEL  vLLM=$VLLM_MODEL  data=$RL_ST_DATA"
unset RL_ST_ORIGINAL_4L8E_HF
effective_hf=$(python - <<'PY'
import os
from pathlib import Path
from tests.st.checkpoint_resume import resolve_4l8e_hf

try:
    print(resolve_4l8e_hf(Path(os.environ["RL_ST_MODEL"]), Path(os.environ["VLLM_MODEL"]),
                          Path(os.environ["RL_ST_RESULT_ROOT"]),
                          allow_legacy=os.getenv("RL_ST_ALLOW_LEGACY_4L8E") == "1"))
except (ValueError, OSError) as error:
    raise SystemExit(str(error)) from error
PY
)
if [[ ! "$effective_hf" -ef "$RL_ST_MODEL" ]]; then
  export RL_ST_ORIGINAL_4L8E_HF="$RL_ST_MODEL"
  export RL_ST_MODEL="$effective_hf" HF_MODEL="$effective_hf"
  echo "Legacy 4L8E override: using validation_crop in $effective_hf/config.json only"
fi
python - <<'PY'
import json, os, tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from hyper_rl.config.deepseek_v41 import checkpoint_text, validate_deepseek_v41_parallel
from tests.st.checkpoint_resume import prepare_job

def require(ok, reason):
    if not ok:
        raise SystemExit(reason)

for package in ("torch", "torch-npu", "hyper-parallel", "vllm", "vllm-ascend"):
    try:
        print(package, version(package))
    except PackageNotFoundError:
        print(package, "version metadata unavailable")
devices = [int(x) for x in os.environ["RL_ST_DEVICES"].split(",")]
require(len(set(devices)) == len(devices) == 8 and min(devices) >= 0, "Need 8 distinct device IDs")
hf, vm, data, root = [Path(os.environ[key]).resolve() for key in
                      ("RL_ST_MODEL", "VLLM_MODEL", "RL_ST_DATA", "RL_ST_RESULT_ROOT")]
for path in (hf, vm):
    require(not root.is_relative_to(path), "Keep results outside the model directories")
    cfg = checkpoint_text(path)
    dims = (cfg["num_hidden_layers"], cfg["n_routed_experts"])
    print(path, "layers/experts", dims, "top_k", cfg["num_experts_per_tok"],
          "mode", cfg.get("v41_model_mode", "undeclared"),
          "engram_layers", cfg.get("engram_layer_ids", "undeclared"))
    require(dims == (4, 8), f"Expected 4L8E in {path}")
    require(1 <= cfg["num_experts_per_tok"] <= 8, "Invalid routed top-k")
    require((path/"tokenizer.json").is_file(), f"Missing tokenizer.json in {path}")
    shards = list(path.glob("*.safetensors"))
    require(shards and all(p.stat().st_size for p in shards), f"Missing or empty safetensors in {path}")
    index = path/"model.safetensors.index.json"
    if index.is_file():
        refs = set(json.loads(index.read_text())["weight_map"].values())
        require(refs and all((path/p).is_file() for p in refs), f"Incomplete weight index in {path}")
    print("shards", len(shards), "GiB", round(sum(p.stat().st_size for p in shards)/2**30, 2))
identity = json.loads((hf/"config.json").read_text())
require(identity.get("model_type") in ("deepseek_v4", "deepseek_v41"), "Check HF model_type")
require("DeepseekV41ForCausalLM" in identity.get("architectures", []), "Check HF architectures")
require(checkpoint_text(hf).get("v41_model_mode") == "validation_crop",
        "HF must explicitly declare v41_model_mode=validation_crop. Verify the original export.")
assets = Path(os.environ.get("ENGRAM_ASSETS") or hf/"engram_assets.json")
if os.environ.get("ENGRAM_ASSETS"):
    require(assets.is_file(), f"Missing ENGRAM_ASSETS: {assets}")
if not assets.is_file():
    spec = checkpoint_text(vm)
    require(all(k in spec for k in ("v41_engram_bucket_base", "v41_engram_table_pad_multiple")),
            "Provide matching Engram assets or the two crop layout fields in the vLLM config")
print("Engram:", assets if assets.is_file() else "derive from vLLM config")
if assets.is_file():
    tables = json.loads(assets.read_text())
    print("Engram assets: layer_ids", tables.get("layer_ids", "undeclared"),
          "num_heads", tables.get("num_heads", "undeclared"))
for split in ("train", "test"):
    require((data/f"{split}.parquet").is_file(), f"Missing {split}.parquet")
validate_deepseek_v41_parallel(prepare_job("A", 18501, hf, data, root, vm), str(hf))
with tempfile.TemporaryDirectory(dir=root) as temp:
    link = Path(temp)/"test-link"
    link.symlink_to(hf/"config.json")
    require(link.is_file(), "Result directory must support symlinks")
print("4L8E configuration checks passed")
PY
case "$action" in
  check)
    python -V
    npu-smi info
    df -h "$RL_ST_RESULT_ROOT" /dev/shm
    free -h
    python -m pytest -q tests/ut/trainer/test_deepseek_v41_parallel.py::TestImageCompatibility \
      tests/ut/utils/resume_harness_checks.py tests/ut/utils/test_resume_diagnostics.py \
      tests/ut/data/test_loader_rng.py tests/ut/utils/test_checkpoint_transactions.py \
      tests/ut/utils/test_checkpoint_errors.py tests/ut/utils/test_checkpoint_integrity.py
    python -m tests.st._resume_loader_rng
    python -m pytest -q --collect-only tests/st/checkpoint_resume.py
    python - <<'PY'
import os
from pathlib import Path
import acl, torch, torch_npu, torchdata, hyper_parallel, vllm, vllm_ascend
import pyarrow.parquet as pq
print("Torch", torch.__version__, "visible NPUs", torch.npu.device_count())
if torch.npu.device_count() != 8:
    raise SystemExit("Expected 8 visible devices")
device_name = torch.npu.get_device_name(0)
print("NPU", device_name)
if any(marker in device_name for marker in ("Ascend950", "Ascend910_95")):
    try:
        from cann_ops_transformer import sparse_flash_mla_grad_metadata
    except ImportError as error:
        print("WARNING: A5 fused sparse MLA backward requires sparse_flash_mla_grad_metadata:", error)
    else:
        print("A5 sparse_flash_mla_grad_metadata import passed")
f = pq.ParquetFile(Path(os.environ["RL_ST_DATA"])/"train.parquet")
print("rows", f.metadata.num_rows, "columns", f.schema_arrow.names)
if f.metadata.num_rows < 48 or not {"question", "answer"} <= set(f.schema_arrow.names):
    raise SystemExit("Need at least 48 rows with question and answer")
PY
    ;;
  preflight|reload|reload-diag)
    export LOG_DIR="$RL_ST_RESULT_ROOT/$action-$stamp"
    export PREFLIGHT_ONLY=1 MODE=train
    export RL_ST_RELOAD_DIAG=0
    if [ "$action" = reload-diag ]; then
      export RL_ST_RELOAD_DIAG=1
    fi
    if [ "$action" != preflight ]; then
      export PREFLIGHT_ONLY=0 MODE=reload RELOAD_ATOL=0.01
    fi
    timeout -k 60s "${RL_ST_TIMEOUT}s" bash examples/gsm8k/scripts/run_deepseek_v41_parallel.sh 8 1 8 1
    ;;
  err-*)
    export STEPS=10
    python -m tests.st.checkpoint_transactions "$action"
    ;;
  txn-*)
    export STEPS=10
    python -m tests.st.checkpoint_transactions "${action#txn-}"
    ;;
  resume)
    rc=0
    python -m pytest -s -q tests/st/checkpoint_resume.py || rc=$?
    echo "pytest exit=$rc"
    exit "$rc"
    ;;
esac
echo "Completed $action"
