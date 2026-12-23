#!/usr/bin/env bash
# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
# Invoke with bash. All model and data paths can be supplied outside the checkout.
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$repo${PYTHONPATH:+:$PYTHONPATH}"
export HYPER_PARALLEL_PLATFORM=torch
export PYTHONDONTWRITEBYTECODE=1
export DS_EP_RUN=1
export DS_EP="${DS_EP:-4}"
export DS_EP_CROP="${DS_EP_CROP:-$repo/../v41-crop}"
export RL_ST_DATA="${RL_ST_DATA:-$repo/../gsm8k}"
export RL_ST_RESULT_ROOT="${RL_ST_RESULT_ROOT:-$repo/output}"
export RL_ST_DEVICES="${RL_ST_DEVICES:-${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}}"
export RL_ST_TIMEOUT="${RL_ST_TIMEOUT:-3600}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
test_file="$repo/tests/st/test_deepseek_v41_ep.py"
export DS_VLLM_EP=0
unset DS_EP_PARITY DS_PARITY_CASE
case "${1:-help}" in
    doctor)
        unset VLLM_PLUGINS
        export ASCEND_RT_VISIBLE_DEVICES="$RL_ST_DEVICES"
        exec python - <<'PY'
from importlib import metadata
import torch
import torch_npu
from vllm import ModelRegistry
from tests.st.deepseek_v41_ep import ARCH, require

for package in ("hyper-parallel", "torch", "torch-npu", "vllm", "vllm-ascend", "transformers"):
    print(package, metadata.version(package))
require(torch.npu.device_count() == 8, "Expected eight visible NPUs")
plugins = metadata.entry_points(group="vllm.general_plugins")
require(any(p.name == "hyper_rl" and p.value == "hyper_rl.rollout.vllm_plugin:install_runtime_hooks"
            for p in plugins), "Missing Hyper-RL vLLM plugin. See docker/install_runtime.sh")
require(ARCH in ModelRegistry.get_supported_archs(), f"vLLM does not register {ARCH}")
print("NPU count, plugin and native architecture registration passed. Kernel behavior still needs a real run.")
PY
        ;;
    prepare)
        shift
        exec python -m tests.st._deepseek_v41_crop --output "$DS_EP_CROP" "$@"
        ;;
    repair-indexer|repair-rollout)
        exec python - "$1" <<'PY'
from pathlib import Path
import os
import sys
from tests.st.deepseek_v41_ep import repair_rollout

repair_rollout(Path(os.environ["DS_EP_CROP"]), indexer_only=sys.argv[1] == "repair-indexer")
PY
        ;;
    check)
        exec python - <<'PY'
from pathlib import Path
import os
from tests.st.deepseek_v41_ep import preflight, read_json

root = Path(os.environ["DS_EP_CROP"])
ep = int(os.environ["DS_EP"])
manifest = read_json(root / "crop.json")
rollout = not manifest["actor_only"] and manifest.get("profile") != "2l16e"
config = preflight(root, Path(os.environ["RL_ST_DATA"]), ep, rollout=rollout)
print(f"Input checks passed: layers={config['num_hidden_layers']} EP={ep} "
      f"experts/rank={config['n_routed_experts'] // ep} top_k={config['num_experts_per_tok']} "
      f"native_rollout_files={rollout}")
PY
        ;;
    compare) target="$test_file::test_deepseek_v41_ep_forward" ;;
    parity-report)
        exec python - "${2:?Provide the 3L16E parity result directory}" <<'PY'
from pathlib import Path
import sys
from tests.st.deepseek_v41_ep import check_parity, read_json

root = Path(sys.argv[1]).resolve()
first = root / ("ep1" if (root / "ep1").is_dir() else "ep8") / "rank0.json"
case = read_json(first).get("parity_case", "a")
check_parity(root, {"num_hidden_layers": 3, "n_routed_experts": 16, "num_experts_per_tok": 6}, case)
print((root / "parity.json").read_text(encoding="utf-8"))
PY
        ;;
    parity|parity-a|parity-b|parity-b1|parity-b8|parity-c|parity-d|parity-e|parity-f|parity-g|parity-h|parity-i|parity-extra|parity-all)
        export DS_EP=8 DS_EP_PARITY=1 DS_PARITY_CASE="${1#parity-}"
        if [[ "$1" == parity ]]; then export DS_PARITY_CASE=a; fi
        target="$test_file::test_deepseek_v41_ep_parity"
        ;;
    rl) target="$test_file::test_deepseek_v41_ep_grpo" ;;
    rl-ep) export DS_VLLM_EP=1; target="$test_file::test_deepseek_v41_ep_grpo" ;;
    both) target="$test_file" ;;
    *)
        echo 'Usage: bash scripts/run_deepseek_v41_ep.sh prepare --source DIR [--profile 3l16e|2l16e|4l8e]'
        echo '       bash scripts/run_deepseek_v41_ep.sh prepare --source DIR --layers N [--actor-only]'
        echo '       bash scripts/run_deepseek_v41_ep.sh parity-report RESULT_DIR'
        echo '       bash scripts/run_deepseek_v41_ep.sh parity-{a,b,b1,b8,c,d,e,f,g,h,i,extra,all}'
        echo '       bash scripts/run_deepseek_v41_ep.sh doctor|repair-rollout|repair-indexer|check|compare|parity|rl|rl-ep|both'
        exit 2
        ;;
esac
exec python -m pytest -s -q -x -p no:cacheprovider "$target"
