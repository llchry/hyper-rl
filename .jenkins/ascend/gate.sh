#!/usr/bin/env bash
# Run on a Linux aarch64 worker with the Ascend toolkit environment loaded.
set -euo pipefail
project=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
cd "$project/../.."
case "${1:-}" in
    ut) suite=(tests/ut) ;;
    st-pr) suite=(tests/st/test_async_training.py::test_async_grpo_gloo) ;;
    st-grpo|st-consistency)
        project="$project/../ascend-full"
        : "${RL_ST_DEVICES:?Supply the 8 physical NPUs allocated on one host}"
        : "${RL_ST_MODEL:?Supply the full Qwen3-30B-A3B checkpoint directory}"
        : "${RL_ST_DATA:?Supply the RL parquet directory}"
        export RL_ST_BACKEND=host RL_ST_REQUIRED=1
        export RL_ST_TIMEOUT="${RL_ST_TIMEOUT:-3600}"
        export HCCL_IF_BASE_PORT="${RL_ST_HCCL_BASE_PORT:-62000}"
        export HCCL_NPU_SOCKET_PORT_RANGE="$HCCL_IF_BASE_PORT-$((HCCL_IF_BASE_PORT + 99))"
        if [[ $1 == st-grpo ]]; then
            suite=('tests/st/test_rl_st.py::test_rl_system[grpo-moe-8npu]')
        else
            suite=(tests/st/test_unified_execution.py::test_grpo_model_consistency)
        fi
        ;;
    *) echo "Usage: bash .jenkins/ascend/gate.sh {ut|st-pr|st-grpo|st-consistency}" >&2; exit 2 ;;
esac
shift
export HYPER_PARALLEL_PLATFORM=torch
# Local agent gateways and colocated vLLM both use loopback on proxied workers.
export no_proxy="${no_proxy:-},${NO_PROXY:-},localhost,127.0.0.1,::1"
export NO_PROXY="$no_proxy"
uv sync --project "$project" --locked --python 3.12
uv run --project "$project" --no-sync python -m pytest "${suite[@]}" "$@"
