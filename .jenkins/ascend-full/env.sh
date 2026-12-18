# The worker initializes its CANN and ATB environment before entering the job.
# Optionally load a compatible C++ runtime explicitly selected by the worker.
if [[ -n ${HYPER_RL_CXX_LIB:-} ]]; then
    if [[ ! -d "$HYPER_RL_CXX_LIB" ]]; then
        echo "Missing C++ runtime directory: $HYPER_RL_CXX_LIB" >&2
        return 1
    fi
    export LD_LIBRARY_PATH="$HYPER_RL_CXX_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
