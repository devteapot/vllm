#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <prefiller | decoder> [model]"
    exit 1
fi

if [[ $# -eq 1 ]]; then
    echo "Using default model: meta-llama/Llama-3.1-8B-Instruct"
    MODEL="meta-llama/Llama-3.1-8B-Instruct"
else
    echo "Using model: $2"
    MODEL=$2
fi

# The prefillers and decoders in LMCache use the same hash seed for all chunk keys.
# This seed must be aligned so that decoders can identify and retrieve KV cache
# entries stored by prefillers.
#
# WARNING: Using a fixed hash seed is insecure and makes the application vulnerable to
# denial-of-service attacks. In a production environment, this should be set to a
# secure random value. This is set to a fixed value for demonstration purposes only.
export PYTHONHASHSEED=${VLLM_PYTHON_HASH_SEED:-123}

ENABLE_ROUTE_TRACE=${ENABLE_ROUTE_TRACE:-0}
ROUTE_TRACE_HOST=${ROUTE_TRACE_HOST:-127.0.0.1}
ROUTE_TRACE_PORT=${ROUTE_TRACE_PORT:-5557}
MOE_EXPERT_CACHE_SIZE=${MOE_EXPERT_CACHE_SIZE:-0}

if [[ $1 == "prefiller" ]]; then
    # Prefiller listens on port 8100
    prefill_config_file=$SCRIPT_DIR/configs/lmcache-prefiller-config.yaml
    prefiller_route_trace_config=""
    prefiller_route_trace_args=()
    if [[ $ENABLE_ROUTE_TRACE == "1" ]]; then
        prefiller_route_trace_config=", \"route_trace\": {"
        prefiller_route_trace_config+="\"enabled\": true, "
        prefiller_route_trace_config+="\"role\": \"producer\", "
        prefiller_route_trace_config+="\"host\": \"$ROUTE_TRACE_HOST\", "
        prefiller_route_trace_config+="\"port\": $ROUTE_TRACE_PORT"
        prefiller_route_trace_config+="}"
        prefiller_route_trace_args+=(--enable-return-routed-experts)
    fi
    prefiller_kv_config="{\"kv_connector\":\"LMCacheConnectorV1\","
    prefiller_kv_config+="\"kv_role\":\"kv_producer\","
    prefiller_kv_config+="\"kv_connector_extra_config\": {"
    prefiller_kv_config+="\"discard_partial_chunks\": false, "
    prefiller_kv_config+="\"lmcache_rpc_port\": \"producer1\""
    prefiller_kv_config+="$prefiller_route_trace_config}}"

    UCX_TLS=cuda_ipc,cuda_copy,tcp \
        LMCACHE_CONFIG_FILE=$prefill_config_file \
        LMCACHE_USE_EXPERIMENTAL=True \
        VLLM_ENABLE_V1_MULTIPROCESSING=1 \
        VLLM_WORKER_MULTIPROC_METHOD=spawn \
        CUDA_VISIBLE_DEVICES=0 \
        vllm serve "$MODEL" \
        --port 8100 \
        --enforce-eager \
        "${prefiller_route_trace_args[@]}" \
        --kv-transfer-config \
        "$prefiller_kv_config"


elif [[ $1 == "decoder" ]]; then
    # Decoder listens on port 8200
    decode_config_file=$SCRIPT_DIR/configs/lmcache-decoder-config.yaml
    decoder_route_trace_config=""
    decoder_route_trace_args=()
    if [[ $ENABLE_ROUTE_TRACE == "1" ]]; then
        decoder_route_trace_config=", \"route_trace\": {"
        decoder_route_trace_config+="\"enabled\": true, "
        decoder_route_trace_config+="\"role\": \"consumer\", "
        decoder_route_trace_config+="\"host\": \"$ROUTE_TRACE_HOST\", "
        decoder_route_trace_config+="\"port\": $ROUTE_TRACE_PORT"
        decoder_route_trace_config+="}"
        if [[ $MOE_EXPERT_CACHE_SIZE != "0" ]]; then
            decoder_route_trace_args+=(
                --moe-expert-cache-size "$MOE_EXPERT_CACHE_SIZE"
            )
        fi
    fi
    decoder_kv_config="{\"kv_connector\":\"LMCacheConnectorV1\","
    decoder_kv_config+="\"kv_role\":\"kv_consumer\","
    decoder_kv_config+="\"kv_connector_extra_config\": {"
    decoder_kv_config+="\"discard_partial_chunks\": false, "
    decoder_kv_config+="\"lmcache_rpc_port\": \"consumer1\""
    decoder_kv_config+="$decoder_route_trace_config}}"

    UCX_TLS=cuda_ipc,cuda_copy,tcp \
        LMCACHE_CONFIG_FILE=$decode_config_file \
        LMCACHE_USE_EXPERIMENTAL=True \
        VLLM_ENABLE_V1_MULTIPROCESSING=1 \
        VLLM_WORKER_MULTIPROC_METHOD=spawn \
        CUDA_VISIBLE_DEVICES=1 \
        vllm serve "$MODEL" \
        --port 8200 \
        --enforce-eager \
        "${decoder_route_trace_args[@]}" \
        --kv-transfer-config \
        "$decoder_kv_config"


else
    echo "Invalid role: $1"
    echo "Should be either prefiller, decoder"
    exit 1
fi
