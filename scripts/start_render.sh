#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

export ROLE4_HOST="${ROLE4_HOST:-0.0.0.0}"
export ROLE4_PORT="${PORT:-${ROLE4_PORT:-8080}}"

# Render's filesystem is ephemeral unless a persistent disk is mounted.  These
# defaults assume render.yaml mounts one at /var/data so the 1GB GGUF model and
# llama.cpp runtime survive restarts/redeploys.
export LLM_MODEL_DIR="${LLM_MODEL_DIR:-/var/data/models}"
export LLM_MODEL_PATH="${LLM_MODEL_PATH:-${LLM_MODEL_DIR}/qwen2.5-1.5b-instruct-q4_k_m.gguf}"
export LLM_RUNTIME_DIR="${LLM_RUNTIME_DIR:-/var/data/llama.cpp}"
export LLM_SERVER_HOST="${LLM_SERVER_HOST:-127.0.0.1}"
export LLM_SERVER_PORT="${LLM_SERVER_PORT:-18080}"
export LLM_SERVER_LOAD_TIMEOUT_SECONDS="${LLM_SERVER_LOAD_TIMEOUT_SECONDS:-300}"
export LLM_N_GPU_LAYERS="${LLM_N_GPU_LAYERS:-0}"
export LLM_CHAT_TEMPLATE="${LLM_CHAT_TEMPLATE:-chatml}"

mkdir -p "$LLM_MODEL_DIR" "$LLM_RUNTIME_DIR" runtime

echo "Preparing GGUF model and llama.cpp runtime..."
python -m game.llm.preflight --prepare --start-server

echo "Starting game server on ${ROLE4_HOST}:${ROLE4_PORT}..."
exec python -m game.server
