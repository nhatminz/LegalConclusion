#!/usr/bin/env bash
set -euo pipefail

# Paths on B200. Change a default after :- or pass the variable from the terminal.
export PROJECT_ROOT="${PROJECT_ROOT:-/workspace/storage-shared/nlp/users/minhpn19/LegalConclusion}"
export INPUT_JSONL="${INPUT_JSONL:-${PROJECT_ROOT}/input/final/final_570_rule_conclusion_revised.jsonl}"
export OUTPUT_DIR="${OUTPUT_DIR:-${PROJECT_ROOT}/outputs/evaluation}"

# Evaluated model. default uses the endpoint's thinking settings.
export GENERATOR_BASE_URL="${GENERATOR_BASE_URL:-http://127.0.0.1:8001/v1}"
export GENERATOR_MODEL="${GENERATOR_MODEL:-Qwen/Qwen3-4B}"
export GENERATOR_API_KEY="${GENERATOR_API_KEY:-EMPTY}"
export GENERATOR_THINKING_MODE="${GENERATOR_THINKING_MODE:-}"
export GENERATOR_REASONING_EFFORT="${GENERATOR_REASONING_EFFORT:-}"  # Explicit numeric budget for DeepSeek V4
export GENERATOR_MAX_OUTPUT_TOKENS="${GENERATOR_MAX_OUTPUT_TOKENS:-32768}"
export GENERATOR_CONCURRENCY="${GENERATOR_CONCURRENCY:-100}"

# Evaluation Judge. Blank mode and effort resolve to DeepSeek vLLM max=100 for the default model.
export JUDGE_BASE_URL="${JUDGE_BASE_URL:-http://172.29.116.48:8000/v1}"
export JUDGE_MODEL="${JUDGE_MODEL:-DeepSeek-V4.1-Flash-1017}"
export JUDGE_API_KEY="${JUDGE_API_KEY:-EMPTY}"
export JUDGE_THINKING_MODE="${JUDGE_THINKING_MODE:-}"
export JUDGE_REASONING_EFFORT="${JUDGE_REASONING_EFFORT:-}"  # Set only to override a compatible thinking mode
export JUDGE_MAX_OUTPUT_TOKENS="${JUDGE_MAX_OUTPUT_TOKENS:-65536}"
export JUDGE_RESPONSE_FORMAT="${JUDGE_RESPONSE_FORMAT:-json_schema}"
export JUDGE_CONCURRENCY="${JUDGE_CONCURRENCY:-100}"

# Select samples independently of batch size and concurrency.
export RUN_ID="${RUN_ID:-}"
export MODE="${MODE:-full}"  # full, judge-only, validate-only
export RESUME="${RESUME:-0}"
export LIMIT="${LIMIT:-all}"  # all reads the current dataset size, an integer caps the selection
export BATCH_SIZE="${BATCH_SIZE:-100}"
export GENERATION_JSONL="${GENERATION_JSONL:-}"  # Existing evaluation generations.jsonl for judge-only

# Timeout per API call, retries after the first call, and initial backoff in seconds.
export API_TIMEOUT_SECONDS="${API_TIMEOUT_SECONDS:-1800}"
export API_MAX_RETRIES="${API_MAX_RETRIES:-3}"
export JUDGE_JSON_RETRIES="${JUDGE_JSON_RETRIES:-2}"
export RETRY_BACKOFF_SECONDS="${RETRY_BACKOFF_SECONDS:-2}"

code_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${code_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN:-python3}" -m legal_conclusion_evaluation
