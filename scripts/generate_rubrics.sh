#!/usr/bin/env bash
set -euo pipefail

# Sửa giá trị sau :- để đổi mặc định. Biến khác rỗng từ terminal được ưu tiên.
# Cấu hình dùng chung cho Generator và Quality Judge.
export BASE_URL="${BASE_URL:-http://172.29.116.48:8000/v1}"
export MODEL="${MODEL:-DeepSeek-V4.1-Flash-1017}"
export THINKING_MODE="${THINKING_MODE:-deepseek_vllm_max}"  # default bỏ chat_template_kwargs
export REASONING_EFFORT="${REASONING_EFFORT:-}"  # 1–100 hoặc low, high, xhigh, max
export MAX_OUTPUT_TOKENS="${MAX_OUTPUT_TOKENS:-65536}"
export RESPONSE_FORMAT="${RESPONSE_FORMAT:-json_schema}"

# Generator. Giá trị trống dùng cấu hình chung.
export GENERATOR_BASE_URL="${GENERATOR_BASE_URL:-}"
export GENERATOR_MODEL="${GENERATOR_MODEL:-}"
export GENERATOR_THINKING_MODE="${GENERATOR_THINKING_MODE:-}"
export GENERATOR_REASONING_EFFORT="${GENERATOR_REASONING_EFFORT:-}"
export GENERATOR_MAX_OUTPUT_TOKENS="${GENERATOR_MAX_OUTPUT_TOKENS:-}"
export GENERATOR_RESPONSE_FORMAT="${GENERATOR_RESPONSE_FORMAT:-}"

# Quality Judge. Giá trị trống dùng cấu hình chung.
export JUDGE_BASE_URL="${JUDGE_BASE_URL:-}"
export JUDGE_MODEL="${JUDGE_MODEL:-}"
export JUDGE_THINKING_MODE="${JUDGE_THINKING_MODE:-}"
export JUDGE_REASONING_EFFORT="${JUDGE_REASONING_EFFORT:-}"
export JUDGE_MAX_OUTPUT_TOKENS="${JUDGE_MAX_OUTPUT_TOKENS:-}"
export JUDGE_RESPONSE_FORMAT="${JUDGE_RESPONSE_FORMAT:-}"

# Dùng API_KEY chung hoặc đặt GENERATOR_API_KEY và JUDGE_API_KEY qua môi trường.
# CONCURRENCY là số sample chạy đồng thời trong toàn bộ Generator–Judge workflow.
export CONCURRENCY="${CONCURRENCY:-100}"  # 1–100
export BATCH_SIZE="${BATCH_SIZE:-100}"
export LIMIT="${LIMIT:-all}"  # Ví dụ 10 để chạy 10 sample đầu tiên
export EXPECTED_COUNT="${EXPECTED_COUNT:-570}"
export RUN_ID="${RUN_ID:-}"
export RESUME="${RESUME:-0}"

export PROJECT_ROOT="${PROJECT_ROOT:-/workspace/storage-shared/nlp/users/minhpn19/LegalConclusion}"
# Khi để trống, Python suy ra các đường dẫn từ PROJECT_ROOT và LIMIT.
export INPUT_JSONL="${INPUT_JSONL:-}"
export FINAL_OUTPUT_JSONL="${FINAL_OUTPUT_JSONL:-}"
export OUTPUT_DIR="${OUTPUT_DIR:-}"

export API_TIMEOUT_SECONDS="${API_TIMEOUT_SECONDS:-1800}"
export API_MAX_RETRIES="${API_MAX_RETRIES:-3}"
export JSON_RETRIES="${JSON_RETRIES:-2}"
export RETRY_BACKOFF_SECONDS="${RETRY_BACKOFF_SECONDS:-2}"

code_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${code_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN:-python3}" -m legal_conclusion
