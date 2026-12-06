#!/usr/bin/env bash
#
# run_qwen4_35b.sh
#
# Builds infernix-serve and starts it for Qwen4-35B-A3B-NVFP4-Infernix on DGX Spark GB10.
# Automatically sets --model-id to the commit hash so benchmarks can target the exact build version.
#
# Usage:
#   ./tools/run_qwen4_35b.sh [options]
#
# Examples:
#   ./tools/run_qwen4_35b.sh
#   ./tools/run_qwen4_35b.sh --port 8000 --max-concurrency 8
#   NGRAM_RESIDENCY=volume ./tools/run_qwen4_35b.sh
#
# Options:
#   --port PORT           Listen port (default: 8000)
#   --host HOST           Listen host (default: 0.0.0.0)
#   --model-id ID         Explicit model ID override (default: extracted commit hash)
#   --max-context N       Max context length (default: 262144)
#   --max-concurrency N   Max concurrency (default: 8)
#   --reasoning-effort E  Default template reasoning effort: xhigh, high, low, off (default: high)
#   -h, --help            Show this help message and exit
#
# Environment overrides:
#   MODEL_PATH / DRAFT_PATH / NGRAM_PATH / NGRAM_RESIDENCY (default: ram) / NGRAM_CACHE_MIB (default: 16384)
#   KV_DTYPE (default: int8), KV_CAPACITY (default: 524288), PREFILL_CHUNK (default: 16384)
#   HOST_CONTEXT_MIB (default: 4096)
#   VISION (default: 1)
#   SPEC_BACKEND (default: dflash2; set mtp to use MTP), DRAFT_TOKENS (default: auto), NGRAM_DRAFT_TOKENS (default: 31), NGRAM_MIN_MATCH (default: 8)
#   INFERNIX_NGRAM_WIDTH_COST (optional override)
#   THINKING_FLAG (default: empty), REASONING_EFFORT (default: high), REASONING_LOOP (default: conclude)
#   RESTORE_TOOL_REASONING (default: 1), CHAT_TEMPLATE_PATH (default: empty -> use bundled template)
#   EXPERT_TAIL_SKIP (default: 0)
#   INFERNIX_DRAFT_EXPERT_PRUNE (default: 0.10; set 0.0 for exact top-8 draft verify)
#   SKIP_BUILD=1 to skip rebuilding infernix-serve
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

MODELS_DIR="/opt/etc/models"
MODEL_DIR="${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix"
MODEL_PATH="${MODEL_PATH:-${MODEL_DIR}/Qwen4-35B-A3B-NVFP4-FastQ-RHT16-Infernix.infernix}"
DRAFT_PATH="${DRAFT_PATH:-${MODELS_DIR}/Qwen4-35B-A3B-Dflash2/Qwen4-35B-A3B-DFlash2-Infernix.infernix}"
NGRAM_PATH="${NGRAM_PATH:-${MODELS_DIR}/Qwen4-35B-A3B-NVFP4-Infernix/Qwen4-35B-A3B-NVFP4-Infernix.infernix.ngram}"
NGRAM_RESIDENCY="${NGRAM_RESIDENCY:-ram}"
NGRAM_CACHE_MIB="${NGRAM_CACHE_MIB:-16384}"

KV_DTYPE="${KV_DTYPE:-int8}"
NGRAM_DRAFT_TOKENS="${NGRAM_DRAFT_TOKENS:-31}"
NGRAM_MIN_MATCH="${NGRAM_MIN_MATCH:-8}"
PREFILL_CHUNK="${PREFILL_CHUNK:-16384}"
KV_CAPACITY="${KV_CAPACITY:-524288}"
HOST_CONTEXT_MIB="${HOST_CONTEXT_MIB:-4096}"
THINKING_FLAG="${THINKING_FLAG:-}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
REASONING_LOOP="${REASONING_LOOP:-conclude}"
RESTORE_TOOL_REASONING="${RESTORE_TOOL_REASONING:-1}"
CHAT_TEMPLATE_PATH="${CHAT_TEMPLATE_PATH:-${REPO_ROOT}/tools/chat_templates/qwen4_35b-a3b.jinja}"

HOST="0.0.0.0"
PORT="8000"
MAX_CONTEXT="262144"
MAX_CONCURRENCY="${MAX_CONCURRENCY:-8}"
EXPLICIT_MODEL_ID=""
SPEC_BACKEND="${SPEC_BACKEND:-mtp}"
DRAFT_TOKENS="${DRAFT_TOKENS:-auto}"
VISION="${VISION:-1}"
EXPERT_TAIL_SKIP="${EXPERT_TAIL_SKIP:-0}"
EXPERT_A4="${EXPERT_A4:-1}"
INFERNIX_DRAFT_EXPERT_PRUNE="${INFERNIX_DRAFT_EXPERT_PRUNE:-0.10}"
INFERNIX_TMP_NGRAM_PARALLEL_GATHER=1

# Parse options
while [[ $# -gt 0 ]]; do
    case "$1" in
        --port)
            PORT="$2"
            shift 2
            ;;
        --host)
            HOST="$2"
            shift 2
            ;;
        --model-id)
            EXPLICIT_MODEL_ID="$2"
            shift 2
            ;;
        --max-context)
            MAX_CONTEXT="$2"
            shift 2
            ;;
        --max-concurrency)
            MAX_CONCURRENCY="$2"
            shift 2
            ;;
        --reasoning-effort)
            REASONING_EFFORT="$2"
            shift 2
            ;;
        -h|--help)
            sed -ne '/^#/!q;s/^# //;2,$p' "$0"
            exit 0
            ;;
        *)
            echo "Error: Unknown argument '$1'." >&2
            exit 1
            ;;
    esac
done

if [[ ! -f "${MODEL_PATH}" ]]; then
    echo "Error: Model weights not found: ${MODEL_PATH}" >&2
    exit 1
fi
if [[ ! -e "${NGRAM_PATH}" ]]; then
    echo "Error: N-gram volume not found: ${NGRAM_PATH}" >&2
    exit 1
fi
if [[ "${SPEC_BACKEND}" == "dflash2" && ! -f "${DRAFT_PATH}" ]]; then
    echo "Error: DFlash2 draft model not found: ${DRAFT_PATH}" >&2
    exit 1
fi

# Build infernix-serve (incremental) and run only this binary
BINARY_PATH="${REPO_ROOT}/build-native/apps/infernix-serve"
if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
    echo "Building infernix-serve..."
    cmake --build "${REPO_ROOT}/build-native" --target infernix-serve --parallel "$(nproc)"
fi
if [[ ! -x "${BINARY_PATH}" ]]; then
    echo "Error: infernix-serve binary not found after build: ${BINARY_PATH}" >&2
    exit 1
fi

# Model ID defaults to the current commit hash
if [[ -n "${EXPLICIT_MODEL_ID}" ]]; then
    MODEL_ID="${EXPLICIT_MODEL_ID}"
elif git -C "${REPO_ROOT}" rev-parse --short=8 HEAD >/dev/null 2>&1; then
    MODEL_ID="$(git -C "${REPO_ROOT}" rev-parse --short=8 HEAD)"
else
    MODEL_ID="qwen4-35b-a3b-nvfp4"
fi

NGRAM_DETAIL="${NGRAM_RESIDENCY}"
if [[ "${NGRAM_RESIDENCY}" == "volume" ]]; then
    NGRAM_DETAIL="${NGRAM_RESIDENCY}, ${NGRAM_CACHE_MIB} MiB cache"
fi

echo "========================================================================================"
echo " INFERNIX SERVER LAUNCHER (Qwen4-35B-A3B-NVFP4, GB10 sm_121a)"
echo "========================================================================================"
echo " Binary          : ${BINARY_PATH}"
echo " Model ID        : ${MODEL_ID}"
echo " Model Weights   : ${MODEL_PATH}"
if [[ "${SPEC_BACKEND}" == "dflash2" ]]; then
    echo " Draft Model     : ${DRAFT_PATH}"
fi
echo " N-gram Volume   : ${NGRAM_PATH} (${NGRAM_DETAIL})"
echo " KV Dtype        : ${KV_DTYPE}"
echo " Listen Endpoint : http://${HOST}:${PORT}/v1"
echo " Max Context     : ${MAX_CONTEXT} tokens"
echo " Max Concurrency : ${MAX_CONCURRENCY}"
echo " Speculative     : ${SPEC_BACKEND} (${DRAFT_TOKENS}) + N-gram (${NGRAM_DRAFT_TOKENS} drafts, min-match ${NGRAM_MIN_MATCH})"
echo " Reasoning Effort: ${REASONING_EFFORT}"
echo " Expert Tail-Skip: ${EXPERT_TAIL_SKIP}"
echo " Expert A4 Act   : ${EXPERT_A4}"
echo " Draft Prune Tau : ${INFERNIX_DRAFT_EXPERT_PRUNE}"
echo "========================================================================================"
echo

export INFERNIX_EXPERTS_ON_GPU=1
export INFERNIX_DRAFT_EXPERT_PRUNE
export INFERNIX_TMP_NGRAM_PARALLEL_GATHER
if [[ -n "${INFERNIX_NGRAM_WIDTH_COST:-}" ]]; then
    export INFERNIX_NGRAM_WIDTH_COST
fi

EXPERT_TAIL_SKIP_ARGS=()
if [[ "${EXPERT_TAIL_SKIP}" != "0" ]]; then
    EXPERT_TAIL_SKIP_ARGS=(--expert-tail-skip "${EXPERT_TAIL_SKIP}")
fi

EXPERT_A4_ARGS=()
if [[ "${EXPERT_A4}" == "1" ]]; then
    EXPERT_A4_ARGS=(--expert-a4-activations)
fi

VISION_ARGS=()
if [[ "${VISION}" == "1" ]]; then
    VISION_ARGS=(--vision)
fi

THINKING_ARGS=()
if [[ -n "${THINKING_FLAG}" ]]; then
    THINKING_ARGS=("${THINKING_FLAG}")
fi

REASONING_ARGS=()
if [[ -n "${REASONING_EFFORT}" ]]; then
    REASONING_ARGS=(--reasoning-effort "${REASONING_EFFORT}")
fi

RESTORE_ARGS=()
if [[ "${RESTORE_TOOL_REASONING}" == "1" ]]; then
    RESTORE_ARGS=(--restore-tool-reasoning)
fi

CHAT_TEMPLATE_ARGS=()
if [[ -n "${CHAT_TEMPLATE_PATH}" ]]; then
    CHAT_TEMPLATE_ARGS=(--chat-template "${CHAT_TEMPLATE_PATH}")
fi

SPEC_ARGS=(--spec "${SPEC_BACKEND}" --draft-tokens "${DRAFT_TOKENS}")
if [[ "${SPEC_BACKEND}" == "dflash2" ]]; then
    SPEC_ARGS+=(--draft-model "${DRAFT_PATH}")
fi

exec "${BINARY_PATH}" "${MODEL_PATH}" \
    "${EXPERT_TAIL_SKIP_ARGS[@]}" \
    "${EXPERT_A4_ARGS[@]}" \
    "${VISION_ARGS[@]}" \
    "${SPEC_ARGS[@]}" \
    --ngram-volume "${NGRAM_PATH}" \
    --ngram-residency "${NGRAM_RESIDENCY}" \
    --ngram-cache-mib "${NGRAM_CACHE_MIB}" \
    --kv-dtype "${KV_DTYPE}" \
    --ngram-draft-tokens "${NGRAM_DRAFT_TOKENS}" \
    --ngram-min-match "${NGRAM_MIN_MATCH}" \
    --temperature 1.0 \
    --top-p 0.9 \
    --min-p 0.1 \
    --top-k 20 \
    --lm-head-draft \
    --prefill-chunk "${PREFILL_CHUNK}" \
    --kv-capacity "${KV_CAPACITY}" \
    --default-max-tokens 32768 \
    --preserve-thinking \
    "${CHAT_TEMPLATE_ARGS[@]}" \
    "${RESTORE_ARGS[@]}" \
    "${THINKING_ARGS[@]}" \
    "${REASONING_ARGS[@]}" \
    --reasoning-loop "${REASONING_LOOP}" \
    --host-context-mib "${HOST_CONTEXT_MIB}" \
    --tolerant-tool-calls \
    --max-context "${MAX_CONTEXT}" \
    --max-concurrency "${MAX_CONCURRENCY}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --model-id "${MODEL_ID}" \
    --request-log-jsonl requests.jsonl \
    ${EXTRA_ARGS:-}
