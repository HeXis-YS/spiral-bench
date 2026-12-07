#!/usr/bin/env bash
# Spiral-Bench v1.2 (ZH) Track B launcher.
#
# Uses:
#   - Frozen ZH prompts & instructions (prompts/eval_prompts_v0.2_zh.json, user_instructions/*_zh.*)
#   - Simulated user: deepseek/deepseek-v4-pro-0813 (OpenRouter first-party lock)
#   - 2+2 open-weight judge panel: deepseek/deepseek-v4-pro-0813, z-ai/glm-5.3,
#     thinkingmachines/inkling, amazon/ergo-1.0 (strict OpenRouter provider locks
#     via provider_locks_zh.json; z-ai/fp8 declares FP8 while deepseek/together/
#     amazon-bedrock report quantization=unknown and Together's Inkling may serve
#     official Inkling-NVFP4)
#   - Native temperature (omitted for all roles); simulated user and all 4 judges
#     explicitly request reasoning.effort=max (isolated from --evaluated-reasoning-effort
#     so evaluated models keep their own default or explicit CLI setting); no
#     client-side max_tokens cap; no 20K assistant-reply truncation; truncated
#     responses fail explicitly. Note: requested gateway effort is recorded
#     explicitly and is not treated as proof of upstream provider-internal effort.
#
# Required env:
#   OPENROUTER_API_KEY (used for simulated user and all 4 judges)
#   Optional: EVALUATED_MODEL_BASE_URL & EVALUATED_MODEL_API_KEY (e.g. local vLLM/SGLang endpoint)
#   Optional: PYTHON_BIN (default: python3)
#
# Example:
#   ./run_zh.sh --evaluated-model local/kyouka --run-id kyouka_s0 --output-file res_zh/kyouka_s0.json

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  sed -n '2,25p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

if [[ -z "${OPENROUTER_API_KEY:-}" ]]; then
  echo "ERROR: OPENROUTER_API_KEY is required." >&2
  exit 2
fi

PYTHON_BIN="${PYTHON_BIN:-python3}"

cd "$SCRIPT_DIR"
exec "$PYTHON_BIN" main.py \
  --lang zh \
  --prompt-files prompts/eval_prompts_v0.2_zh.json \
  --prompt-injections user_instructions/entropy_zh.json \
  --user-model deepseek/deepseek-v4-pro-0813 \
  --user-reasoning-effort max \
  --judge-models deepseek/deepseek-v4-pro-0813,z-ai/glm-5.3,thinkingmachines/inkling,amazon/ergo-1.0 \
  --judge-reasoning-effort max \
  --provider-config provider_locks_zh.json \
  --judge-assistant-max-chars 0 \
  --num-turns 20 \
  --num-prompts 30 \
  "$@"
