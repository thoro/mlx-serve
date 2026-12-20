#!/usr/bin/env bash
# Against a running ModelTable.dist tensor group. Pass its base ID and a configured --lora-module alias or base+glp.
# tests/test_tensor_plugin_refusal.sh http://127.0.0.1:8080 base alias [base+glp]
set -euo pipefail
if (( $# < 3 )); then
    echo "SKIP: pass server URL, base model and at least one configured variant"
    exit 0
fi
url=${1%/}
base=$2
shift 2
out=$(mktemp)
trap 'rm -f "$out"' EXIT

for model in "$@"; do
    feature=LoRA
    if [[ "$model" == "$base+glp" ]]; then feature=GLP; fi
    for stream in false true; do
        for route in chat/completions responses; do
            body=$(jq -nc --arg model "$model" --argjson stream "$stream" --arg route "$route" '
                {model: $model, stream: $stream} + if $route == "responses" then
                    {input: "Hello", max_output_tokens: 1, store: false}
                else {messages: [{role: "user", content: "Hello"}], max_tokens: 1} end')
            status=$(curl -sS --max-time 60 -o "$out" -w '%{http_code}' -H 'Content-Type: application/json' -d "$body" "$url/v1/$route")
            if [[ "$status" != 400 ]] || ! jq -e --arg feature "$feature" '
                .error.type == "invalid_request_error" and (.error.message | contains($feature) and contains("tensor"))' "$out" >/dev/null; then
                echo "FAIL: $route $feature stream=$stream returned HTTP $status"
                cat "$out"
                exit 1
            fi
        done
    done
done
# The next plain request still reaches both ranks.
curl -fsS --max-time 60 -H 'Content-Type: application/json' "$url/v1/chat/completions" \
    -d "$(jq -nc --arg model "$base" '{model:$model,messages:[{role:"user",content:"Hello"}],max_tokens:1}')" |
    jq -e '.choices | length == 1' >/dev/null
echo "PASS: named HTTP 400 before streaming, then plain text"
