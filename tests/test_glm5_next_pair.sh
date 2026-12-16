#!/bin/bash
# Run on 001 after the GLM worker has joined the idle server.
set -euo pipefail
if [[ -z ${GLM5_PAIR_URL:-} ]]; then echo "SKIP: GLM5_PAIR_URL not set"; exit 0; fi
deadline=${GLM5_PAIR_DEADLINE:-$(($(date +%s) + 780))}
post() {
    local left=$((deadline - $(date +%s)))
    if ((left <= 0)); then echo 'Pair probe timed out' >&2; return 1; fi
    curl -fsS --connect-timeout 5 --max-time "$left" -H 'Content-Type: application/json' \
        --data "$2" "$GLM5_PAIR_URL/$1"
}
chat() {
    local body
    body=$(jq -nc --arg q "$1" '{model:"pack",messages:[{role:"user",content:$q}],
        enable_thinking:false,temperature:0,max_tokens:24,stream:false}')
    post v1/chat/completions "$body" | jq -er '
        select((.usage.prompt_tokens_details.cached_tokens // 0) == 0) |
        .choices[0].message.content | select(type == "string" and length > 0)'
}
cluster() {
    curl -fsS --max-time 5 "$GLM5_PAIR_URL/props" | jq -ce '
        .cluster | select(.mode == "tensor" and .size == 2 and .model == "pack" and
                          .joined and .worker_model == "ok" and (.worker_gone | not))'
}

command -v jq >/dev/null
cluster
post v1/load-model "$(jq -nc --arg model "$HOME/glm53/pack" '{model:$model}')"
echo
question='What is 17 plus 25? Reply with only the number.'
first=$(chat "$question")
echo "Sum = $first"
capital=$(chat 'Name the capital of France. One word.')
echo "Capital = $capital"
again=$(chat "$question")
[[ "$first" == "$again" ]] || { echo "Greedy replay differed: $again" >&2; exit 1; }
[[ "$first" == *42* && "$capital" == *Paris* ]] || { echo 'Unexpected short answers' >&2; exit 1; }

# The Ollama adapter starts eval_duration at the first visible delta. Exclude that token.
before=$(cluster | jq -er 'select(.worker_ready and .expert_shards == 2) | .exchanges')
post api/generate '{"model":"pack","raw":true,"stream":false,
    "prompt":"Count from 1 through 500, separated by commas.\n1, 2, 3, 4, 5, 6, 7, 8,",
    "options":{"temperature":0,"num_predict":160}}' | jq -e '
    if .done and .eval_count >= 129 and .eval_duration > 0 and (.response | length) > 0
    then {response, prompt_eval_count, eval_count, eval_duration,
          decode_tokens:(.eval_count-1), tokens_per_second:((.eval_count-1)*1e9/.eval_duration)}
    else error("Incomplete decode timing: \(.)") end'
cluster | jq -e --argjson before "$before" 'select(.worker_ready and .exchanges >= $before + 128)'
