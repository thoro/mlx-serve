#!/bin/bash
# On 001 after join. Every phase uses the same reference file and Unix deadline.
set -Eeuo pipefail
phase=${1:-}
trap 'echo "GLM probe failed in $phase at line $LINENO ($BASH_COMMAND)" >&2' ERR
if [[ -z ${GLM5_PAIR_URL:-} ]]; then echo "SKIP: GLM5_PAIR_URL not set"; exit 0; fi
compare=0
tasks=${3:-}
lossy=0
lengths=(512 512 1024 2048 4096 4096 8192 16384)
mode=
case $phase in
    dsa_one_p|kda_int8|both) width=16384; lossy=1 ;;
    reference) width=1 ;;
    decode-probe) width=16384 ;;
    chunked|profile|bf16) width=2048 ;;
    wide|overlap|twolink|half|reuse|combine) width=16384 ;;
    best|fp8direct|split|split+mhc|split+mhc-base|split+mhc-choice|split+mhc-tiled|split+mhc-nodrain|split+mhc-ckptorder|split+mhc-kda160|split+mhc-single|split+mhc-down2x2|split+mhc-both|split+mhc-window|split+mhc-one|split+mhc-window-one|split+mhc-pool|split+mhc-router|split+mhc-pool-router|split+mhc-groups|split+mhc-lift|split+mhc-all|split+mhc-recheck) width=16384; compare=1 ;;
    decode-off|decode-router1|decode-route1|decode-combine1|decode-all|decode-off2|decode-best|decode-queue|decode-best2|decode-sumoff|decode-sum16|decode-sumoff2|decode-tailoff|decode-tail|decode-tailoff2) width=16384; lengths=(512 512 4096 4096) ;;
    decode-n[014]|decode-exact|decode-p0|decode-p24|decode-p32|decode-p40) width=16384 ;;
    *) echo "Unknown GLM pair phase '$phase'" >&2; exit 2 ;;
esac
if [[ $compare == 1 ]]; then mode=$tasks; tasks=; fi
file=${2:?reference file required}
deadline=${GLM5_PAIR_DEADLINE:?one Unix deadline for all loads and probes}
request() {
    local left=$((deadline - $(date +%s)))
    if ((left <= 0)); then echo 'Pair deadline exceeded' >&2; return 1; fi
    curl --fail-with-body -sS --connect-timeout 5 --max-time "$left" -H 'Content-Type: application/json' "$@"
}
post() { request --data "$2" "$GLM5_PAIR_URL/$1"; }
steps() {
    request "$GLM5_PAIR_URL/props" | jq -er '
        .cluster | if .mode == "tensor" and .size == 2 and .model == "pack" and
            .joined and .worker_model == "ok" and (.worker_gone | not) and (.exchanges|type) == "number"
            then .exchanges else error("Pair is not ready or exchange count is missing: \(.)") end'
}
check_steps() {
    local start=$1 n=$2 now count chunks
    now=$(steps)
    count=$((now-start))
    chunks=$(((n+width-1)/width))
    if ((count < chunks+63 || count > chunks+64)); then
        echo "Expected $chunks prompt steps plus 63 or 64 decode steps, got $count total" >&2
        return 1
    fi
    echo "$n prompt tokens, $count pair steps"
}
# Measure the real tokenizer. Fit a consecutive numeric list, then pad before the instruction.
prompt() {
    local n=$1 k=$(($1/3)) pad=0 i size
    for i in {1..10}; do
        text=$(jq -nr --argjson k "$k" --argjson pad "$pad" '
          (" a" * $pad) + "\nContinue the list.\n" + ([range(1;$k+1)|tostring]|join(", ")) + ","')
        ids=$(post tokenize "$(jq -nc --arg p "$text" '{model:"pack",content:$p}')" | jq -ce '.tokens | if type == "array" and length > 0 then . else error("Tokenizer returned no IDs") end')
        size=$(jq -er 'length | select(. > 0)' <<<"$ids")
        if ((size == n)); then return 0; fi
        if ((size > n || n-size > 16)); then
            k=$((k*(n-4)/(size-pad)))
            pad=0
        else
            pad=$((pad+n-size))
        fi
    done
    echo "Could not make a $n token prompt" >&2
    return 1
}
command -v jq >/dev/null
# Before the load the cluster has no step counter yet: check only that the pair formed.
request "$GLM5_PAIR_URL/props" | jq -e '.cluster | if .mode == "tensor" and .size == 2 and .joined and .worker_model == "ok" then true else error("Pair has not joined: \(.)") end' >/dev/null
post v1/load-model "$(jq -nc --arg model "$HOME/glm53/pack" '{model:$model}')"
echo
request "$GLM5_PAIR_URL/v1/models" | jq -ce '
    first(.data[] | select(.id == "pack" and .loaded and .context_length == 786432 and (.meta.mtp_loaded | not))
    | {id,context_length,context_source:.meta.context_source}) // error("Expected loaded pack, context 786432 and MTP off")'
greedy_ids() {
    prompt "$1"
    before=$(steps)
    # The raw completions API returns each token separately. Invert byte-level BPE on printable ASCII.
    reply=$(post v1/completions "$(jq -nc --argjson ids "$ids" --arg phase "$phase" '
        {model:"pack",prompt:$ids,temperature:0,logprobs:(if $phase=="reference" then 20 else 1 end),max_tokens:64,stream:false}')" |
        jq -ce --argjson ids "$ids" --arg phase "$phase" --slurpfile tok "$HOME/glm53/pack/tokenizer.json" '
        select(.usage.prompt_tokens == ($ids|length) and .usage.completion_tokens == 64 and
               (.usage.prompt_tokens_details.cached_tokens // 0) == 0) |
        .choices[0] | select(.finish_reason == "length" and (.logprobs.tokens|length) == 64 and
            (.logprobs.tokens|join("")) == .text) |
        {prompt:$ids,generated:[.logprobs.tokens[] | select(test("^[ -~]+$")) |
            gsub(" ";"Ġ") | $tok[0].model.vocab[.] | numbers]} + (if $phase=="reference" then {top:.logprobs.top_logprobs} else {} end) | select((.generated|length) == 64)') || {
        echo "Could not verify 64 greedy BPE tokens on a cold $1-token prompt" >&2
        exit 1
    }
    check_steps "$before" "$1"
}
if [[ -n $tasks || $lossy == 1 ]]; then
    helper=$(dirname "$0")/glm5_next_lossy.py
    accuracy=(2048)
    if [[ -n $tasks && $phase != reference ]]; then accuracy+=(4096 16384); fi
    for n in "${accuracy[@]}"; do
        prompt "$n"
        before=$(steps)
        post v1/completions "$(jq -nc --argjson ids "$ids" '
            {model:"pack",prompt:$ids,temperature:0,logprobs:20,max_tokens:64,stream:false}')" |
            jq -ce --argjson ids "$ids" '. + {prompt:$ids}' |
            python3 "$helper" "$phase" "$file" "$n"
        check_steps "$before" "$n"
    done
    if [[ $phase == reference ]]; then echo "Reference complete"; exit 0; fi
    mismatch=none
else
greedy_ids 2048
if [[ $phase == reference ]]; then
    printf '%s\n' "$reply" >"$file"
    echo "Saved 2048 prompt IDs and 64 greedy IDs"
    exit 0
fi
mismatch=$(jq -ner --argjson actual "$reply" --slurpfile ref "$file" '
    if $ref[0].prompt != $actual.prompt then error("Prompt IDs changed")
    elif ($ref[0].generated|length) != 64 then error("Invalid reference length")
    else [range(64) | select($ref[0].generated[.] != $actual.generated[.])] as $diff |
      if $diff == [] then "none"
      else $diff[0] as $i |
        "First differing token (zero-based) \($i), expected \($ref[0].generated[$i]), got \($actual.generated[$i]), \($diff|length) of 64 differ"
      end
    end')
if [[ $mismatch == none ]]; then
    echo "64/64 greedy IDs matched"
else
    echo "$phase: $mismatch" >&2
    printf '%s\n' "$reply" >"$file.$phase"
    if [[ $phase == chunked || $phase == profile ]]; then exit 1; fi
fi
fi
if [[ $phase == decode-probe ]]; then
    [[ $mismatch == none ]]
    exec python3 "$(dirname "$0")/glm5_mtp_probe.py" replay "$file"
fi
# Each printable token has its own SSE chunk. Asking for logprobs would bypass the queue.
case $phase in
decode-best|decode-queue|decode-best2|decode-sumoff|decode-sum16|decode-sumoff2|decode-tailoff|decode-tail|decode-tailoff2)
    body=$(jq -nc --argjson ids "$ids" '{model:"pack",prompt:$ids,temperature:0,max_tokens:64,stream:true,stream_options:{include_usage:true}}')
    stream_reply() { request --no-buffer --data "$1" "$GLM5_PAIR_URL/v1/completions"; }
    stream_tokens() {
        stream_reply "$1" | jq -Rsce '
          [split("\n")[] | select(startswith("data: ")) | .[6:] | rtrimstr("\r")] |
          select(.[-1]=="[DONE]") | .[:-1] | map(fromjson) |
          select(.[-1].usage.completion_tokens==64 and .[-1].usage.prompt_tokens==2048 and
                 .[-2].choices[0].finish_reason=="length") |
          [.[].choices[] | select(.finish_reason==null and .logprobs==null) | .text] | select(length==64)'
    }
    greedy_stream() {
        stream_tokens "$body" | jq -e --slurpfile tok "$HOME/glm53/pack/tokenizer.json" --slurpfile ref "$file" '
          [.[] | select(test("^[ -~]+$")) | gsub(" ";"Ġ") | $tok[0].model.vocab[.] | numbers] |
          length==64 and .==$ref[0].generated' >/dev/null
    }
    before=$(steps)
    greedy_stream
    greedy_stream
    after=$(steps)
    (( after-before >= 128 && after-before <= 130 ))
    # Close after four chunks. Curl must see the closed pipe and the pair must stop before 64 steps.
    if prefix=$(stream_reply "$body" 2>/dev/null | {
        seen=0
        while IFS= read -r line; do
            [[ $line == 'data: '* ]] || continue
            printf '%s\n' "$line"
            if (( ++seen == 4 )); then break; fi
        done
    }); then
        echo 'Stream ran to completion during cancellation check' >&2
        exit 1
    else
        [[ $? == 23 ]]
    fi
    greedy_stream
    end=$(steps)
    count=$((end-after))
    (( count >= 68 && count < 128 ))
    jq -Rse '[split("\n")[] | select(startswith("data: ")) | .[6:] | fromjson |
        .choices[] | select(.finish_reason==null and (.text|length)>0)] | length==4' <<<"$prefix" >/dev/null
    echo "64/64 streamed IDs matched twice and after cancellation"
    seeded=$(stream_tokens "$(jq -c '.temperature=0.8 | .seed=523' <<<"$body")")
    if [[ $phase == decode-best ]]; then
        printf '%s\n' "$seeded" >"$file.seeded"
    else
        [[ $seeded == "$(cat "$file.seeded")" ]]
    fi
    echo "Seeded stream complete"
    ;;
esac
# The first 4K run may compile sparse kernels. Score the repeat. The profile keeps the first sparse chunk visible.
if [[ $mode == warmrepeatall ]]; then mode=repeatall; fi
if [[ $phase == split+mhc-* ]]; then lengths=(512 512 1024 2048 4096 4096 8192 8192 16384 6142 6144); fi
if [[ $mode == repeat16k ]]; then lengths=(512 512 1024 2048 4096 4096 8192 8192 16384 16384 6142 6144); fi
if [[ $mode == repeatall ]]; then lengths=(512 512 1024 1024 2048 2048 4096 4096 8192 8192 16384 16384 6142 6142 6144 6144); fi
if [[ -n $tasks || $lossy == 1 ]]; then lengths=(4096 4096 16384); fi
if [[ $phase == profile ]]; then lengths=(2048 16384); fi
measure_prompt() {
    before=$(steps)
    timing=$(post api/generate "$(jq -nc --arg p "$text" '
        {model:"pack",raw:true,stream:false,prompt:$p,options:{temperature:0,num_predict:64}}')" |
        jq -ce --argjson n "$n" --arg phase "$phase" --argjson prev "$prev" --arg compare "$mode" '
        if .done and .prompt_eval_count == $n and .eval_count == 64 and
           (.prompt_eval_duration | type == "number" and . > 0) and (.eval_duration | type == "number" and . > 0)
           and (.response | length) > 0 then
          {phase:$phase,prompt:$n,repeat:($n == $prev),generated:.eval_count,prefill_tps:($n*1e9/.prompt_eval_duration),
           decode_tps:(63e9/.eval_duration),prefill_ns:.prompt_eval_duration,decode_ns:.eval_duration} +
          (if $compare == "repeat16k" or $compare == "repeatall" then {reply:[.response, (.thinking // "")]} else {} end)
        else error("Bad timing response for \($n) rows: \({done,prompt_eval_count,eval_count,prompt_eval_duration,eval_duration,error})")
        end')
    check_steps "$before" "$n"
}
failed=0
prev=0
for n in "${lengths[@]}"; do
    prompt "$n"
    if [[ ${3:-} == warmrepeatall && $n != "$prev" ]]; then
        measure_prompt
        echo "Warm-up complete at $n rows"
    fi
    measure_prompt
    echo "$timing"
    if [[ $lossy == 0 && $phase != decode-* && $phase != profile && $compare == 0 && ( $n == 16384 || ( $n == 4096 && $prev == 4096 ) ) ]]; then
        if ! jq -e '.prefill_tps >= 5000' <<<"$timing" >/dev/null; then
            echo "$phase missed 5000 tok/s at $n rows" >&2
            failed=1
        fi
    fi
    prev=$n
done
if [[ $phase == profile ]]; then echo "Profile complete"; exit 0; fi
# The 2048-token parity prompt splits below the one-launch threshold. Check both plans against the same build.
parity=$mode
if [[ $parity == repeat16k || $parity == repeatall ]]; then parity=${4:-}; fi
if [[ -n $parity ]]; then
    for n in 4096 8192; do
        greedy_ids "$n"
        if [[ $phase == split+mhc-ckptorder ]]; then
            printf '%s\n' "$reply" >"$parity.$n"
            echo "Saved $n prompt IDs and 64 greedy IDs"
        else
            jq -en --argjson actual "$reply" --slurpfile ref "$parity.$n" '$ref == [$actual]' >/dev/null || {
                printf '%s\n' "$reply" >"$parity.$n.$phase"
                echo "$phase: $n prompt or greedy IDs differ from checkpoint order" >&2
                exit 1
            }
            echo "$n rows: 64/64 greedy IDs matched checkpoint order"
        fi
    done
fi
if [[ -n $tasks ]]; then python3 "$helper" "$phase" "$file" "$tasks"; fi
if [[ $phase == decode-sumoff2 ]]; then
    [[ $mismatch == none ]]
    python3 "$(dirname "$0")/glm5_mtp_probe.py" generate "$file"
fi
echo "Ladder complete"
if [[ $lossy == 1 ]]; then exit 0; fi
if [[ $compare == 1 || $phase == decode-* ]]; then [[ $mismatch == none ]] && exit 0; exit 1; fi
if [[ $mismatch != none || $failed != 0 ]]; then exit 1; fi
echo "Both prefill targets met with exact greedy IDs"
