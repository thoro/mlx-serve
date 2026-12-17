#!/bin/bash
# Run against a fresh Transcribe server with --max-concurrent 4 --no-mtp --no-prefix-cache-ram --prefix-cache-disk 0.
# tests/test_nemotron_batch.sh http://127.0.0.1:8080 server.log first.wav second.wav [more.wav ...]
# With one WAV longer than 185 seconds, check that its timed pieces share a decode step.
set -euo pipefail
if [ "$#" -lt 3 ]; then echo "SKIP: pass the server URL, log and one long or several distinct speech clips"; exit 0; fi
python3 - "$@" <<'PY'
import base64, concurrent.futures, json, pathlib, re, sys, threading, urllib.request

url, log, *clips = sys.argv[1:]
with urllib.request.urlopen(url + "/v1/models") as response:
    model, = [r for r in json.load(response)["data"] if r.get("loaded") and "transcription" in r["capabilities"]]
assert model["batched_decode"] and not model["meta"]["mtp_loaded"]
barrier = threading.Barrier(len(clips))

def transcribe(clip, together=False):
    data = (b'--speech\r\nContent-Disposition: form-data; name="temperature"\r\n\r\n0\r\n'
            b'--speech\r\nContent-Disposition: form-data; name="response_format"\r\n\r\nverbose_json\r\n'
            b'--speech\r\nContent-Disposition: form-data; name="timestamp_granularities[]"\r\n\r\nword\r\n'
            b'--speech\r\nContent-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
            b'Content-Type: audio/wav\r\n\r\n' + pathlib.Path(clip).read_bytes() + b'\r\n--speech--\r\n')
    req = urllib.request.Request(url + "/v1/audio/transcriptions", data,
                                 {"Content-Type": "multipart/form-data; boundary=speech"})
    if together:
        barrier.wait(timeout=30)
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.load(response)
    assert result["text"] and result["words"]
    return result["text"], result["words"]

def engaged(start):
    assert re.search(rb"batched decode engaged \(slots=([2-9]|[1-9][0-9]+)\)", pathlib.Path(log).read_bytes()[start:])

if len(clips) == 1:
    start = pathlib.Path(log).stat().st_size
    text, words = transcribe(clips[0])
    assert transcribe(clips[0]) == (text, words)
    assert b"[batched-prefill] engaged" not in pathlib.Path(log).read_bytes()[start:]
    engaged(start)
    assert words[-1]["end"] > 185
    assert all(a["end"] <= b["start"] + 0.001 for a, b in zip(words, words[1:]))
    print("PASS: timed pieces shared a decode step and returned in order")
    sys.exit(0)

solo = [transcribe(c) for c in clips]
assert len({s[0] for s in solo}) == len(clips)
start = pathlib.Path(log).stat().st_size
with concurrent.futures.ThreadPoolExecutor(len(clips)) as pool:
    batch = list(pool.map(lambda c: transcribe(c, True), clips))
engaged(start)
assert re.search(rb"\[batched-prefill\] engaged \(rows=([2-9]|[1-9][0-9]+)", pathlib.Path(log).read_bytes()[start:])
# Grouped expert reductions can change punctuation and case. Every word and time must still match.
def timed_words(reply):
    text, words = reply
    normalize = lambda s: re.findall(r"\w+", s.casefold())
    return normalize(text), [(normalize(w["word"]), w["start"], w["end"]) for w in words]

for path, got, want in zip(clips, batch, solo):
    assert timed_words(got) == timed_words(want), path
print("PASS: concurrent words and timestamps equal solo results")

def one_token(clip):
    wav = base64.b64encode(pathlib.Path(clip).read_bytes()).decode()
    audio = {"type":"input_audio", "input_audio":{"data":wav, "format":"wav"}}
    body = {"messages":[{"role":"user", "content":[{"type":"text", "text":"Transcribe the audio."}, audio]}],
            "temperature":0, "max_tokens":1, "enable_thinking":False, "enable_pld":False}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type":"application/json"})
    barrier.wait(timeout=30)
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)["usage"]["completion_tokens"]

with concurrent.futures.ThreadPoolExecutor(len(clips)) as pool:
    counts = list(pool.map(one_token, clips))
assert all(n <= 1 for n in counts), counts
print("PASS: a slot joining a batch respects max_tokens=1")
PY
