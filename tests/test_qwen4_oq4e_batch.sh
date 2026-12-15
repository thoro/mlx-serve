#!/usr/bin/env bash
# GB10 oQ4e keeps solo MTP and serves a burst as plain rows with the same greedy tokens as solo plain.
set -eu
[ -f "${QWEN4_TEST_MODEL:-}/config.json" ] || { echo "SKIP set QWEN4_TEST_MODEL to the oQ4e pack on GB10"; exit 0; }
python3 - "${1:-11472}" <<'PY'
import concurrent.futures, json, os, pathlib, random, subprocess, sys, tempfile, threading, time, urllib.request

pack = pathlib.Path(os.environ["QWEN4_TEST_MODEL"])
base = "http://127.0.0.1:" + sys.argv[1]
cmd = [os.getenv("MLX_SERVE_BIN", "zig-out/bin/mlx-serve"), "--serve", "--host", "127.0.0.1",
       "--port", sys.argv[1], "--model", str(pack), "--warmup-full", "--max-concurrent", "4",
       "--prefix-cache-entries", "0", "--mtp", "--mtp-min-depth", "2", "--mtp-max-depth", "2"]

def story(i, mtp, barrier=None, long=False):
    hero = ["a teacher", "a painter", "a pilot", "a farmer"][i]
    prompt = f"Fixed {i:02d}. Write a 1500-word story about {hero} and a river. Use rich descriptions and dialogue."
    if long:
        words = "cat dog sun tree sand rain home chair table water rice gold fire air light cloud river book mouse sea grass horse red shoe map stone green town city lunch train bird tool winter summer house garden ship man woman farm ball shirt toy music ship hill tree sky".split()
        prefix = chr(65+i) + " list. " + " ".join(random.Random(3072+i).choices(words, k=3040))
        prompt = prefix + f"\nDescribe this list in detail. {i}. Write a 1500-word story about {hero} and a river."
    body = dict(model=pack.name, messages=[dict(role="user", content=prompt)], temperature=0,
                max_tokens=32 if long else 64, stream=True, enable_mtp=mtp, enable_pld=False, enable_thinking=False)
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    if barrier:
        barrier.wait(timeout=20)
    pieces = []
    with urllib.request.urlopen(request, timeout=180) as stream:
        for line in stream:
            if line.startswith(b"data:") and b"[DONE]" not in line:
                for choice in json.loads(line[5:])["choices"]:
                    if piece := choice["delta"].get("content"):
                        pieces.append(piece)
    assert len(pieces) == (32 if long else 64), (i, pieces)
    return pieces

with tempfile.TemporaryFile() as log:
    proc = subprocess.Popen(cmd, stdout=log, stderr=log)
    try:
        for _ in range(1200):
            if proc.poll() is not None:
                raise RuntimeError("server exited during warmup")
            try:
                with urllib.request.urlopen(base + "/health", timeout=1) as r:
                    if b"warming" not in r.read():
                        break
            except OSError:
                pass
            time.sleep(.25)
        else:
            raise TimeoutError("server warmup")
        refs = [story(i, False) for i in range(4)]
        solo = story(0, True)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for mtp in (False, True):
                gate = threading.Barrier(4)
                assert list(pool.map(lambda i: story(i, mtp, gate), range(4))) == refs, mtp
            refs = [story(i, False, long=True) for i in range(4)]
            gate = threading.Barrier(4)
            assert list(pool.map(lambda i: story(i, True, gate, long=True), range(4))) == refs
        assert story(0, True) == solo
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=20)
    log.seek(0)
    lines = log.read()
    assert b"gdn batched decode engaged" in lines and b"mode=mtp attempts=" in lines
    assert b"oQ4e decoding plain with company" in lines
print("PASS Qwen4 oQ4e burst matches solo plain and solo MTP resumes")
PY
