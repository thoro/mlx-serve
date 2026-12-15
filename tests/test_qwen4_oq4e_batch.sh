#!/usr/bin/env bash
# GB10 oQ4e switches rounding at eight active slots without losing a stream.
# Pass the port and published release executable to compare the same 16 requests in order.
set -eu
[ -f "${QWEN4_TEST_MODEL:-}/config.json" ] || { echo "SKIP set QWEN4_TEST_MODEL to the oQ4e pack on GB10"; exit 0; }
python3 - "${1:-11472}" "${2:-}" <<'PY'
import concurrent.futures, contextlib, json, os, pathlib, random, subprocess, sys, tempfile, threading, time, urllib.request

pack = pathlib.Path(os.environ["QWEN4_TEST_MODEL"])
base = "http://127.0.0.1:" + sys.argv[1]
# The 3K comparison needs the same chunk boundaries solo and beside live decoders.
cmd = ["--serve", "--host", "127.0.0.1", "--port", sys.argv[1], "--model", str(pack),
       "--warmup-full", "--max-concurrent", "32", "--log-level", "debug", "--prefill-chunk", "1024",
       "--prefix-cache-entries", "0", "--mtp", "--mtp-min-depth", "2", "--mtp-max-depth", "2"]

def story(i, mtp, barrier=None, prefix_words=0, limit=64, ready=None):
    hero = ["a teacher", "a painter", "a pilot", "a farmer", "a student", "a doctor", "a musician", "a cook"][i % 8]
    theme = "a river" if i < 8 else "a forest"
    prompt = f"Fixed {i:02d}. Write a 1500-word story about {hero} and {theme}. Use rich descriptions and dialogue."
    if prefix_words:
        words = "cat dog sun tree sand rain home chair table water rice gold fire air light cloud river book mouse sea grass horse red shoe map stone green town city lunch train bird tool winter summer house garden ship man woman farm ball shirt toy music ship hill tree sky".split()
        prefix = chr(65+i) + " list. " + " ".join(random.Random(3072+i).choices(words, k=prefix_words))
        prompt = prefix + f"\nDescribe this list in detail. {i}. Write a 1500-word story about {hero} and a river."
    body = dict(model=pack.name, messages=[dict(role="user", content=prompt)], temperature=0,
                max_tokens=limit, stream=True, stream_options=dict(include_usage=True),
                enable_mtp=mtp, enable_pld=False, enable_thinking=False)
    request = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    if barrier:
        barrier.wait(timeout=20)
    pieces, finishes, counts, done = [], [], [], 0
    with urllib.request.urlopen(request, timeout=180) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            assert not done
            if line[5:].strip() == b"[DONE]":
                done += 1
                continue
            event = json.loads(line[5:])
            assert "error" not in event, event
            if event.get("usage"):
                counts.append(event["usage"]["completion_tokens"])
            for choice in event["choices"]:
                if choice.get("finish_reason"):
                    finishes.append(choice["finish_reason"])
                if piece := choice["delta"].get("content"):
                    pieces.append(piece)
                    if ready and len(pieces) == 8:
                        ready.set()
    assert done and finishes == ["length"] and counts == [limit] and len(pieces) == limit, (i, finishes, counts, len(pieces))
    return pieces

@contextlib.contextmanager
def serve(binary, log):
    proc = subprocess.Popen([binary, *cmd], stdout=log, stderr=log)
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
        yield
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=20)

def ordered(pool, count, limit):
    # Queue the short requests during one long prefill to fix the row order.
    primer = pool.submit(story, 0, False, prefix_words=1870, limit=1)
    time.sleep(.1)
    batch = []
    for i in range(count):
        batch.append(pool.submit(story, i, True, limit=limit))
        time.sleep(.01)
    assert not primer.done()
    primer.result()
    return [f.result() for f in batch]

with tempfile.TemporaryFile() as log, concurrent.futures.ThreadPoolExecutor(17) as pool:
    if sys.argv[2]:
        with tempfile.TemporaryFile() as release_log, serve(sys.argv[2], release_log):
            reference = ordered(pool, 16, 32)
    with serve(os.getenv("MLX_SERVE_BIN", "zig-out/bin/mlx-serve"), log):
        if sys.argv[2]:
            assert ordered(pool, 16, 32) == reference, "16-way MTP fallback differs from release"
        refs = [story(i, False) for i in range(8)]
        solo = story(0, True)
        for mtp in (False, True):
            gate = threading.Barrier(4)
            assert list(pool.map(lambda i: story(i, mtp, gate), range(4))) == refs[:4], mtp
        # A long one-token request can still be draining when the eight short rows dispatch.
        assert ordered(pool, 8, 64) == refs
        long_refs = [story(i, False, prefix_words=3040, limit=32) for i in range(4)]
        gate = threading.Barrier(4)
        assert list(pool.map(lambda i: story(i, True, gate, prefix_words=3040, limit=32), range(4))) == long_refs
        # Keep the original four alive on both sides of the short burst.
        gate = threading.Barrier(4)
        ready = [threading.Event() for _ in range(4)]
        first = [pool.submit(story, i, True, gate, limit=128, ready=ready[i]) for i in range(4)]
        assert all(e.wait(30) for e in ready)
        gate = threading.Barrier(8)
        list(pool.map(lambda i: story(i, True, gate, limit=32), range(4, 12)))
        assert all(not f.done() for f in first)
        assert [f.result()[:8] for f in first] == [r[:8] for r in refs[:4]]
        # Cross the boundary with an MTP round already committed.
        started = threading.Event()
        lead = pool.submit(story, 0, True, limit=128, ready=started)
        assert started.wait(30)
        gate = threading.Barrier(8)
        list(pool.map(lambda i: story(i, True, gate, limit=32), range(1, 9)))
        assert lead.result()[:8] == solo[:8]
        assert story(0, True) == solo
    log.seek(0)
    lines = log.read()
    assert b"gdn batched decode engaged" in lines and b"mode=mtp attempts=" in lines
    assert b"oQ4e decoding plain with company" in lines
    if sys.argv[2]:
        assert b"oQ4e plain (slots=16)" in lines
    assert b"oQ4e solo rounding (slots=8)" in lines and b"oQ4e plain (slots=8)" not in lines
    before, marker, during = lines.partition(b"oQ4e plain (slots=12)")
    assert marker
    assert b"oQ4e solo rounding (slots=4)" in before and b"oQ4e solo rounding (slots=4)" in during
    assert b"mtp=disabled (company" in during and b"oQ4e plain (slots=9)" in during
print("PASS Qwen4 oQ4e solo, 4 to 12 to 4, in-flight MTP and fresh solo MTP")
PY
