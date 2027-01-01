#!/usr/bin/env bash
# A chat with a picture on a running --dist tensor group whose plugin keeps prompts and takes pictures, RAM cache on:
#   bash tests/test_tensor_prefix_pictures.sh http://127.0.0.1:11234 [model]
# The next turn and the same question again go on from the saved picture. Another picture under the same text takes at
# most the text in front of it, which is there from the second time on.
set -euo pipefail
url=${1:?pass the running server URL}
python3 - "${url%/}" "${2:-}" <<'PY'
import base64, json, struct, sys, time, urllib.request, zlib

url, model = sys.argv[1:]
SIDE = 224


def png(color, dot=None):
    row = bytes(color) * SIDE
    rows = [b"\0" + row] * SIDE
    if dot:
        rows[0] = b"\0" + bytes(dot) + row[3:]
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    head = struct.pack(">IIBBBBB", SIDE, SIDE, 8, 2, 0, 0, 0)
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")
    return "data:image/png;base64," + base64.b64encode(data).decode()


run = str(time.time_ns())
log = "Log %s\n" % run + "\n".join("%d worker %d took %d ms" % (i, i * 7919 % 97, i * 104729 % 9973) for i in range(1, 601))


def ask(name, picture, *later):
    content = [{"type": "text", "text": "Which color fills this picture? Answer with one word."}]
    if picture:
        content.insert(0, {"type": "image_url", "image_url": {"url": picture}})
    body = {"messages": [{"role": "system", "content": log}, {"role": "user", "content": content}, *later],
            "temperature": 0, "max_tokens": 16, "enable_thinking": False}
    if model:
        body["model"] = model
    request = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    reply = json.load(urllib.request.urlopen(request, timeout=300))
    usage, text = reply["usage"], reply["choices"][0]["message"]["content"] or ""
    got = usage["prompt_tokens"], (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0), text
    print("%-12s prompt %6d  cached %6d  %s" % (name, got[0], got[1], text.strip()[:40].replace("\n", " ")), flush=True)
    return got


failed = []


def check(what, ok):
    if not ok:
        failed.append(what)


red, dotted, blue = png((255, 0, 0)), png((255, 0, 0), (0, 0, 255)), png((0, 0, 255))
length, cached, answer = ask("first", red)
check("the log is long enough to be saved", length > 5000)
check("the first prompt is cold", cached < length / 2)
check("the picture is red", "red" in answer.lower())
turn = ask("next turn", red, {"role": "assistant", "content": answer}, {"role": "user", "content": "Thank you. Say bye."})
check("the next turn goes on from the picture", length - 31 <= turn[1] < turn[0])
text = ask("no picture", None)[0]
# A model that cannot cut a saved state saves the start the first time it is shared.
for name, picture, color, least in ("one pixel", dotted, "red", 0), ("blue", blue, "blue", 4096):
    other = ask(name, picture)
    check("%s: nothing behind the text is taken, and the text is" % name, least <= other[1] <= text)
    check("%s: the answer is of its own picture" % name, color in other[2].lower())
again = ask("first again", red)
check("the same picture is found again", length - 31 <= again[1] < length)
check("its answer is the first one", "red" in again[2].lower())
for what in failed:
    print("FAIL:", what)
sys.exit(1) if failed else print("PASS pictures in a tensor prefix")
PY
