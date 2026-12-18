"""Generate greedy IDs, replay them through the GLM pair probe and score the generated rows."""
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
import urllib.request


PROMPTS = {
    "code": "Write a complete Python library implementing a B-tree, with deletion, validation and a long randomized test suite. Include detailed docstrings.\n\n```python\n",
    "JSON": "Return a JSON array with 150 different library books. Each object has title, author, year, genre and a two-sentence synopsis.\n[\n  {\"title\": \"",
    "prose": "Write a 4000-word mystery in eight chapters about an archivist at a remote lighthouse.\n\nChapter One\n\nThe first letter",
    "maths": "Give detailed solutions to twenty challenging calculus problems on series, integrals and limits. Show each step and check the result.\n\nProblem 1. Evaluate",
    "chat": "Continue this long conversation for at least 60 turns.\nUser: I want to learn how to build a small telescope. Where do I start?\nAssistant:",
    "German": "Schreibe einen ausführlichen Reiseführer mit Tagesplänen für drei Wochen in Österreich. Beschreibe für jeden Tag die Anreise, Wanderungen, Essen und Unterkunft.\n\nTag 1 – Wien\n",
}
COUNT = 1000
LAYERS, TOP = 42, 8


def acceptance(rows):
    # Draft d at p predicts token p+d+1, scored by the trunk at p+d.
    counts = [[0, 0] for _ in range(3)]
    for p, row in enumerate(rows):
        for d in range(1, min(4, len(rows) - p)):
            counts[d - 1][1] += 1
            if row[d] != rows[p + d][0]:
                break
            counts[d - 1][0] += 1
    return [tuple(c) for c in counts]


def distinct(picks, width, k):
    values = []
    for p in range(len(picks) - width + 1):
        window = picks[p:p + width]
        for i in range(0, len(picks[0]), k):
            values.append(len(set().union(*(row[i:i + k] for row in window))))
    values.sort()
    return sum(values) / len(values), values[math.ceil(0.9 * len(values)) - 1]


def generated_ids(choice, vocab, added):
    # JSON replaces split UTF-8 fragments in individual tokens. The offsets count original bytes.
    raw = choice["text"].encode()
    offsets = choice["logprobs"]["text_offset"] + [len(raw)]
    if "�" in choice["text"] or offsets[0] != 0 or len(offsets) != 1 + len(choice["logprobs"]["tokens"]):
        raise ValueError("cannot recover original completion bytes")
    direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
    extra = iter(range(256, 512))
    alphabet = [chr(i if i in direct else next(extra)) for i in range(256)]
    special = {text.encode(): token for text, token in added.items()}
    ids = []
    for start, end in zip(offsets, offsets[1:]):
        if not start < end <= len(raw):
            raise ValueError("invalid token byte offsets")
        piece = raw[start:end]
        if piece in special:
            ids.append(special[piece])
        else:
            ids.append(vocab["".join(alphabet[b] for b in piece)])
    return ids


def post(endpoint, **args):
    left = float(os.environ["GLM5_PAIR_DEADLINE"]) - time.time()
    if left <= 0:
        raise TimeoutError("GLM pair deadline")
    req = urllib.request.Request(os.environ["GLM5_PAIR_URL"] + "/" + endpoint,
                                 json.dumps(dict(model="pack", **args)).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=left) as reply:
        return json.load(reply)


def complete(ids, count):
    data = post("v1/completions", prompt=ids, temperature=0, stream=False,
                max_tokens=count, ignore_eos=True, **({"logprobs": 1} if count > 1 else {}))
    u, choice = data["usage"], data["choices"][0]
    if (u["prompt_tokens"] != len(ids) or u["completion_tokens"] != count
            or (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            or choice["finish_reason"] != "length"):
        raise ValueError(f"expected a cold {len(ids)}-token prompt and {count} generated IDs")
    return choice


def generate(path):
    tokenizer = json.loads((Path.home() / "glm53/pack/tokenizer.json").read_text())
    added = {t["content"]: t["id"] for t in tokenizer.get("added_tokens", [])}
    texts = {}
    for name, prompt in PROMPTS.items():
        seed = post("tokenize", content=prompt)["tokens"]
        choice = complete(seed, COUNT)
        ids = generated_ids(choice, tokenizer["model"]["vocab"], added)
        if not seed or len(ids) != COUNT or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f"invalid greedy IDs for {name}")
        texts[name] = seed + ids
        print(f"Generated {name} rows={len(ids)}", flush=True)
    path.write_text(json.dumps(texts))


def read_frame(data, n):
    if len(data) != 4 * (4 + n * (4 + LAYERS * TOP)) or struct.unpack_from("<4I", data) != (n, 0, LAYERS, TOP):
        raise ValueError("expected exactly one complete GLM prompt chunk")
    end = 16 + 16 * n
    rows = list(struct.iter_unpack("<4I", data[16:end]))
    for p, row in enumerate(rows):
        for d, token in enumerate(row):
            if not (token < 154880 if p + d < n else token == 0xffffffff):
                raise ValueError("bad draft or missing tail marker")
    picks = [[] for _ in range(n)]
    for i, ids in enumerate(struct.iter_unpack("<8I", data[end:])):
        if max(ids) >= 288 or len(set(ids)) != TOP:
            raise ValueError("bad expert selection")
        picks[i % n].extend(ids)
    return rows, picks


def replay(path, output):
    print("Teacher-forced depths 2 and 3 use head history. Live drafting uses trunk hidden history.")
    texts = json.loads(path.read_text())
    for name in PROMPTS:
        ids = texts[name]
        if len(ids) <= COUNT:
            raise ValueError("missing prompt context")
        offset = output.stat().st_size if output.exists() else 0
        complete(ids, 1)
        with output.open("rb") as f:
            f.seek(offset)
            rows, picks = read_frame(f.read(), len(ids))
        rows, picks = rows[-COUNT:], picks[-COUNT:]
        replayed = sum(row[0] == token for row, token in zip(rows, ids[-COUNT + 1:]))
        stats = {"prompt": name, "rows": COUNT, "trunk_replay_matches": replayed,
                 "trunk_replay_total": COUNT - 1, "acceptance": [], "distinct": {}}
        for ok, total in acceptance(rows):
            stats["acceptance"].append(dict(accepted=ok, eligible=total, rate=ok / total if total else None))
        for width in (2, 3, 4):
            mean, p90 = distinct(picks, width, TOP)
            stats["distinct"][width] = dict(mean=mean, p90=p90)
        print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    action, base = sys.argv[1:]
    prompts = Path(base + ".mtp.json")
    if action == "generate":
        generate(prompts)
        print("Greedy inputs complete")
    elif action == "replay":
        replay(prompts, Path(base + ".mtp.bin"))
        print("MTP probe complete")
    else:
        raise SystemExit("use generate or replay with a reference file path")
