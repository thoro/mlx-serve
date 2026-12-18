"""Accuracy side of the GLM pair window. All requests use its existing deadline."""
import json
import math
import os
from pathlib import Path
import runpy
import sys
import time
import urllib.request


def greedy(result, n, vocab):
    u = result["usage"]
    c = result["choices"][0]
    lp = c.get("logprobs") or {}
    if (u["prompt_tokens"] != n or len(result["prompt"]) != n or u["completion_tokens"] != 64
            or (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            or c["finish_reason"] != "length"):
        raise ValueError("expected cold prompt and 64 greedy IDs")
    ids = c.get("token_ids")
    if ids is None:
        tokens = lp["tokens"]
        if "".join(tokens) != c["text"]:
            raise ValueError("inconsistent completion tokens")
        # Invert the tokenizer's byte-level alphabet without re-tokenizing adjacent pieces.
        direct = set(range(33, 127)) | set(range(161, 173)) | set(range(174, 256))
        extra = iter(range(256, 512))
        alphabet = [chr(i if i in direct else next(extra)) for i in range(256)]
        ids = [vocab["".join(alphabet[b] for b in t.encode())] for t in tokens]
    if len(ids) != 64 or not all(type(i) is int and i >= 0 for i in ids):
        raise ValueError("invalid greedy IDs")
    return dict(prompt=result["prompt"], generated=ids, top=lp.get("top_logprobs"))


def divergence(a, b):
    # Shared reported tokens plus one residual bucket for everything else.
    common = a.keys() & b.keys()

    def buckets(row):
        vals = [math.exp(row[t]) for t in common]
        total = sum(vals)
        if not math.isfinite(total) or total > 1.001:
            raise ValueError("invalid log probabilities")
        return [v / max(1, total) for v in vals] + [max(0, 1 - total)]

    return sum(x * math.log(x / max(y, 1e-30)) for x, y in zip(buckets(a), buckets(b)) if x)


def compare(ref, actual):
    if ref["prompt"] != actual["prompt"]:
        raise ValueError("prompt IDs changed")
    a, b = ref["generated"], actual["generated"]
    if len(a) != 64 or len(b) != 64:
        raise ValueError("need 64 greedy IDs")
    diff = [i for i in range(64) if a[i] != b[i]]
    i = diff[0] if diff else None
    result = dict(first=i, expected=a[i] if diff else None, actual=b[i] if diff else None,
                  top1=64-len(diff), positions=64, kl=None, common_history_kl=None)
    p, q = ref.get("top"), actual.get("top")
    if p and q:
        if len(p) != 64 or len(q) != 64:
            raise ValueError("incomplete top logprobs")
        if all(p) and all(q):
            ks = [divergence(x, y) for x, y in zip(p, q)]
            prefix = ks[:i+1] if diff else ks
            result.update(kl=sum(ks)/64, common_history_kl=sum(prefix)/len(prefix),
                          min_top_n=min(map(len, p+q)))
    return result


def raw(phase, file, n):
    tok = json.loads((Path.home() / "glm53/pack/tokenizer.json").read_text())
    actual = greedy(json.load(sys.stdin), n, tok["model"]["vocab"])
    baseline = "reference" if n == 2048 else "fp8direct"
    path = Path(file if n == 2048 else f"{file}.{n}")
    if phase == baseline:
        path.write_text(json.dumps(actual))
        print(f"Saved {n} prompt IDs and 64 greedy IDs")
        return
    m = compare(json.loads(path.read_text()), actual)
    print(json.dumps(dict(phase=phase, accuracy=n, baseline=baseline, **m), allow_nan=False))
    if m["first"] is None:
        print(f"64/64 greedy IDs matched at {n}")
    else:
        Path(f"{path}.{phase}").write_text(json.dumps(actual))
        print(f"{phase} at {n}: first difference at {m['first']} (zero-based), "
              f"expected {m['expected']}, got {m['actual']}, top-1 {m['top1']}/64")
        if phase == "fp8direct":
            raise SystemExit(1)


def tasks(phase, file, directory):
    # Use the staged LOSSY8 prompts, scoring rules and byte-keyed chat logprob comparison.
    probe = runpy.run_path(str(Path(directory) / "lossy8_probe.py"))
    for name, (prompt, extra) in probe["cases"]().items():
        body = dict(model="pack", messages=[dict(role="user", content=prompt)], max_tokens=64,
                    temperature=0, stream=False, enable_thinking=False, reasoning_effort="none",
                    logprobs=True, top_logprobs=20, **extra)
        req = urllib.request.Request(os.environ["GLM5_PAIR_URL"] + "/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
        left = int(os.environ["GLM5_PAIR_DEADLINE"]) - time.time()
        if left <= 0:
            raise TimeoutError("pair deadline")
        with urllib.request.urlopen(req, timeout=left) as response:
            d = json.load(response)
        u = d["usage"]
        if (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or d.get("timings", {}).get("cached_n", 0):
            raise ValueError("cached prompt")
        c = d["choices"][0]
        lp = (c.get("logprobs") or {}).get("content") or []
        row = dict(phase=phase, task=name, tokens=u["prompt_tokens"], passed=probe["passes"](name, c["message"]))
        Path(f"{file}.{phase}.{name}").write_text(json.dumps(d))
        ref = json.loads(Path(f"{file}.fp8direct.{name}").read_text())
        if row["tokens"] != ref["usage"]["prompt_tokens"]:
            raise ValueError("task prompt length changed")
        prev = (ref["choices"][0].get("logprobs") or {}).get("content") or []
        if prev and lp and all(t.get("top_logprobs") for t in prev + lp):
            row.update(probe["metrics"](prev, lp))
        print(json.dumps(row, allow_nan=False), flush=True)


if __name__ == "__main__":
    phase, file, mode = sys.argv[1:]
    if mode.isdigit():
        raw(phase, file, int(mode))
    else:
        tasks(phase, file, mode)
