"""Cross-check all live planes with no previous memory available to help a hit."""

from pathlib import Path
import argparse
import ctypes as C
import hashlib
import json
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prefix import Prefix
from runtime import Engine

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("trace", type=Path)
p.add_argument("scratch", type=Path)
p.add_argument("--bits", type=int, default=4)
p.add_argument("--dense", type=int, default=4)
p.add_argument("--threads", type=int, default=84)
p.add_argument("--hc", type=int, default=8)
p.add_argument("--draft", type=int, default=3)
p.add_argument("--block", type=int, default=1024)
p.add_argument("--compare", type=int, default=0)
a = p.parse_args()
e = Engine(
    a.model,
    threads=a.threads,
    bits=a.bits,
    dense=a.dense,
    hc=a.hc,
    capacity=6144,
    chunk=4096,
    draft=a.draft,
    kv_dir=a.scratch,
    touch=True,
)
e.switch(e.stage())
e.set_threshold(0.45)
data = json.loads(a.trace.read_text())
ids = (data["ids"] + [876, 232, 19, 2])[: 2 * a.block + 4]
assert len(ids) == 2 * a.block + 4
other = ids[: a.block] + [2, 803, 421, 16, 5, 41, 27]
length = 33


def fingerprint(prompt):
    def signature(ptr, size):
        return hashlib.sha256(C.string_at(ptr, size)).digest()

    result = {"recurrent": signature(e.rec, e.rec_bytes), "scores": signature(e.logits, 248320 * 4)}
    assert e.kv_bytes == (10 + bool(e.draft)) * 1792
    for layer in range(10 + bool(e.draft)):
        ptr = e.kv + layer * e.capacity * 1792
        result[f"kv.{layer}"] = signature(ptr, len(prompt) * 1280)
        result[f"ix.{layer}"] = signature(ptr + e.capacity * 1280, len(prompt) * 512)
    return result


def direct(prompt):
    first = e.run(prompt)
    state = fingerprint(prompt)
    return state, list(e.generate_ids(first, len(prompt), length, 0))


def compare(c, label, prompt, expected, hit):
    # Include a real unrelated request, then poison every byte of the live anchor.
    e.run([91, 17, 12, 45, 14, 43, 29, 4])
    C.memset(e.kv, 0xAF, e.capacity * e.kv_bytes)
    C.memset(e.rec, 0xBE, e.rec_bytes)
    t = time.monotonic()
    first = c.prefill(prompt)
    ms = (time.monotonic() - t) * 1e3
    actual = fingerprint(prompt)
    diffs = [k for k, v in expected[0].items() if actual[k] != v]
    assert not diffs, (label, diffs)
    generated = list(e.generate_ids(first, len(prompt), length))
    assert generated == expected[1], label
    assert c.stats["hit_tokens"] == hit, (label, c.stats, hit)
    print(
        json.dumps(
            dict(
                case=label,
                input=len(prompt),
                output=length,
                hit=hit,
                dram=c.stats["dram_hit_tokens"],
                ssd=c.stats["ssd_hit_tokens"],
                components=len(actual),
                ms=round(ms, 2),
            )
        ),
        flush=True,
    )


base = direct(ids)
tail = direct(other)
with tempfile.TemporaryDirectory(dir=a.scratch) as tmp:
    c = Prefix(e, a.block, 512 << 20, 1024 << 20, tmp)
    compare(c, "fill", ids, base, 0)
    compare(c, "dram", ids, base, len(ids))
    compare(c, "partial", other, tail, a.block)
    c.close()
    c = Prefix(e, a.block, 0, 1024 << 20, tmp)
    compare(c, "file", ids, base, len(ids))
    compare(c, "file-tail", other, tail, len(other))
    c.close()
if a.compare:
    ids = data["ids"]
    ref = data["tokens"][: a.compare]
    assert len(ref) == a.compare
    for depth, threshold in [(0, 0.45), (a.draft, 1.0), (a.draft, 0.45)]:
        e.set_threshold(threshold)
        anchor = e.run(ids)
        actual = list(e.generate_ids(anchor, len(ids), len(ref), depth))
        assert actual == ref, (depth, threshold)
        print(
            "matched reference",
            len(ref),
            "depth",
            depth,
            "threshold",
            threshold,
            "steps",
            len(e.last_steps),
        )
e.close()
