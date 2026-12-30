"""Greedy consistency at every accepted length, including rejected tail overwrite."""

from pathlib import Path
import argparse
import json
import time
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Engine
from tokens import Tokens
from prefix import Prefix

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--threads", type=int, default=84)
p.add_argument("--reference", type=Path)
p.add_argument("--length", type=int, default=32)
p.add_argument("--threshold", type=float, default=0.45)
p.add_argument("--hc", type=int, default=8)
p.add_argument("--bits", type=int, default=4)
p.add_argument("--dense", type=int, default=4)
p.add_argument("--depths", default="1,2,3")
p.add_argument("--skip-forced", action="store_true")
p.add_argument("--text", default="已知一个正方形的周长是 28 厘米，求面积，写出步骤。")
a = p.parse_args()
tokens = Tokens(a.model)
if a.reference:
    saved = json.loads(a.reference.read_text())
    ids = saved["ids"]
    ref = saved["tokens"][: a.length]
    assert len(ref) == a.length
else:
    ids = tokens.prompt([dict(role="user", content=a.text)])
    ref = []
e = Engine(
    a.model,
    threads=a.threads,
    capacity=8192,
    chunk=2048,
    bits=a.bits,
    dense=a.dense,
    hc=a.hc,
    touch=True,
    draft=3,
)
e.switch(e.stage())
e.set_threshold(a.threshold)
cache = Prefix(e, 1024, 512 << 20)
first = cache.prefill(ids)
if not ref:
    ref = list(e.generate_ids(first, len(ids), a.length, 0))
else:
    assert ref[0] == first
print("ref", len(ids), len(ref), tokens.enc.decode(ref[:40]), flush=True)


def trial(depth, forced):
    anchor = cache.prefill(ids)
    assert cache.stats["hit_tokens"] == len(ids)
    result = [anchor]
    start = time.perf_counter()
    rounds = []
    while len(result) < len(ref):
        left = len(ref) - len(result)
        k = min(left - 1, depth)
        pos = len(ids) + len(result) - 1
        if k:
            hints = None
            if forced:
                hints = ref[len(result) : len(result) + k]
                accepted = len(rounds) % (k + 1)
                if accepted < k:
                    hints[accepted] = (hints[accepted] + 1) % 248320
            chunk, _ = e.verify(result[-1], pos, k, hints)
            if forced:
                assert len(chunk) == 1 + accepted, (accepted, chunk)
            rounds.append(len(chunk))
        else:
            chunk = [e.run([result[-1]], pos, decode=True)]
        assert chunk == ref[len(result) : len(result) + len(chunk)], (
            depth,
            forced,
            len(result),
            chunk,
            ref[len(result) : len(result) + len(chunk)],
        )
        result += chunk
    print(
        json.dumps(
            dict(
                k=depth,
                oracle_proposals=forced,
                output=len(result),
                checks=len(rounds),
                mean_tokens=sum(rounds) / len(rounds),
                hist=[rounds.count(i) for i in range(1, depth + 2)],
                ms_per_token=1000 * (time.perf_counter() - start) / (len(result) - 1),
            )
        ),
        flush=True,
    )


for depth in map(int, a.depths.split(",")):
    if not a.skip_forced:
        trial(depth, True)
    trial(depth, False)
e.close()
