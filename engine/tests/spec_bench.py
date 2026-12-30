"""Developer performance comparison, using real draft scores only."""

import argparse
import json
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Engine
from prefix import Prefix

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("trace", type=Path)
p.add_argument("--bits", type=int, required=True)
p.add_argument("--save", type=Path, required=True)
a = p.parse_args()
a.save.mkdir(parents=True, exist_ok=False)
data = json.loads(a.trace.read_text())
ids = data["ids"]
ref = data["tokens"][:257]
assert len(ref) == 257 and len(ids) == 2048
e = Engine(
    a.model, threads=84, bits=a.bits, dense=a.bits, hc=8, draft=3, chunk=2048, capacity=8192, touch=True
)
e.switch(e.stage())
cache = Prefix(e, 1024, 1024 << 20)
start = time.perf_counter()
assert cache.prefill(ids) == ref[0]
print(
    json.dumps(
        dict(
            start_s=e.load_s,
            prefill_s=time.perf_counter() - start,
            peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
    ),
    flush=True,
)
for depth, prob in [(1, 0.0), (2, 0.0), (1, 0.25), (1, 0.50), (2, 0.50)]:
    e.set_threshold(prob)
    first = cache.prefill(ids)
    start = time.perf_counter()
    out = list(e.generate_ids(first, len(ids), len(ref), depth))
    elapsed = 1000 * (time.perf_counter() - start)
    assert out == ref, (depth, prob, next(i for i in range(len(out)) if out[i] != ref[i]))
    rec = dict(
        draft=depth,
        threshold=prob,
        tpot_ms=elapsed / (len(out) - 1),
        advance=sum(e.last_steps) / len(e.last_steps),
        step_ms=elapsed / len(e.last_steps),
        steps=len(e.last_steps),
        counts=[e.last_steps.count(i) for i in range(1, depth + 2)],
    )
    print(json.dumps(rec), flush=True)
    (a.save / f"d{depth}-p{int(prob * 100)}.json").write_text(json.dumps(dict(**rec, tokens=out)))
for width in [2, 3, 4]:
    assert cache.prefill(ids) == ref[0]
    start = time.perf_counter()
    for j in range(1, 241, width):
        got, _ = e.verify(ref[j - 1], len(ids) + j - 1, width - 1, ref[j : j + width - 1])
        assert got == ref[j : j + width]
    print(
        json.dumps(
            dict(
                diagnostic="known_correct_no_draft",
                rows=width,
                cost_per_row_ms=(time.perf_counter() - start) * 1000 / 240,
            )
        ),
        flush=True,
    )
e.close()
