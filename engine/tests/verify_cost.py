"""Diagnostic only: time the verifier on known correct continuations, excluding drafter.

Each output must equal the already recorded direct result. Never use this
measurement as a generation benchmark; the correct proposals are supplied.
"""

from pathlib import Path
import argparse
import json
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Engine
from prefix import Prefix

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("trace", type=Path)
p.add_argument("--threads", type=int, default=84)
p.add_argument("--bits", type=int, choices=(4, 8), required=True)
p.add_argument("--length", type=int, default=241)
a = p.parse_args()
data = json.loads(a.trace.read_text())
ids = data["ids"]
ref = data["tokens"][: a.length]
assert len(ref) == a.length and (a.length - 1) % 12 == 0
e = Engine(
    a.model,
    threads=a.threads,
    bits=a.bits,
    dense=a.bits,
    hc=8,
    draft=3,
    touch=True,
    capacity=8192,
    chunk=2048,
)
e.switch(e.stage())
c = Prefix(e, 1024, 1024 << 20)
assert c.prefill(ids) == ref[0]
for width in (2, 3, 4):
    assert c.prefill(ids) == ref[0] and c.stats["hit_tokens"] == len(ids)
    start = time.perf_counter()
    for j in range(1, len(ref), width):
        out, _ = e.verify(ref[j - 1], len(ids) + j - 1, width - 1, proposals=ref[j : j + width - 1])
        assert out == ref[j : j + width], j
    dt = (time.perf_counter() - start) * 1000
    print(
        json.dumps(
            dict(
                type="known_correct_no_drafter",
                rows=width,
                steps=(len(ref) - 1) // width,
                verifier_ms=dt * width / (len(ref) - 1),
                cost_per_row_ms=dt / (len(ref) - 1),
            )
        ),
        flush=True,
    )
e.close()
