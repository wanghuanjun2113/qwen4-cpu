"""Compare chunked prefill and one-shot prefill at the level of live state."""

import argparse
import ctypes as C
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Engine
from tokens import Tokens
from client import Client

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--bits", type=int, default=8)
p.add_argument("--dense", type=int, default=8)
p.add_argument("--hc", type=int)
p.add_argument("--threads", type=int, default=84)
p.add_argument("--sizes", default="32,1024")
p.add_argument("--interactive", action="store_true")
args = p.parse_args()
tok = Tokens(args.model)


class Local:
    def get(self, path, body):
        return dict(tokens=tok.prompt(body["messages"]))


ids = Client.prompt(Local(), 2061, 47)
e = Engine(
    args.model,
    threads=args.threads,
    chunk=4096,
    capacity=8192,
    bits=args.bits,
    dense=args.dense,
    hc=args.hc,
)
e.switch(e.stage())


def capture(n, split):
    if split:
        e.run(ids[:split], sample=False)
    e.run(ids[split:n], split)
    v = np.ctypeslib.as_array((C.c_float * (e.rec_bytes // 4)).from_address(e.rec)).copy()
    data = np.ctypeslib.as_array((C.c_float * (e.capacity * e.kv_bytes // 4)).from_address(e.kv)).reshape(
        10, -1
    )
    return dict(
        logits=np.ctypeslib.as_array((C.c_float * 248320).from_address(e.logits)).copy(),
        ssm=v[: 30 * 32 * 128 * 128].reshape(30, -1),
        conv=v[30 * 32 * 128 * 128 : 30 * 32 * 128 * 128 + 30 * 3 * 8192].reshape(30, -1),
        tail=v[-8192:],
        ple=v[30 * 32 * 128 * 128 + 30 * 3 * 8192 : -8192 - 123],
        kv=data[:, : n * 320].view(np.uint16).copy(),
        index=data[:, e.capacity * 320 : e.capacity * 320 + n * 128].copy(),
    )


def check(n):
    ref = capture(n, 0)
    for split in (0, n - 1, n // 2):
        trial = capture(n, split)
        print("size", n, "split", split, "ref,trial", ref["logits"].argmax(), trial["logits"].argmax())
        for key, a in ref.items():
            diff = np.abs(a - trial[key])
            print(key, np.count_nonzero(diff), np.max(diff), diff.max(axis=1)[:10] if a.ndim == 2 else "")
        for key in ref:
            np.testing.assert_array_equal(trial[key], ref[key], err_msg=f"{n=} {split=} {key=}")


for n in map(int, args.sizes.split(",")):
    check(n)
if args.interactive:
    for line in sys.stdin:
        if line.strip() == "exit":
            break
        e.switch(e.stage())
        for n in map(int, line.strip().split(",")):
            check(n)
e.close()
