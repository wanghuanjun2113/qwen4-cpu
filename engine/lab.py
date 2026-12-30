"""Local interactive timing helper. No listening network port."""

import argparse
import json
import sys
import time
from runtime import Engine
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("model")
p.add_argument("--threads", type=int, default=80)
p.add_argument("--chunk", type=int, default=512)
p.add_argument("--capacity", type=int, default=40960)
p.add_argument("--bits", type=int, default=8)
p.add_argument("--draft", type=int, default=0)
p.add_argument("--hc", type=int)
p.add_argument("--dense", type=int, default=8)
p.add_argument("--nodes", type=lambda t: list(map(int, t.split(","))))
p.add_argument("--touch", action="store_true")
p.add_argument("--profile", action="store_true")
args = p.parse_args()
e = Engine(**vars(args))
print("ready", e.load_s, e.cores, e.rec_bytes, e.kv_bytes, flush=True)
for line in sys.stdin:
    try:
        if line.strip() == "exit":
            break
        spec = json.loads(line)
        e.switch(e.stage())
        e.set_threshold(spec.get("probability", 0))
        if "text" in spec:
            from tokens import Tokens

            if "tok" not in globals():
                tok = Tokens(args.model)
            ids = tok.prompt([{"role": "user", "content": spec["text"]}])
        else:
            ids = spec.get("ids") or [(31 * i + 12) % 10000 for i in range(spec.get("n", 1))]
        if "file" in spec:
            ids = json.loads(Path(spec["file"]).read_text())["ids"]
        count = spec.get("out", 1)
        start = time.monotonic()
        out = [e.run(ids)]
        mid = time.monotonic()
        pre = e.metrics()
        log = (e.active[0][:10], len(ids), out[0], round(1e3 * (mid - start), 3), pre)
        print("prefill", *log, flush=True)
        stream = e.generate_ids(out[0], len(ids), count, spec.get("draft"))
        next(stream)
        for token in stream:
            out.append(token)
            if spec.get("eos") and token in (248044, 248046):
                break
        end = time.monotonic()
        print(
            "steps",
            len(e.last_steps),
            "length",
            sum(e.last_steps) / max(len(e.last_steps), 1),
            "hist",
            [e.last_steps.count(k) for k in range(1, 5)],
            flush=True,
        )
        print(
            "decode",
            round(1e3 * (end - mid) / max(len(out) - 1, 1), 3),
            e.metrics(),
            len(out),
            out[:32],
            flush=True,
        )
        if "save" in spec:
            Path(spec["save"]).write_text(
                json.dumps(
                    dict(
                        ids=ids,
                        tokens=out,
                        accepted=e.last_steps,
                        ttft_ms=(mid - start) * 1000,
                        tpot_ms=(end - mid) * 1000 / max(len(out) - 1, 1),
                    )
                )
            )
        if "tok" in globals():
            print(tok.enc.decode(out[:300]), flush=True)
    except Exception as exc:
        print(repr(exc), flush=True)
e.close()
