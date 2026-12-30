"""Exercise prefix cuts and cold counterparts with the real engine."""

import argparse
import json
from pathlib import Path
from client import Client

p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=18329)
p.add_argument("--path", type=Path, required=True)
p.add_argument("--mode", choices=["cold", "cache"], required=True)
p.add_argument("--block", type=int, default=1024)
a = p.parse_args()
c = Client(a.port)
n = a.block
base = c.prompt(2 * n + 13, seed=47)
prompts = [base[: n - 1], base[:n], base[: n + 1], base[: 2 * n], base, base[: n + 7] + [314, 15, 92, 65]]
a.path.mkdir(parents=True, exist_ok=True)
for j, ids in enumerate(prompts):
    tok, _, info = c.run(ids, 9, f"{a.mode}-{j}")
    file = a.path / f"{j}.json"
    if a.mode == "cold":
        assert info["cache"]["hit_tokens"] == 0
        file.write_text(json.dumps(tok))
    else:
        assert tok == json.loads(file.read_text()), j
        dup, _, full = c.run(ids, 9, f"repeat-{j}")
        assert tok == dup and full["cache"]["hit_tokens"] == len(ids)
