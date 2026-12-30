"""Control an existing local server at a request boundary."""

import argparse
import json
import os
import socket

p = argparse.ArgumentParser()
p.add_argument("action", choices=["status", "reload", "rollback", "flush"])
p.add_argument("--port", type=int, default=18329)
p.add_argument("--socket")
p.add_argument("--epoch", type=int)
p.add_argument("--sha256")
args = p.parse_args()
payload = {k: v for k, v in vars(args).items() if k in ("action", "epoch", "sha256") and v is not None}
with socket.socket(socket.AF_UNIX) as s:
    s.connect(args.socket or f"/tmp/q4cpu-{os.getuid()}-{args.port}.sock")
    s.sendall(json.dumps(payload).encode() + b"\n")
    response = json.loads(s.makefile("rb").readline())
print(json.dumps(response))
raise SystemExit(int("error" in response))
