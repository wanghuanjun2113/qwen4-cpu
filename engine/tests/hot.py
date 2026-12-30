"""Build a real forward variant and exercise live commit, rejection and rollback."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time

from client import Client

root = Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser()
p.add_argument("--port", type=int, default=18329)
p.add_argument("--socket")
p.add_argument("--build-only", type=Path)
a = p.parse_args()


def variant():
    with tempfile.TemporaryDirectory() as d:
        dst = Path(d)
        for name in [
            "build.sh",
            "build_native.py",
            "cpu.py",
            "simd.hpp",
            "portable.hpp",
            "forward.cpp",
            "state.hpp",
            "kernels.hpp",
            "attention.hpp",
            "decode.hpp",
            "sdot.hpp",
            "activation.hpp",
            "verify.hpp",
        ]:
            shutil.copy2(root / name, dst / name)
        # Change the actual weight fetch policy, preserving tensor semantics.
        hp = dst / "decode.hpp"
        code = hp.read_text()
        assert "__builtin_prefetch" in code
        hp.write_text(
            "".join(
                line
                for line in code.splitlines(True)
                if "__builtin_prefetch" not in line and "auto addr" not in line
            )
        )
        profile = json.loads((root / "build/native.json").read_text())["kernel"]
        subprocess.run(["./build.sh", "--kernel", profile, "forward"], cwd=dst, check=True)
        return (dst / "build/forward.so").read_bytes()


def control(action, **args):
    with socket.socket(socket.AF_UNIX) as s:
        s.settimeout(300)
        s.connect(a.socket or f"/tmp/q4cpu-{os.getuid()}-{a.port}.sock")
        s.sendall(json.dumps(dict(action=action, **args)).encode() + b"\n")
        return json.loads(s.makefile("rb").readline())


def symlink(target):
    tmp = root / f"build/.forward-{os.getpid()}"
    os.symlink(target, tmp)
    os.replace(tmp, root / "build/forward.so")


def run():
    start = time.monotonic()
    raw = variant()
    digest = hashlib.sha256(raw).hexdigest()
    name = f"forward-{digest[:20]}.so"
    print(json.dumps(dict(build_s=time.monotonic() - start, sha256=digest)))
    if a.build_only:
        a.build_only.mkdir(parents=True, exist_ok=True)
        (a.build_only / name).write_bytes(raw)
        return
    link = root / "build/forward.so"
    old = os.readlink(link)
    state = control("status")
    client = Client(a.port)
    assert state["build"] == hashlib.sha256(link.read_bytes()).hexdigest() != digest
    assert state["epoch"] >= 1
    ids = client.prompt(127, 192)
    tokens, _, _ = client.run(ids, 25, "before")
    dest = link.with_name(name)
    if dest.exists():
        assert dest.read_bytes() == raw
    else:
        dest.write_bytes(raw)
    try:
        symlink(name)
        assert "error" in control("reload", epoch=state["epoch"] - 1)
        assert "error" in control("reload", sha256="0" * 64)
        assert control("status")["epoch"] == state["epoch"]
        changed = control("reload", epoch=state["epoch"], sha256=digest)
        assert changed["build"] == digest and changed["epoch"] == state["epoch"] + 1
        actual, _, report = client.run(ids, 25, "during")
        assert tokens == actual and report["cache"]["hit_tokens"] == 0
    finally:
        symlink(old)
        if control("status")["build"] == digest:
            restored = control("rollback")
    assert restored["build"] == state["build"] and restored["epoch"] == state["epoch"] + 2
    assert all(state[k] == changed[k] == restored[k] for k in ("resident", "pid", "model_id", "abi"))
    assert client.run(ids, 25, "after")[0] == tokens
    print(
        json.dumps(
            dict(
                pid=state["pid"],
                resident=state["resident"],
                before=state["build"],
                commit_ms=changed["update_ms"],
                rollback_ms=restored["update_ms"],
                epoch=restored["epoch"],
            )
        )
    )


if __name__ == "__main__":
    run()
