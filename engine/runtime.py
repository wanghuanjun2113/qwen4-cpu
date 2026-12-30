"""One owner for the CPU team and all long-lived model and sequence state."""

import _ctypes
import ctypes as C
import hashlib
import os
import time
import tempfile
from pathlib import Path

from manifest import manifest
from cpu import available_cpus, profiles

HERE = Path(__file__).resolve().parent
INT, IP, PTR, STR = C.c_int, C.POINTER(C.c_int), C.c_void_p, C.c_char_p
PHASES = (
    "embedding",
    "attn_mix",
    "in_proj",
    "gdn",
    "qsa",
    "out_proj",
    "mlp_mix",
    "routing",
    "gate_up",
    "silu",
    "down",
    "combine",
    "ple",
    "final",
    "lm_head",
    "reset",
    "conv",
    "index",
    "draft_history",
    "draft_total",
    "hc_norm",
    "hc_pack",
    "hc_low",
)


def cores_for(threads, nodes=None):
    allowed = available_cpus()
    if threads < 1:
        raise ValueError("threads must be positive")
    cpu = Path("/sys/devices/system/node")
    ids = sorted(int(p.name[4:]) for p in cpu.glob("node[0-9]*")) if nodes is None else nodes
    if not cpu.is_dir() or not ids:
        if nodes is not None or threads > len(allowed):
            raise ValueError("no NUMA topology or insufficient available CPUs")
        return sorted(allowed)[:threads]
    by_node = [[c for c in sorted(allowed) if (cpu / f"node{n}/cpu{c}").exists()] for n in ids]
    if nodes is None:
        by_node = [group for group in by_node if group]
    if not by_node or len(set(ids)) != len(ids) or not all(by_node):
        raise ValueError(f"unavailable NUMA nodes {ids}")
    # Balance counts first. Keep each NUMA shard contiguous in rank space.
    chosen = [[] for _ in by_node]
    for i in range(max(map(len, by_node))):
        for j, group in enumerate(by_node):
            if i < len(group) and threads:
                chosen[j].append(group[i])
                threads -= 1
    if threads or not any(chosen):
        raise ValueError("not enough CPUs in the requested cpuset")
    return sum(chosen, [])


def bind(lib, name, result, *args):
    fn = getattr(lib, name)
    fn.restype, fn.argtypes = result, args
    return fn


class Engine:
    def __init__(
        self,
        model,
        *,
        threads=None,
        nodes=None,
        capacity=40960,
        chunk=512,
        bits=8,
        dense=8,
        hc=None,
        touch=False,
        profile=False,
        kv_dir=None,
        draft=0,
    ):
        if not 0 <= draft <= 3 or (draft and 16 in (bits, dense, hc)):
            raise ValueError("MTP requires 4/8-bit projections, draft depth 0..3")
        self.proposed = self.checked = self.suffix_steps = 0
        self.last_steps = []
        self.draft = draft
        self.threshold = 0.0
        self.hc = dense if hc is None else hc
        if not {bits, dense, self.hc} <= {4, 8, 16}:
            raise ValueError("bits must be 4, 8 or 16")
        if not 1 <= chunk <= min(8192, capacity) or capacity > 1048576:
            raise ValueError("bad chunk or capacity")
        self.original = available_cpus()
        if threads is None:
            threads = min(80, len(self.original))
        self.cores = cores_for(threads, nodes)
        self.capacity, self.chunk, self.profile = capacity, chunk, profile
        self.bits, self.dense = bits, dense
        self.started = time.monotonic()
        data, self.model_id = manifest(Path(model))
        path = (HERE / "build/resident.so").resolve(strict=True)
        self.resident_id = hashlib.sha256(path.read_bytes()).hexdigest()
        self.base = lib = C.CDLL(str(path))
        if not hasattr(lib, "resident_kernel"):
            raise RuntimeError("Legacy native libraries. Run ./install.sh first.")
        self.kernel = bind(lib, "resident_kernel", STR)().decode()
        if self.kernel not in profiles():
            raise RuntimeError(f"Incompatible CPU kernel {self.kernel}. Rerun ./install.sh.")
        self.abi = bind(lib, "resident_abi", STR)()
        self.rec_bytes = bind(lib, "rec_bytes", C.c_size_t)()
        self.kv_row_bytes = bind(lib, "kv_row_bytes", C.c_size_t)()
        self.index_bytes = bind(lib, "index_bytes", C.c_size_t)()
        self.kv_bytes = bind(lib, "kv_bytes", C.c_size_t, INT)(draft)
        create = bind(lib, "create", PTR, STR, STR, IP, INT, INT, INT, INT, INT, INT, INT, INT, STR)
        error = C.create_string_buffer(512)
        self.active = self.previous = None
        self.handle = create(
            os.fsencode(model),
            data,
            (INT * threads)(*self.cores),
            threads,
            capacity,
            chunk,
            bits,
            dense,
            self.hc,
            touch,
            draft,
            error,
        )
        if not self.handle:
            if hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, self.original)
            raise RuntimeError(error.value.decode())
        self.kv_storage = "dram"
        if kv_dir:
            try:
                Path(kv_dir).mkdir(mode=0o700, parents=True, exist_ok=True)
                with tempfile.TemporaryFile(dir=kv_dir) as f:
                    size = self.kv_bytes * self.capacity
                    if hasattr(os, "posix_fallocate"):
                        os.posix_fallocate(f.fileno(), 0, size)
                    else:
                        f.truncate(size)
                    if bind(lib, "back_context", INT, PTR, INT)(self.handle, f.fileno()):
                        raise OSError("failed to map the live KV file")
                self.kv_storage = "file"
            except Exception:
                self.close()
                raise
        access = bind(lib, "storage", PTR, PTR, INT)
        self.rec, self.kv, self.logits = [access(self.handle, i) for i in range(3)]
        self._checkpoint_copy = bind(
            lib, "checkpoint_copy", None, PTR, PTR, C.POINTER(PTR), C.POINTER(C.c_size_t), INT, INT
        )
        self.measure = bind(lib, "metrics", None, PTR, C.POINTER(C.c_double), INT)
        self.metrics()
        self.load_s = time.monotonic() - self.started
        self.epoch = 0

    def metrics(self):
        out = (C.c_double * 32)()
        self.measure(self.handle, out, self.profile)
        return {key: round(1000 * t, 3) for key, t in zip(PHASES, out) if t}

    def close(self):
        if self.handle:
            bind(self.base, "destroy", None, PTR)(self.handle)
            self.handle = None
            if hasattr(os, "sched_setaffinity"):
                os.sched_setaffinity(0, self.original)
            self._release(self.active)
            if self.previous is not self.active:
                self._release(self.previous)
            self.active = self.previous = None

    @staticmethod
    def _release(candidate):
        if candidate is not None:
            _ctypes.dlclose(candidate[2]._handle)

    def stage(self, path=None, expected=None):
        path = (path or HERE / "build/forward.so").resolve(strict=True)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and expected != digest:
            raise ValueError("staged build changed")
        for existing in (self.active, self.previous):
            if existing and existing[0] == digest:
                return existing
        if path.name != f"forward-{digest[:20]}.so" and self.active:
            raise ValueError("publish a content-addressed build with build.sh")
        lib = C.CDLL(str(path))
        try:
            if (
                bind(lib, "forward_abi", STR)() != self.abi
                or bind(lib, "forward_kernel", STR)().decode() != self.kernel
            ):
                raise ValueError("incompatible resident ABI")
            verify = bind(lib, "verify", INT, PTR, IP, INT, INT, IP, INT, IP)
            bind(lib, "draft_probability", None, PTR, C.c_float)
            return digest, bind(lib, "forward", INT, PTR, IP, INT, INT, INT), lib, verify
        except Exception:
            _ctypes.dlclose(lib._handle)
            raise

    def switch(self, candidate):
        if candidate is self.active:
            return
        if self.active:
            probe = (INT * 2)(123, 456)
            token = candidate[1](self.handle, probe, 0, 2, 1)
            if not 0 <= token < 248320:
                if candidate is not self.previous:
                    self._release(candidate)
                raise RuntimeError("candidate probe failed")
        old = self.previous
        self.previous, self.active = self.active, candidate
        self.epoch += 1
        if old is not self.active:
            self._release(old)

    def verify(self, token, start, depth, proposals=None):
        if not 1 <= depth <= self.draft or not 0 < start <= self.capacity - depth - 1:
            raise ValueError("invalid MTP width or position")
        hints = [] if proposals is None else list(proposals)
        if (proposals is not None and len(hints) != depth) or any(
            not 0 <= v < 248320 for v in [token, *hints]
        ):
            raise ValueError("invalid proposal")
        ids = (INT * (depth + 1))(token, *hints)
        out = (INT * (depth + 1))()
        stats = (INT * 2)()
        n = self.active[3](self.handle, ids, start, depth + 1, out, int(proposals is None), stats)
        self.proposed += stats[0]
        self.checked += stats[1]
        if not 1 <= n <= depth + 1:
            raise RuntimeError(f"verification failed {n}")
        return out[:n], list(ids)[1:]

    def set_threshold(self, probability):
        if not 0 <= probability <= 1:
            raise ValueError("invalid draft probability")
        bind(self.active[2], "draft_probability", None, PTR, C.c_float)(self.handle, probability)
        self.threshold = probability

    def generate_ids(self, first, start, count, depth=None):
        depth = self.draft if depth is None else depth
        token = first
        self.last_steps = []
        self.proposed = self.checked = self.suffix_steps = 0
        history = [token]
        # Per request only. A lookup can propose three tokens from an
        # earlier continuation. The full target still verifies every row.
        suffixes = {}
        yield token
        left = count - 1
        while left > 0:
            k = min(left - 1, depth)
            if k:
                hints = None
                if k == 3 and len(history) >= 12:
                    at = suffixes.get(tuple(history[-12:]))
                    if at is not None and at + k <= len(history):
                        hints = history[at : at + k]
                        self.suffix_steps += 1
                chunk, _ = self.verify(token, start, k, hints)
                if depth == 3:
                    for value in chunk:
                        if len(history) >= 12:
                            suffixes[tuple(history[-12:])] = len(history)
                        history.append(value)
            else:
                chunk = [self.run([token], start, decode=True)]
            self.last_steps.append(len(chunk))
            yield from chunk
            token = chunk[-1]
            start += len(chunk)
            left -= len(chunk)

    def checkpoint_copy(self, packed, planes, save):
        count = len(planes)
        pointers = (PTR * count)(*(C.addressof(C.c_ubyte.from_buffer(p)) for p in planes))
        sizes = (C.c_size_t * count)(*map(len, planes))
        self._checkpoint_copy(
            self.handle, C.byref(C.c_ubyte.from_buffer(packed)), pointers, sizes, count, save
        )

    def next_from_cache(self):
        token = self.active[1](self.handle, None, 0, 0, 3)
        if token < 0:
            raise RuntimeError("cached readout failed")
        return token

    def run(self, ids, start=0, sample=True, *, decode=False):
        if decode and len(ids) != 1:
            raise ValueError("decode must consume one token")
        if not ids or start < 0 or start + len(ids) > self.capacity:
            raise ValueError("invalid input length")
        if min(ids) < 0 or max(ids) >= 248320:
            raise ValueError("token out of vocabulary")
        x = (INT * len(ids))(*ids)
        for i in range(0, len(ids), self.chunk):
            n = min(self.chunk, len(ids) - i)
            ptr = C.cast(C.byref(x, i * 4), IP)
            result = self.active[1](
                self.handle, ptr, start + i, n, 2 if decode else int(sample and i + n == len(ids))
            )
            if result < 0:
                raise RuntimeError(f"forward failed {result}")
        return result
