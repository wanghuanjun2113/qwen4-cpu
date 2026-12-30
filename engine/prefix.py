"""Bounded, per-model prefix checkpoints. The live sequence is always writable DRAM."""

from array import array
from collections import OrderedDict
import ctypes as C
import fcntl
import hashlib
import mmap
import os
from pathlib import Path
import struct
import tempfile
from threading import Thread
import zlib

HEADER = struct.Struct("<8s32sQII")
MAGIC = b"Q4CACHE3"


def view(pointer, size):
    return memoryview((C.c_ubyte * size).from_address(pointer)).cast("B")


class Prefix:
    def __init__(self, engine, block, dram_bytes=0, ssd_bytes=0, folder=None, *, overlap_write=False):
        if min(dram_bytes, ssd_bytes) < 0 or block < 1 or (ssd_bytes and not folder):
            raise ValueError("invalid cache budget, block size or SSD path")
        self.e, self.block = engine, block
        self.ram_max, self.disk_max = dram_bytes, ssd_bytes
        self.overlap_write = overlap_write and bool(ssd_bytes)
        self.writer = None
        self.ram, self.files = OrderedDict(), OrderedDict()
        self.ram_size = self.disk_size = 0
        self.stats = dict(
            dram_evictions=0,
            ssd_evictions=0,
            ssd_read_bytes=0,
            ssd_write_bytes=0,
            invalid=0,
            write_errors=0,
            hit_tokens=0,
            dram_hit_tokens=0,
            ssd_hit_tokens=0,
            total_hit_tokens=0,
        )
        if ssd_bytes:
            self.root = Path(folder) / "q4-prefix-v3"
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.lock = (self.root / ".owner").open("a")
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for path in sorted(self.root.glob("*.qkv"), key=lambda p: p.stat().st_mtime_ns):
                if path.is_symlink():
                    continue
                try:
                    pos, digest = path.stem.split("-")
                    if len(bytes.fromhex(digest)) != 32:
                        continue
                    key = int(pos), digest
                except ValueError:
                    continue
                self.files[key] = path.stat().st_size
                self.disk_size += self.files[key]
            self._trim(0)

    def _wait_write(self):
        if self.writer is not None:
            self.writer.join()
            self.writer = None

    def report(self):
        self._wait_write()
        return dict(
            self.stats,
            block_tokens=self.block,
            dram_bytes=self.ram_size,
            dram_budget=self.ram_max,
            ssd_bytes=self.disk_size,
            ssd_budget=self.disk_max,
            dram_entries=len(self.ram),
            ssd_entries=len(self.files),
        )

    def _path(self, key):
        return self.root / f"{key[0]}-{key[1]}.qkv"

    def _trim(self, extra):
        while self.files and self.disk_size + extra > self.disk_max:
            k = next(iter(self.files))
            self._path(k).unlink(missing_ok=True)
            self.disk_size -= self.files.pop(k)
            self.stats["ssd_evictions"] += 1

    def _spill(self, key, payload):
        size = len(payload) + HEADER.size
        if size > self.disk_max or key in self.files:
            return
        try:
            self._trim(size)
            with tempfile.NamedTemporaryFile(dir=self.root, delete=False) as f:
                try:
                    data = memoryview(payload)
                    state_crc = zlib.crc32(data[: self.e.rec_bytes])
                    kv_crc = zlib.crc32(data[self.e.rec_bytes :])
                    f.write(HEADER.pack(MAGIC, bytes.fromhex(key[1]), key[0], state_crc, kv_crc))
                    f.write(payload)
                    f.flush()
                    os.fsync(f.fileno())
                    if hasattr(os, "posix_fadvise"):
                        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                    os.replace(f.name, self._path(key))
                finally:
                    Path(f.name).unlink(missing_ok=True)
            self.files[key] = size
            self.disk_size += size
            self.stats["ssd_write_bytes"] += size
        except OSError:
            # Storage is optional. A failed spill cannot change the live sequence.
            self.stats["write_errors"] += 1

    def flush(self):
        self._wait_write()
        if self.disk_max:
            for key, payload in self.ram.items():
                self._spill(key, payload)

    def close(self):
        if self.disk_max:
            self.flush()
            self.lock.close()

    def _put(self, key, payload):
        if key in self.ram:
            self.ram.move_to_end(key)
            return
        if len(payload) > self.ram_max:
            self._spill(key, payload)
            return
        while self.ram_size + len(payload) > self.ram_max:
            old, data = self.ram.popitem(last=False)
            self.ram_size -= len(data)
            self.stats["dram_evictions"] += 1
            self._spill(old, data)
        self.ram[key] = payload
        self.ram_size += len(payload)

    def _invalid(self, key):
        self.stats["invalid"] += 1
        self.disk_size -= self.files.pop(key)
        self._path(key).unlink(missing_ok=True)

    def _valid_state(self, key, state, crc):
        if crc is None:
            return True
        self.stats["ssd_read_bytes"] += len(state)
        if zlib.crc32(state) == crc:
            return True
        self._invalid(key)
        return False

    def _get(self, key, size):
        if key in self.ram:
            self.ram.move_to_end(key)
            return self.ram[key], "dram", None
        if key not in self.files:
            return None
        path = self._path(key)
        try:
            with path.open("rb") as f:
                if os.fstat(f.fileno()).st_size != size + HEADER.size:
                    raise ValueError("size")
                magic, digest, pos, state_crc, kv_crc = HEADER.unpack(f.read(HEADER.size))
                if magic != MAGIC or digest.hex() != key[1] or pos != key[0]:
                    raise ValueError("key")
                # Verify directly on file pages, without allocating a second full checkpoint.
                mapping = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
                payload = memoryview(mapping)[HEADER.size :]
                # Only the last usable boundary needs its recurrent state.
                kv = payload[self.e.rec_bytes :]
                self.stats["ssd_read_bytes"] += len(kv) + HEADER.size
                if len(payload) != size or zlib.crc32(kv) != kv_crc:
                    raise ValueError("checksum")
        except (ValueError, OSError, struct.error):
            self._invalid(key)
            return None
        self.files.move_to_end(key)
        # A long restore must not evict the very next interval from DRAM.
        if self.ram_size + size <= self.ram_max:
            # A promoted entry owns anonymous pages independent of the file.
            if not self._valid_state(key, payload[: self.e.rec_bytes], state_crc):
                return None
            resident = mmap.mmap(-1, size, access=mmap.ACCESS_COPY)
            self._copy(resident, [payload], save=True)
            self._put(key, resident)
            return resident, "ssd", None
        return payload, "ssd", state_crc

    def _copy(self, packed, planes, save=False):
        planes = tuple(planes)
        if sum(map(len, planes)) != len(packed):
            raise RuntimeError("inconsistent prefix layout")
        if hasattr(self.e, "checkpoint_copy"):
            self.e.checkpoint_copy(packed, planes, save)
            return
        data = memoryview(packed)
        at = 0
        for plane in planes:
            part = data[at : at + len(plane)]
            if save:
                part[:] = plane
            else:
                plane[:] = part
            at += len(plane)

    def _regions(self, start, end):
        # Checkpoints contain one KV interval, its index plane, and the full
        # recurrent boundary. The last hidden row lets a full hit rerun the head.
        e = self.e
        yield view(e.rec, e.rec_bytes)
        kv, ix = e.kv_row_bytes, e.index_bytes
        layers = e.kv_bytes // (kv + ix)
        for layer in range(layers):
            p = e.kv + layer * e.capacity * (kv + ix)
            # MTP consumes the next embedding. Appending token start also
            # replaces the former placeholder key and pooled index at start-1.
            first = start - 1 if e.draft and layer == layers - 1 and start else start
            yield view(p + first * kv, (end - first) * kv)
            yield view(p + e.capacity * kv + first * ix, (end - first) * ix)

    def _size(self, start, end):
        e = self.e
        overlap = e.kv_row_bytes + e.index_bytes if e.draft and start else 0
        return e.rec_bytes + (end - start) * e.kv_bytes + overlap

    def prefill(self, ids):
        self._wait_write()
        e, n = self.e, len(ids)
        for name in ("dram_hit_tokens", "ssd_hit_tokens", "hit_tokens"):
            self.stats[name] = 0
        if not ids or n > e.capacity or min(ids) < 0 or max(ids) >= 248320:
            raise ValueError("invalid prompt")
        if not (self.ram_max or self.disk_max):
            return e.run(ids)
        # Never share a prefix across a weight, arithmetic, ABI or logic change.
        tag = (e.model_id, e.abi, e.resident_id, e.active[0], e.bits, e.dense, e.hc, e.kv_bytes, self.block)
        digest = hashlib.sha256(repr(tag).encode())
        tokens = memoryview(array("I", ids)).cast("B")
        lengths = {k[0] for k in (*self.files, *self.ram) if 0 < k[0] <= n}
        lengths.update(range(self.block, n, self.block))
        lengths.add(n)
        keys, prev = {}, 0
        for end in sorted(lengths):
            digest.update(tokens[prev * 4 : end * 4])
            keys[end] = (end, digest.hexdigest())
            prev = end
        cursor = 0
        boundary = None
        while cursor < n:
            start = cursor // self.block * self.block
            limit = min(n, start + self.block)
            for end in sorted((x for x in lengths if cursor < x <= limit), reverse=True):
                size = self._size(start, end)
                entry = self._get(keys[end], size)
                if entry is None:
                    continue
                payload, tier, state_crc = entry
                # Each interval contributes KV, but only the final verified
                # checkpoint contributes its recurrent state to continuation.
                parts = self._regions(start, end)
                next(parts)
                data = memoryview(payload)
                boundary = data[: e.rec_bytes]
                self._copy(data[e.rec_bytes :], parts)
                self.stats[f"{tier}_hit_tokens"] += end - cursor
                cursor = end
                break
            if cursor != limit:
                break
        if boundary is not None:
            if self._valid_state(keys[cursor], boundary, state_crc):
                self._copy(boundary, [view(e.rec, e.rec_bytes)])
            else:
                # A damaged final boundary cannot seed a continuation.
                cursor = self.stats["dram_hit_tokens"] = self.stats["ssd_hit_tokens"] = 0
            del boundary, data, payload, entry
        self.stats["hit_tokens"] = cursor
        self.stats["total_hit_tokens"] += cursor
        if cursor == n:
            return e.next_from_cache()
        while cursor < n:
            start = cursor // self.block * self.block
            end = min(n, start + self.block)
            token = e.run(ids[cursor:end], cursor, sample=end == n)
            size = self._size(start, end)
            if size <= max(self.ram_max, self.disk_max - HEADER.size):
                payload = mmap.mmap(-1, size, access=mmap.ACCESS_COPY)
                self._copy(payload, self._regions(start, end), save=True)
                if end == n and self.overlap_write and self.ram_size + size > self.ram_max:
                    # Only a detached final snapshot can overlap decoding. The writer
                    # owns the LRU until the next cache operation joins it.
                    worker = Thread(target=self._put, args=(keys[end], payload))
                    try:
                        worker.start()
                    except RuntimeError:  # The process may already be at its thread limit.
                        self._put(keys[end], payload)
                    else:
                        self.writer = worker
                else:
                    self._put(keys[end], payload)
            cursor = end
        return token
