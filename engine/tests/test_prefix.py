"""Portable prefix cache checks. No model, CPU extensions or network required."""

import ctypes as C
import sys
import tempfile
from threading import Event
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prefix import HEADER, Prefix


class Model:
    model_id, abi, active = "model", b"abi", ("v1",)
    resident_id = "unit-test"
    bits, dense, hc = 4, 8, 8
    rec_bytes, capacity, draft = 32, 32, 0
    kv_row_bytes, index_bytes, kv_bytes = 1280, 512, 17920

    def __init__(self):
        self.buf = C.create_string_buffer(self.rec_bytes + self.kv_bytes * self.capacity)
        self.rec = C.addressof(self.buf)
        self.kv = self.rec + self.rec_bytes

    def run(self, ids, start=0, sample=True):
        if not start:
            C.memset(self.rec, 0, self.rec_bytes)
        state = (C.c_ubyte * self.rec_bytes).from_address(self.rec)
        for i, value in enumerate(ids, start):
            state[i] = value
            for layer in range(10):
                p = self.kv + layer * self.capacity * 1792
                C.memset(p + 1280 * i, value + layer, 1280)
                C.memset(p + 1280 * self.capacity + 512 * i, value + layer + 1, 512)
        return self.next_from_cache()

    def next_from_cache(self):
        return sum(C.string_at(self.rec, self.rec_bytes))


class Tests(unittest.TestCase):
    def compare(self, cache, ids, expected):
        e, ref = cache.e, Model()
        C.memset(e.rec, 0, len(e.buf))
        self.assertEqual(cache.prefill(ids), ref.run(ids))
        self.assertEqual(cache.stats["hit_tokens"], expected)
        self.assertEqual(e.buf.raw, ref.buf.raw)
        self.assertLessEqual(cache.ram_size, cache.ram_max)
        self.assertEqual(cache.ram_size, sum(map(len, cache.ram.values())))
        self.assertLessEqual(cache.disk_size, cache.disk_max)

    def test_cuts(self):
        c = Prefix(Model(), 4, 4 << 20)
        a = list(range(1, 14))
        self.compare(c, a[:3], 0)
        self.compare(c, a, 3)
        self.compare(c, a, 13)
        self.compare(c, a[:9] + [99], 8)
        c.e.active = ("v2",)
        self.compare(c, a, 0)
        c.e.active = ("v1",)
        self.compare(c, a, 13)
        c.e.bits = 8
        self.compare(c, a, 0)

    def test_ssd(self):
        a = list(range(1, 14))
        with tempfile.TemporaryDirectory() as d:
            c = Prefix(Model(), 4, 190000, 1 << 20, d)
            self.compare(c, a, 0)
            self.compare(c, a, len(a))
            self.assertGreater(c.stats["ssd_hit_tokens"], 0)
            c.flush()
            c.close()
            c = Prefix(Model(), 4, 0, 1 << 20, d)
            self.compare(c, a, len(a))
            path = next(Path(d).glob("*/8-*.qkv"))
            path.write_bytes(path.read_bytes()[:50])
            self.compare(c, a, 4)
            self.assertEqual(c.stats["invalid"], 1)
            self.compare(c, a, len(a))
            c.close()

    def test_only_final_state_is_read_and_verified(self):
        a = list(range(1, 9))
        with tempfile.TemporaryDirectory() as d:
            c = Prefix(Model(), 4, 0, 1 << 20, d)
            self.compare(c, a, 0)
            first = next(c.root.glob("4-*.qkv"))
            data = bytearray(first.read_bytes())
            data[HEADER.size] ^= 1
            first.write_bytes(data)
            # The first interval supplies only KV when the second one is present.
            self.compare(c, a, 8)
            self.assertEqual(c.stats["ssd_read_bytes"], c.disk_size - c.e.rec_bytes)
            self.assertEqual(c.stats["invalid"], 0)
            self.compare(c, a[:4], 0)
            self.assertEqual(c.stats["invalid"], 1)
            self.compare(c, a[:4], 4)
            last = next(c.root.glob("8-*.qkv"))
            data = bytearray(last.read_bytes())
            data[-1] ^= 1
            last.write_bytes(data)
            self.compare(c, a, 4)
            self.assertEqual(c.stats["invalid"], 2)
            self.compare(c, a, 8)
            c.close()

    def test_promoted_entry_has_its_own_pages(self):
        a = [1, 2, 3, 4]
        with tempfile.TemporaryDirectory() as d:
            c = Prefix(Model(), 4, 0, 1 << 20, d)
            self.compare(c, a, 0)
            c.close()
            c = Prefix(Model(), 4, 1 << 20, 1 << 20, d)
            self.compare(c, a, 4)
            self.assertEqual(c.stats["ssd_hit_tokens"], 4)
            path = next(c.root.glob("4-*.qkv"))
            path.write_bytes(bytes(path.stat().st_size))
            self.compare(c, a, 4)
            self.assertEqual(c.stats["dram_hit_tokens"], 4)
            c.close()

    def test_final_spill_is_detached_and_drained(self):
        a = [9, 8, 7, 6]
        with tempfile.TemporaryDirectory() as d:
            c = Prefix(Model(), 4, 0, 1 << 20, d, overlap_write=True)
            started, release = Event(), Event()
            spill = c._spill

            def hold(key, payload):
                started.set()
                release.wait(5)
                spill(key, payload)

            c._spill = hold
            try:
                self.assertEqual(c.prefill(a), Model().run(a))
                self.assertTrue(started.wait(5))
                self.assertTrue(c.writer.is_alive())
                C.memset(c.e.rec, 0xBE, len(c.e.buf))
            finally:
                release.set()
            self.compare(c, a, 4)
            self.assertIsNone(c.writer)
            c.prefill([1, 2, 3])
            self.assertEqual(c.report()["ssd_entries"], 2)
            c.prefill([2, 3])
            c.close()
            self.assertIsNone(c.writer)
            c = Prefix(Model(), 4, 0, 1 << 20, d)
            self.compare(c, [2, 3], 2)
            c.close()

    def test_no_writer_thread_falls_back_to_sync(self):
        with tempfile.TemporaryDirectory() as d:
            c = Prefix(Model(), 4, 0, 1 << 20, d, overlap_write=True)
            with patch("prefix.Thread.start", side_effect=RuntimeError):
                self.compare(c, [1, 2], 0)
            self.assertIsNone(c.writer)
            self.compare(c, [1, 2], 2)
            c.close()

    def test_mtp_planes(self):
        e = Model()
        e.draft = 3
        e.kv_bytes = 11 * 1792
        e.buf = C.create_string_buffer(e.rec_bytes + e.capacity * e.kv_bytes)
        e.rec = C.addressof(e.buf)
        e.kv = e.rec + e.rec_bytes
        c = Prefix(e, 4, 4 << 20)
        self.assertEqual(len(list(c._regions(0, 4))), 23)
        for start in (0, 4):
            for i, part in enumerate(c._regions(start, start + 4)):
                part[:] = bytes([i + start]) * len(part)
        raw = b"".join(c._regions(4, 8))
        self.assertEqual(len(raw), e.rec_bytes + e.kv_bytes * 4 + 1792)
        self.assertEqual(raw[-1], 26)
        # The first MTP row recomputed in a continuation belongs to the prior block.
        previous = list(c._regions(0, 4))[-2:]
        self.assertEqual(previous[0][-1], 25)
        self.assertEqual(previous[1][-1], 26)
        self.assertEqual(previous[0][-1281], 21)
        self.assertEqual(previous[1][-513], 22)

    def test_disabled(self):
        for budget in (0, 1):
            cache = Prefix(Model(), 4, budget)
            self.compare(cache, [1, 2], 0)
            self.compare(cache, [1, 2], 0)


if __name__ == "__main__":
    unittest.main()
