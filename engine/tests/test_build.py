"""Host-independent CPU selection and native-library cache tests."""

import os
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_native as build
import cpu
from runtime import cores_for


class Selection(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.chdir, os.getcwd())

    def test_no_numa(self):
        with (
            patch("runtime.available_cpus", return_value={4, 6}),
            patch.object(Path, "is_dir", return_value=False),
        ):
            self.assertEqual(cores_for(2), [4, 6])
            with self.assertRaises(ValueError):
                cores_for(2, [0])

    def arm(self, hwcap):
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(cpu.platform, "machine", return_value="aarch64"),
            patch.object(cpu.ctypes, "CDLL") as lib,
        ):
            lib.return_value.getauxval.return_value = hwcap
            return cpu.profiles()

    def test_hwcap(self):
        sdot = 2 | (1 << 7) | (1 << 8) | (1 << 12) | (1 << 20)
        self.assertEqual(self.arm(sdot), ["sdot", "neon", "portable"])
        for bit in (7, 8, 12, 20):
            self.assertEqual(self.arm(sdot ^ (1 << bit)), ["neon", "portable"])
        self.assertEqual(self.arm(2), ["neon", "portable"])
        self.assertEqual(self.arm(0), ["portable"])

    def test_linux_sdot_target(self):
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(build.subprocess, "check_output", return_value="g++ (GCC) 12.3.1"),
        ):
            flags = build.compiler("sdot")[0]
            self.assertIn("-march=armv8.2-a+dotprod", flags)
            self.assertIn("-mtune=native", flags)
            self.assertIn("-march=armv8-a", build.compiler("neon")[0])

    def test_arm_cpuinfo_fallback(self):
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(cpu.platform, "machine", return_value="aarch64"),
            patch.object(cpu.ctypes, "CDLL", return_value=object()),
            patch.object(Path, "read_text") as data,
        ):
            data.return_value = "Features : asimd crc32 atomics asimdrdm asimddp\n"
            self.assertEqual(cpu.profiles(), ["sdot", "neon", "portable"])
            data.return_value += "Features : asimd crc32 asimdrdm asimddp\n"
            self.assertEqual(cpu.profiles(), ["neon", "portable"])

    def test_common_flags(self):
        with (
            patch.object(sys, "platform", "linux"),
            patch.object(cpu.platform, "machine", return_value="x86_64"),
            patch.object(Path, "read_text") as data,
        ):
            data.return_value = "flags : avx avx2 fma\nflags : avx fma\n"
            self.assertEqual(cpu.profiles(), ["portable"])
            data.return_value = "flags : fma avx2 avx\n"
            self.assertEqual(cpu.profiles(), ["avx2", "portable"])
            data.side_effect = FileNotFoundError
            self.assertEqual(cpu.profiles(), ["portable"])

    def test_incompatible_override(self):
        with (
            patch.object(build, "profiles", return_value=["portable"]),
            patch.object(sys, "argv", ["build", "--kernel", "avx2"]),
            patch("sys.stderr"),
            patch("sys.stdout"),
        ):
            with self.assertRaises(SystemExit):
                build.main()


class Installer(unittest.TestCase):
    def setUp(self):
        self.addCleanup(os.chdir, os.getcwd())
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.state = self.dir / "native.json"
        self.calls = []
        self.bad = set()
        self.revision = "1"
        for p in (
            patch.object(build, "BUILD", self.dir),
            patch.object(build, "META", self.state),
            patch.object(build, "profiles", return_value=["sdot", "neon", "portable"]),
            patch.object(build, "compiler", side_effect=lambda k: ([k], [], k)),
            patch.object(build, "sources", side_effect=lambda name: self.revision),
            patch.object(build, "verified", side_effect=lambda k, abi, files: k not in self.bad),
            patch.object(build.subprocess, "run", side_effect=self.compile),
            patch.dict("os.environ", {"Q4_KERNEL": "auto"}),
        ):
            p.start()
            self.addCleanup(p.stop)

    def compile(self, cmd, **kw):
        self.calls.append(cmd[0])
        Path(cmd[-1]).write_bytes(str(cmd[:-2]).encode())

    def invoke(self, *args):
        with patch.object(sys, "argv", ["build", *args]), patch("sys.stdout"), patch("sys.stderr"):
            build.main()

    def test_cache_and_repair(self):
        self.invoke()
        self.invoke()
        self.invoke("--check")
        self.assertEqual(len(self.calls), 2)
        (self.dir / "forward.so").write_bytes(b"broken")
        with self.assertRaises(SystemExit):
            self.invoke("--check")
        self.invoke()
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(
            json.loads(self.state.read_text())["forward"]["sha256"],
            hashlib.sha256((self.dir / "forward.so").read_bytes()).hexdigest(),
        )
        self.revision = "2"
        self.invoke()
        self.invoke("--force")
        self.assertEqual(len(self.calls), 7)

    def test_read_only_reuse(self):
        self.invoke()
        with patch.object(Path, "mkdir", side_effect=PermissionError):
            self.invoke("--check")
            self.invoke("--ensure")

    def test_lost_isa(self):
        self.invoke()
        with patch.object(build, "profiles", return_value=["neon", "portable"]):
            self.invoke("--ensure")
            self.assertEqual(json.loads(self.state.read_text())["kernel"], "neon")

    def test_upgrade_retries_automatic_fallback_only(self):
        self.bad.add("sdot")
        self.invoke()
        self.bad.clear()
        self.invoke("--ensure")
        self.assertEqual(json.loads(self.state.read_text())["kernel"], "neon")
        self.revision = "2"
        self.invoke("--ensure")
        self.assertEqual(json.loads(self.state.read_text())["kernel"], "sdot")
        self.invoke("--kernel", "neon")
        self.revision = "3"
        self.invoke("--ensure")
        self.assertEqual(json.loads(self.state.read_text())["kernel"], "neon")

    def test_downgrade_and_failed_build(self):
        self.invoke()
        self.bad.add("sdot")
        self.invoke()
        self.assertEqual(json.loads(self.state.read_text())["kernel"], "neon")
        self.invoke()
        self.assertEqual(len(self.calls), 6)
        saved = self.state.read_bytes()
        self.bad.update(["neon", "portable"])
        with self.assertRaises(SystemExit):
            self.invoke()
        self.assertEqual(self.state.read_bytes(), saved)
        self.assertTrue((self.dir / "forward.so").read_bytes().startswith(b"['neon'"))


if __name__ == "__main__":
    unittest.main()
