"""Build and validate a compatible resident/forward pair or a single hot-update library."""

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

from cpu import profiles

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
META = BUILD / "native.json"
LIBS = ("resident", "forward")
ISA = {
    "sdot": ["-march=armv8-a+dotprod"],
    "neon": ["-march=armv8-a"],
    "avx2": ["-mavx2", "-mfma"],
    "portable": [],
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint(files):
    return hashlib.sha256(json.dumps([(str(p.name), sha(p)) for p in files]).encode()).hexdigest()


def sources(name):
    headers = ["state.hpp", "simd.hpp", "portable.hpp"]
    headers += (
        ["grid.hpp"]
        if name == "resident"
        else ["activation.hpp", "sdot.hpp", "decode.hpp", "verify.hpp", "kernels.hpp", "attention.hpp"]
    )
    return fingerprint(
        [ROOT / f"{name}.cpp", Path(__file__), ROOT / "cpu.py", *(ROOT / h for h in headers)]
    )


def compiler(kernel):
    darwin = sys.platform == "darwin"
    cxx = os.getenv("CXX") or ("clang++" if darwin or not shutil.which("g++") else "g++")
    version = subprocess.check_output([cxx, "--version"], text=True).splitlines()[0]
    clang = "clang" in version.lower()
    isa = ISA[kernel]
    if kernel == "sdot" and not darwin:
        # GCC 12's arm_neon.h defines vdotq_* with this exact target.
        isa = ["-march=armv8.2-a+dotprod"]
        if not clang:
            isa.append("-mtune=native")  # Local scheduling without -mcpu=native's extra ISA.
    opts = [
        "-std=c++17",
        "-O3",
        "-pipe",
        "-fno-math-errno",
        "-ffp-contract=off",
        "-fno-strict-aliasing",
        "-fPIC",
        "-fvisibility=hidden",
        "-Wall",
        "-Wextra",
        "-Werror=return-type",
        f"-DQ4_{kernel.upper()}",
        f'-DQ4_KERNEL="{kernel}"',
        *isa,
    ]
    if kernel == "portable":
        opts.append(
            "-march=armv8-a" if platform.machine().lower() in ("arm64", "aarch64") else "-march=x86-64"
        )
    link = []
    if darwin and clang:
        default = "/opt/homebrew/opt/libomp" if platform.machine() == "arm64" else "/usr/local/opt/libomp"
        omp = Path(os.getenv("LIBOMP_PREFIX", default))
        opts += ["-Xpreprocessor", "-fopenmp", f"-I{omp}/include"]
        link += [f"-L{omp}/lib", f"-Wl,-rpath,{omp}/lib", "-lomp"]
    else:
        opts += ["-fopenmp"]
    if clang:
        opts += ["-Wno-unknown-pragmas", "-Wno-unqualified-std-cast-call"]
    else:
        opts += ["-fno-gnu-unique"]
    shared = fingerprint([ROOT / "state.hpp", ROOT / "simd.hpp", ROOT / "portable.hpp"])
    abi = hashlib.sha256(
        str((shared, version, opts, sys.platform, platform.machine())).encode()
    ).hexdigest()
    return [cxx, *opts, f'-DABI="{abi}"'], link, abi


def probe(kernel, abi, paths):
    for name, path in paths.items():
        lib = ctypes.CDLL(str(path))
        for field, expected in (("abi", abi), ("kernel", kernel)):
            fn = getattr(lib, name + "_" + field)
            fn.restype = ctypes.c_char_p
            if fn() != expected.encode():
                raise RuntimeError(f"{name}: incompatible {field}")
        if name == "forward":
            vec = ctypes.c_int8 * 16
            if lib.kernel_probe(vec(*range(-8, 8)), vec(*([-128, 127, -3, 17] * 4))) != 1:
                raise RuntimeError("integer dot-product check failed")


def verified(kernel, abi, paths):
    # An illegal instruction or a missing shared runtime must not crash the installer.
    args = [sys.executable, "-B", __file__, "_probe", kernel, abi]
    args += [f"{k}={p}" for k, p in paths.items()]
    try:
        return subprocess.run(args, capture_output=True, timeout=30).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def current():
    try:
        data = json.loads(META.read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def reusable(name, meta):
    path = BUILD / (name + ".so")
    entry = meta.get(name)
    return (
        isinstance(entry, dict)
        and path.is_file()
        and entry.get("source") == sources(name)
        and sha(path) == entry.get("sha256")
    )


def reuse(args, options, target):
    meta = current()
    kernel = meta.get("kernel")
    if kernel not in options or meta.get("target") != target or not isinstance(meta.get("abi"), str):
        return False
    want = args.libraries or LIBS
    paths = {name: BUILD / (name + ".so") for name in want}
    if not all(reusable(name, meta) for name in want) or not verified(kernel, meta["abi"], paths):
        return False
    print(f"reuse {kernel}: {', '.join(want)}")
    return True


def build(args, kernel, target, tmp):
    meta = current()
    want = args.libraries or LIBS
    cmd, link, abi = compiler(kernel)
    if len(want) == 1:
        other = "resident" if want[0] == "forward" else "forward"
        if (BUILD / (other + ".so")).exists() and current().get("abi") != abi:
            raise RuntimeError("kernel or ABI changed; rebuild both libraries with ./install.sh --force")
    if meta.get("abi") != abi or meta.get("kernel") != kernel:
        meta = {}
    unchanged = (
        {} if args.force else {name: BUILD / (name + ".so") for name in want if reusable(name, meta)}
    )
    if len(unchanged) == len(want):
        # All hashes matched but the previous load / arithmetic probe failed.
        unchanged.clear()
    built = {}
    for name in want:
        if name in unchanged:
            print(f"reuse {kernel}: {name}")
            continue
        print(f"compile {name} ({kernel})", flush=True)
        path = tmp / (name + ".so")
        digest = sources(name)
        subprocess.run([*cmd, "-shared", name + ".cpp", *link, "-o", path], check=True)
        if digest != sources(name):
            raise RuntimeError("source changed during compilation")
        built[name] = path
        meta[name] = {"source": digest, "sha256": sha(path)}
    if not verified(kernel, abi, {**unchanged, **built}):
        raise RuntimeError(f"{kernel} library load or instruction probe failed")
    meta.update(target=target, kernel=kernel, abi=abi)
    for name, path in built.items():
        digest = meta[name]["sha256"]
        dest = BUILD / f"{name}-{digest[:20]}.so"
        if not dest.exists() or sha(dest) != digest:
            path.replace(dest)
        new_link = tmp / ("link-" + name)
        new_link.symlink_to(dest.name)
        new_link.replace(BUILD / (name + ".so"))
    info = tmp / "native.json"
    info.write_text(json.dumps(meta, indent=2) + "\n")
    info.replace(META)


def tests(kernel, tmp):
    cmd, link, _ = compiler(kernel)
    obj = tmp / "resident.o"
    subprocess.run([*cmd, "-c", "resident.cpp", "-o", obj], check=True)
    for name in (
        "dot",
        "activation",
        "grid",
        "checkpoint",
        "verify_kernel",
        "panel",
        "verify_state",
        "verify_routes",
        "sparse",
    ):
        extra = [obj] if name in ("verify_state", "verify_routes", "sparse") else []
        exe = tmp / name
        subprocess.run([*cmd, f"tests/{name}.cpp", *extra, *link, "-o", exe], check=True)
        subprocess.run([exe], check=True)
    for test in ["test_prefix.py", "test_build.py"]:
        subprocess.run([sys.executable, "-B", "tests/" + test], check=True)


def main():
    os.chdir(ROOT)
    if sys.argv[1:2] == ["_probe"]:
        probe(sys.argv[2], sys.argv[3], dict(s.split("=", 1) for s in sys.argv[4:]))
        return
    p = argparse.ArgumentParser()
    p.add_argument("--kernel", default=os.getenv("Q4_KERNEL", "auto"), choices=["auto", *ISA])
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--force", action="store_true")
    mode.add_argument("--test", action="store_true")
    mode.add_argument(
        "--ensure", action="store_true", help="preserve a compatible installed kernel on startup"
    )
    p.add_argument("libraries", nargs="*")
    args = p.parse_args()
    if len(set(args.libraries)) != len(args.libraries) or any(v not in LIBS for v in args.libraries):
        p.error("library must be resident or forward")
    options = profiles()
    print(f"{sys.platform}/{platform.machine()}: {' > '.join(options)}", flush=True)
    if args.kernel != "auto":
        if args.kernel not in options:
            p.error(f"{args.kernel} not supported by this CPU")
        options = [args.kernel]
    target = [sys.platform, platform.machine(), options[0]]
    old = current()
    previous = old.get("kernel")
    if (
        args.kernel == "auto"
        and previous in options
        and (args.ensure or args.libraries or args.test or args.check)
    ):
        # Keep explicit selections. A stale automatic fallback should retry the
        # preferred kernel on a full rebuild, e.g. after a compiler flag fix.
        if old.get("target") in [[*target[:2], x] for x in ISA] and not (
            args.ensure and not args.libraries and old["target"] == target
        ):
            target = old["target"]
            options = options[options.index(previous) :]
    if args.test:
        with tempfile.TemporaryDirectory() as work:
            tests(options[0], Path(work))
        return
    # The fast path also works with a read-only installation and no compiler.
    if not args.force and reuse(args, options, target):
        return
    if args.check:
        sys.exit("Native rebuild required. Run ./install.sh.")
    BUILD.mkdir(exist_ok=True)
    with (BUILD / ".lock").open("a") as lock, tempfile.TemporaryDirectory(dir=BUILD) as work:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not args.force and reuse(args, options, target):
            return
        for kernel in options:
            try:
                build(args, kernel, target, Path(work))
                return
            except (OSError, subprocess.SubprocessError, RuntimeError) as exc:
                print(f"{kernel}: {exc}", file=sys.stderr)
                if args.libraries or isinstance(exc, FileNotFoundError):
                    break
        hint = (
            "Xcode command line tools and brew install libomp"
            if sys.platform == "darwin"
            else "g++ 12+ and libgomp, or clang++ and libomp"
        )
        sys.exit(f"Native build unavailable. Check {hint}, then rerun ./install.sh.")


if __name__ == "__main__":
    main()
