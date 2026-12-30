"""Map only the BF16 text tensors from the original immutable checkpoint."""

import hashlib
import json
import math
import struct
from pathlib import Path


def manifest(root: Path):
    config = (root / "config.json").read_bytes()
    spec = json.loads(config)["text_config"]
    expected = dict(
        num_hidden_layers=40,
        hidden_size=2048,
        num_experts=256,
        num_experts_per_tok=8,
        vocab_size=248320,
        hc_count=4,
        linear_num_value_heads=32,
        head_dim=256,
        indexer_budget=2048,
        ple_layer_ids=[2],
        moe_intermediate_size=512,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
    )
    expected["layer_types"] *= 10
    if any(spec[k] != v for k, v in expected.items()):
        raise ValueError("expected Qwen4-35B-A3B")
    data = (root / "model.safetensors.index.json").read_bytes()
    digest = hashlib.sha256(config + data)
    index = json.loads(data)["weight_map"]
    seen = set()
    rows = []
    for name in sorted(set(index.values())):
        path = root / name
        if path.name != name:
            raise ValueError(name)
        st = path.stat()
        with path.open("rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            if length > 100_000_000:
                raise ValueError("bad header")
            header = f.read(length)
        digest.update(header)
        digest.update(f"{st.st_size}:{st.st_mtime_ns}:{st.st_ctime_ns}:{st.st_ino}".encode())
        for key, desc in json.loads(header).items():
            if not key.startswith(("model.language_model.", "mtp.")) and key != "lm_head.weight":
                continue
            if key in seen or index[key] != name:
                raise ValueError(key)
            seen.add(key)
            lo, hi = desc["data_offsets"]
            size = {"BF16": 2, "I64": 8}[desc["dtype"]]
            if not (0 <= lo < hi <= st.st_size - 8 - length and hi - lo == math.prod(desc["shape"]) * size):
                raise ValueError(key)
            rows.append(f"{name} {lo + 8 + length} {hi - lo} {key.removeprefix('model.language_model.')}")
    return "\n".join(rows).encode(), digest.hexdigest()
