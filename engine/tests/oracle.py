"""Small independent NumPy forward for the unquantized CPU path (short sequences)."""

import argparse
import ctypes
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Engine


class Source:
    def __init__(self, directory):
        self.entries = {}
        for path in Path(directory).glob("*.safetensors"):
            with path.open("rb") as f:
                n = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(n))
            mapping = np.memmap(path, mode="r", dtype="u1")
            for key, v in header.items():
                if key.startswith("model.language_model.") or key == "lm_head.weight":
                    self.entries[key.removeprefix("model.language_model.")] = np.ndarray(
                        buffer=mapping,
                        offset=n + 8 + v["data_offsets"][0],
                        dtype="<i8" if v["dtype"] == "I64" else "<u2",
                        shape=tuple(v["shape"]),
                    )

    def read(self, key, ix=None):
        x = self.entries[key]
        if ix is not None:
            x = x[ix]
        if x.dtype == np.int64:
            return x
        return (x.astype(np.uint32) << 16).view(np.float32)


def norm(x, w):
    return x / np.sqrt((x * x).mean(axis=-1, keepdims=True) + 1.0e-6) * (1 + w)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -80, 80)))


def softmax(x):
    z = np.exp(x - x.max(axis=-1, keepdims=True))
    return z / z.sum(axis=-1, keepdims=True)


def conv(x, w, dilation=1):
    padded = np.pad(x, ((3 * dilation, 0), (0, 0)))
    y = sum(padded[i * dilation : i * dilation + len(x)] * w[:, 0, i] for i in range(4))
    return y * sigmoid(y)


def ple(x, ids, read):
    p = "layers.1.ple."
    t = p + "ple_embedding."
    mult = read(t + "layer_multipliers")
    size, offset = read(t + "ngram_heads_vocab_sizes"), read(t + "ngram_heads_offsets")
    rows = []
    for i, token in enumerate(ids):
        prev = ids[i - 1] if i else 248044
        old = ids[i - 2] if i >= 2 and prev != 248044 else 248044
        bi = token * mult[0] ^ prev * mult[1]
        tri = bi ^ old * mult[2]
        indexes = np.repeat([bi, tri], 8) % size + offset
        data = []
        for pos in indexes:
            shard, row = divmod(pos, 1250028)
            data.append(read(t + f"ngram_embedding.shard_{shard}.weight", row))
        rows.append(np.concatenate(data))
    features = np.stack(rows)
    q = norm(x, read(p + "norm_query.weight").reshape(4, -1))
    k = norm(
        (features @ read(p + "key_proj.weight").T).reshape(x.shape),
        read(p + "norm_key.weight").reshape(4, -1),
    )
    raw = (q * k).sum(axis=2, keepdims=True) / np.float32(2048**0.5)
    gate = sigmoid(np.sign(raw) * np.sqrt(np.maximum(np.abs(raw), 1e-6)))
    v = gate * (features @ read(p + "value_proj.weight").T)[:, None, :]
    z = norm(v, read(p + "norm_conv.weight").reshape(4, -1))
    return x + v + conv(z.reshape(len(x), -1), read(p + "conv1d.weight"), 3).reshape(x.shape)


def gdn(x, p, read):
    def proj(key):
        return x @ read(p + "in_proj_" + key + ".weight").T

    qkv = conv(proj("qkv"), read(p + "conv1d.weight"))
    q, k, v = np.split(qkv.reshape(len(x), 64, 128), [16, 32], axis=1)

    def unit(v):
        return np.repeat(v / np.sqrt((v * v).sum(axis=-1, keepdims=True) + 1e-6), 2, axis=1)

    q, k = unit(q) / np.float32(128**0.5), unit(k)
    d = np.exp(-np.exp(read(p + "A_log")) * np.logaddexp(0, proj("a") + read(p + "dt_bias")))
    beta = sigmoid(proj("b"))
    s = np.zeros((32, 128, 128), np.float32)
    y = []
    for i in range(len(x)):
        s *= d[i, :, None, None]
        diff = v[i] - np.einsum("hvk,hk->hv", s, k[i])
        s += beta[i, :, None, None] * diff[:, :, None] * k[i, :, None, :]
        y.append(np.einsum("hvk,hk->hv", s, q[i]))
    y = np.stack(y)
    gated = y / np.sqrt((y * y).mean(axis=-1, keepdims=True) + 1e-6) * read(p + "norm.weight")
    return (gated.reshape(len(x), 4096) * sigmoid(proj("z"))) @ read(p + "out_proj.weight").T


def full(x, p, read):
    angle = np.arange(len(x))[:, None, None] / (1e7 ** (np.arange(32) / 32))

    def rope(a):
        lo, hi = a[:, :, :32].copy(), a[:, :, 32:64].copy()
        a[:, :, :32] = lo * np.cos(angle) - hi * np.sin(angle)
        a[:, :, 32:64] = hi * np.cos(angle) + lo * np.sin(angle)
        return a

    q, g = np.split((x @ read(p + "q_proj.weight").T).reshape(len(x), 16, 512), 2, axis=2)
    k = (x @ read(p + "k_proj.weight").T).reshape(len(x), 2, 256)
    v = (x @ read(p + "v_proj.weight").T).reshape(len(x), 2, 256)
    q = rope(norm(q, read(p + "q_norm.weight")))
    k = rope(norm(k, read(p + "k_norm.weight")))
    score = np.einsum("thd,shd->hts", q, np.repeat(k, 8, axis=1)) / 16
    score[:, np.triu_indices(len(x), 1)[0], np.triu_indices(len(x), 1)[1]] = -np.inf
    result = np.einsum("hts,shd->thd", softmax(score), np.repeat(v, 8, axis=1))
    return (result * sigmoid(g)).reshape(len(x), 4096) @ read(p + "o_proj.weight").T


def moe(x, p, read):
    def ff(inp, a, b, c):
        u = inp @ a.T
        return (u * sigmoid(u) * (inp @ b.T)) @ c.T

    share = p + "shared_expert."
    y = ff(x, *(read(share + k + "_proj.weight") for k in ("gate", "up", "down")))
    y *= sigmoid(x @ read(p + "shared_expert_gate.weight").T)
    logits = x @ read(p + "gate.weight").T
    for i in range(len(x)):
        top = np.argsort(-logits[i])[:8]
        for e, r in zip(top, softmax(logits[i, top])):
            gu = read(p + "experts.gate_up_proj", e)
            y[i] += r * ff(x[i], *np.split(gu, 2), read(p + "experts.down_proj", e))
    return y


def reference(root, ids):
    src = Source(root)
    read = src.read

    def mixer(x, p, last=False):
        z = norm(x, read(p + "hc_norm.weight").reshape(4, 2048)).reshape(len(x), -1)
        a = z @ read(p + "input_mix_weight_down.weight").T / 4
        gate = sigmoid((a * sigmoid(a)) @ read(p + "input_mix_weight_up.weight").T)
        m = (z * gate).reshape(x.shape).mean(axis=1)
        inj = None if last else 2 * sigmoid(z @ read(p + "block_inject_weight.weight").T / 4)
        return m, inj

    x = np.repeat(read("embed_tokens.weight", ids)[:, None, :], 4, axis=1)
    for i in range(40):
        p = f"layers.{i}."
        if i == 1:
            x = ple(x, ids, read)
        m, r = mixer(x, p + "attn_hyper_connection.")
        a = full(m, p + "self_attn.", read) if i % 4 == 3 else gdn(m, p + "linear_attn.", read)
        x += r[:, :, None] * a[:, None, :]
        m, r = mixer(x, p + "mlp_hyper_connection.")
        x += r[:, :, None] * moe(m, p + "mlp.", read)[:, None, :]
    m, _ = mixer(x[-1:], "hyper_connection_mixer.", True)
    return np.concatenate(
        [read("lm_head.weight", slice(i, i + 8192)) @ m[0] for i in range(0, 248320, 8192)]
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ids", default="248045,846,198,3710")
    ap.add_argument("--threads", type=int, default=84)
    args = ap.parse_args()
    ids = list(map(int, args.ids.split(",")))
    assert 0 < len(ids) <= 16
    out = reference(args.model, ids)
    e = Engine(args.model, threads=args.threads, chunk=256, capacity=2048, bits=16, dense=16)
    e.switch(e.stage())
    y = e.run(ids)
    logits = np.ctypeslib.as_array((ctypes.c_float * 248320).from_address(e.logits))
    x, z = out.astype(np.float64), logits.astype(np.float64)
    print(
        json.dumps(
            dict(
                reference=int(out.argmax()),
                actual=y,
                max_error=float(np.abs(out - logits).max()),
                rmse=float(np.sqrt(np.mean((out - logits) ** 2))),
                cosine=float(np.dot(x, z) / np.linalg.norm(x) / np.linalg.norm(z)),
            )
        )
    )
    assert np.isfinite(logits).all() and y == out.argmax()
    np.testing.assert_allclose(out, logits, rtol=0.0, atol=0.005)
    e.close()
