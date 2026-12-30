"""Development-only endpoint probes. Input length includes the chat template."""

import argparse
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, build_opener, ProxyHandler

opener = build_opener(ProxyHandler({}))


class Client:
    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"

    def get(self, path, payload=None):
        req = Request(
            self.url + path,
            None if payload is None else json.dumps(payload).encode(),
            {"Content-Type": "application/json"},
        )
        with opener.open(req, timeout=3600) as f:
            return json.load(f)

    def prompt(self, length, seed=0):
        lines = [
            f"实验 {seed}，请写出分析过程，评价周内气温降水的变化，解释数据的局限，并给出后续观测建议。"
        ]
        for j in range(length // 12 + 8):
            lines.append(
                f"观测点 {j} 日均气温 {10 + (31 * j + seed) % 21} 摄氏度，降水 {(7 * j + seed) % 19} 毫米。"
            )
        messages = [dict(role="user", content="\n".join(lines))]
        ids = self.get("/tokenize", dict(messages=messages))["tokens"]
        if len(ids) < length or length <= 8:
            raise ValueError("length")
        return ids[: length - 7] + ids[-7:]

    def run(self, ids, count, case):
        data = json.dumps(
            dict(
                prompt=ids,
                temperature=0,
                ignore_eos=True,
                stream=True,
                max_tokens=count,
                stream_options=dict(include_usage=True),
            )
        ).encode()
        req = Request(self.url + "/v1/completions", data, {"Content-Type": "application/json"})
        times, tokens, text = [], [], []
        t0 = time.perf_counter()
        first = None
        usage = done = None
        with opener.open(req, timeout=3600) as f:
            for line in f:
                if not line.startswith(b"data: "):
                    continue
                item = line[6:].strip()
                if item == b"[DONE]":
                    done = True
                    break
                now = time.perf_counter() - t0
                ev = json.loads(item)
                if ev.get("usage"):
                    usage = ev["usage"]
                    continue
                obj = ev["choices"][0]
                tokens.append(obj["token_id"])
                text.append(obj["text"])
                times.append(now)
                if first is None and text[-1].strip():
                    first = now
        assert done and len(tokens) == count and usage["prompt_tokens"] == len(ids)
        assert usage["completion_tokens"] == count
        h = self.get("/health")
        report = dict(
            case=case,
            input=len(ids),
            output=count,
            first_id_ms=round(times[0] * 1000, 3),
            ttft_ms=round(first * 1000, 3) if first is not None else None,
            has_text=first is not None,
            tpot_ms=round((times[-1] - times[0]) * 1000 / max(count - 1, 1), 3),
            p95_ms=round(
                sorted([(b - a) * 1000 for a, b in zip(times, times[1:])] or [0])[
                    int(0.95 * max(count - 2, 0))
                ],
                3,
            ),
            ids_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
            build=h["build"][:12],
            epoch=h["epoch"],
            cache=h["cache"],
        )
        print(json.dumps(report), flush=True)
        return tokens, "".join(text), report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=18329)
    p.add_argument("--input", type=int, default=2048)
    p.add_argument("--output", type=int, default=2048)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument(
        "--check-prefix", action="store_true", help="require full-hit TTFT below 10%% of initial miss TTFT"
    )
    p.add_argument("--path", type=Path)
    args = p.parse_args()
    client = Client(args.port)
    if args.check_prefix:
        if args.repeat < 2:
            p.error("--check-prefix requires --repeat 2 or more")
        cache = client.get("/health")["cache"]
        if not (cache["dram_budget"] or cache["ssd_budget"]):
            p.error("prefix caching is disabled, set --dram-mib or --ssd-mib on the server")
    ids = client.prompt(args.input, args.seed)
    first_tokens = None
    for i in range(args.repeat):
        tokens, text, result = client.run(ids, args.output, i)
        if args.path:
            args.path.mkdir(exist_ok=True, parents=True)
            (args.path / f"{i}.json").write_text(
                json.dumps(dict(result=result, ids=ids, tokens=tokens, text=text), ensure_ascii=False)
            )
        if i:
            assert tokens == first_tokens
        else:
            first_tokens = tokens
            first_ms = result["ttft_ms"]
        if args.check_prefix:
            if not result["has_text"]:
                raise SystemExit("no visible output for TTFT measurement")
            hits = result["cache"]["hit_tokens"]
            if not i and hits:
                raise SystemExit("initial request already has a cached prefix, change --seed")
            if i:
                if hits != len(ids):
                    raise SystemExit(f"only {hits}/{len(ids)} prompt tokens restored, check cache budgets")
                ratio = result["ttft_ms"] / first_ms
                print(json.dumps(dict(miss_ms=first_ms, hit_ms=result["ttft_ms"], hit_fraction=ratio)))
                if ratio >= 0.10:
                    raise SystemExit("full-hit TTFT must be below 10% of miss TTFT")
