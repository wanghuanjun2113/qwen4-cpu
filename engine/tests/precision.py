"""Teacher-forced development diagnostic without benchmark or verifier inputs."""

import argparse
import ctypes as C
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from runtime import Engine
from tokens import Tokens

PROMPTS = [
    "用简洁中文说明潮汐产生的原因，并解释为什么会看到两次涨潮。",
    "小店有120本书，进货25本，然后按现有库存的20%卖出。还剩多少本？写出算式和答案。",
    "请将以下文字翻译成英文，直接给出译文。『暴雨过去，河水渐渐恢复了往日的平静。』",
    "Implement a Python function flatten(tree) that returns an ordered list of leaves for nested lists.",
    "What makes the sky blue? Give a concise explanation for a middle school student.",
    "根据数据描述变化，禁止虚构。第一天 13 摄氏度，第二天 18，第三天 15，第四天 20。概括趋势，并算出平均气温。",
    "李雷有三个哥哥和两个妹妹，他的最小的妹妹有几个哥哥？请解释。",
    "把以下三个数按升序排列，只输出一个 JSON 数组：0.03、0.1、0.009。",
]


def normalize(x):
    y = x.astype(np.float64) - x.max()
    return y - np.log(np.exp(y).sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--threads", type=int, default=84)
    p.add_argument("--bits", type=int, required=True)
    p.add_argument("--hc", type=int)
    p.add_argument("--dense", type=int, required=True)
    p.add_argument("--limit", type=int, default=48)
    a = p.parse_args()
    a.output.mkdir(exist_ok=False, parents=True)
    tok = Tokens(a.model)
    e = Engine(
        a.model,
        threads=a.threads,
        bits=a.bits,
        dense=a.dense,
        hc=a.hc,
        capacity=4096,
        chunk=512,
        touch=True,
    )
    e.switch(e.stage())
    scores = np.ctypeslib.as_array((C.c_float * 248320).from_address(e.logits))
    summary = []
    t0 = time.monotonic()
    for j, prompt in enumerate(PROMPTS):
        ids = tok.prompt([{"role": "user", "content": prompt}])
        targets, generated, kl, chosen = [], [], [], []
        if a.reference:
            ref = np.load(a.reference / f"{j}.npy", mmap_mode="r")
            length = len(ref)
            assert json.loads((a.reference / f"{j}.json").read_text())["prompt_ids"] == ids
        else:
            length = a.limit
            if a.bits != 16 or a.dense != 16:
                raise ValueError("reference must be unquantized")
        log = []
        for i in range(length):
            y = e.run([targets[-1]], len(ids) + i - 1, decode=True) if i else e.run(ids)
            if not np.isfinite(scores).all():
                raise FloatingPointError("non-finite logits")
            if a.reference:
                p0 = normalize(ref[i])
                p1 = normalize(scores)
                kl.append(float(np.sum(np.exp(p0) * (p0 - p1))))
                target = int(np.argmax(p0))
                chosen.append(float(p0[target] - p1[target]))
            else:
                log.append(scores.copy())
                target = y
            targets.append(target)
            generated.append(y)
            if target in tok.eos:
                break
        if not a.reference:
            np.save(a.output / f"{j}.npy", np.stack(log))
        row = dict(
            index=j,
            prompt_ids=ids,
            targets=targets,
            predictions=generated,
            kl=kl,
            matches=sum(a == b for a, b in zip(generated, targets)),
            sum_kl=sum(kl),
            tokens=len(targets),
            reference_text=tok.enc.decode(targets),
            delta_logprob=chosen,
        )
        (a.output / f"{j}.json").write_text(json.dumps(row, ensure_ascii=False))
        print(
            j,
            row["matches"],
            len(targets),
            round(sum(kl) / len(targets), 4),
            row["reference_text"][:45],
            flush=True,
        )
        summary.append(row)
    total = sum(r["tokens"] for r in summary)
    aggregate = dict(
        build=e.active[0],
        bits=a.bits,
        dense=a.dense,
        hc=a.hc,
        tokens=total,
        matches=sum(r["matches"] for r in summary),
        mean_kl=sum(x["sum_kl"] for x in summary) / total,
        p95_kl=float(np.percentile([v for r in summary for v in r["kl"]], 95)) if a.reference else 0,
        elapsed=time.monotonic() - t0,
    )
    print(aggregate, flush=True)
    (a.output / "summary.json").write_text(json.dumps(aggregate))
    e.close()


if __name__ == "__main__":
    main()
