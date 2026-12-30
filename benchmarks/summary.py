"""Recompute request-level metrics from the published measurements."""
import csv
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare_sdot(fixed):
    rows = read("sdot.csv")
    windows = ("A1", "B1", "B2", "A2")
    assert [r["window"] for r in rows] == [w for w in windows for _ in fixed]
    for r, ref in zip(rows, fixed * len(windows)):
        assert all(r[k] == ref[k] for k in ("index", "tag", "input_tokens", "output_tokens", "finish"))
    print("\n2048+2048, no prefix hits, A = CPU83, B = updated SDOT")
    print("metric              A1         B1         B2         A2          A          B      B/A-1")
    for key in ("ttft_ms", "tpot_ms", "e2e_ms", "ms_through_eos"):
        values = [mean(float(r[key]) for r in rows if r["window"] == w) for w in windows]
        a1, b1, b2, a2 = values
        a, b = mean([a1, a2]), mean([b1, b2])
        print(f"{key:15} " + " ".join(f"{v:10.3f}" for v in [*values, a, b]) + f" {b / a - 1:+9.2%}")
    for side in ("A", "B"):
        batch = [r for r in rows if r["window"].startswith(side)]
        fast = sum(float(r["tpot_ms"]) <= 10 for r in batch)
        match = sum(r["equal_A1"] == "True" for r in batch)
        print(f"{side}  TPOT<=10 ms {fast}/{len(batch)}  recorded matches to A1 {match}/{len(batch)}")


def main():
    rows = read("requests.csv")
    fixed = [r for r in rows if r["mode"] == "fixed"]
    natural = [r for r in rows if r["mode"] == "natural"]
    first = {}
    for row in fixed:
        first.setdefault(row["tag"], row)
    assert len(fixed) == 15 and len(first) == len(natural) == 9
    assert all(int(r["input_tokens"]) == 2048 for r in rows)
    assert all(int(r["output_tokens"]) == 2048 for r in fixed)
    groups = {
        "repeated": [r for r in fixed if int(r["source"]) < 3],
        "generalization": [r for r in fixed if int(r["source"]) >= 3],
        "fixed": fixed,
        "nine_fixed_first": list(first.values()),
        "natural": natural,
    }
    print("window                n    TTFT/ms   TPOT/ms  TPOT<=10   both")
    for expected in read("windows.csv"):
        name = expected["window"]
        requests = groups[name]
        ttft = [float(r["ttft_ms"]) for r in requests]
        tpot = [float(r["tpot_ms"]) for r in requests]
        fast = sum(t <= 10 for t in tpot)
        both = sum(a <= 1000 and b <= 10 for a, b in zip(ttft, tpot))
        assert len(requests) == int(expected["requests"])
        assert abs(mean(ttft) - float(expected["ttft_ms"])) < 1e-6
        assert abs(mean(tpot) - float(expected["tpot_ms"])) < 1e-6
        assert fast == int(expected["tpot_met"]) and both == int(expected["both_met"])
        print(f"{name:20} {len(requests):2} {mean(ttft):10.2f} {mean(tpot):9.3f} {fast:9} {both:6}")
    for result in read("accuracy.csv"):
        baseline, candidate = int(result["bf16"]), int(result["cpu83"])
        assert candidate - baseline == int(result["gain"]) - int(result["loss"])
        n = int(result["questions"])
        print(f"{result['benchmark']}  BF16 {baseline/n:.2%}  CPU83 {candidate/n:.2%}")
    compare_sdot(fixed)


if __name__ == "__main__":
    main()
