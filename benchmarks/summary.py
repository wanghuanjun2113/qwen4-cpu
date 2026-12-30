"""Recompute request-level metrics from the published measurements."""
import csv
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parent / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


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


if __name__ == "__main__":
    main()
