# RiT-MTP contributions. Copyright (c) 2026 BaireDon (yunjingyu)
# https://github.com/yunjingyu/RiT-MTP
# SPDX-License-Identifier: MIT
"""Recalculate the published decode metrics with Python's standard library."""
import csv
from bisect import bisect_right
from math import floor, isclose
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1] / "benchmarks"


def rows(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check(run, expected):
    lines = (root / "timings" / (run + ".timeline")).read_text().splitlines()
    requests = [r for r in rows("requests.csv") if r["run"] == run]
    if len(lines) != 5 or len(requests) != 5:
        raise ValueError(run)
    rates, first = [], []
    tokens = accepted = proposed = time_ms = 0
    for i, (line, request) in enumerate(zip(lines, requests)):
        data = list(map(float, line.split()))
        count, elapsed, hits, drafts = data[1], data[3], data[4], data[5]
        stamps = data[7:]
        fields = ("input_tokens", "output_tokens", "prompt_ms", "decode_ms",
                  "accepted", "proposed", "reused_tokens")
        if data[:7] != [float(request[k]) for k in fields]:
            raise ValueError((run, i, "request totals"))
        if len(stamps) != count or sorted(stamps) != stamps:
            raise ValueError((run, i, "timestamps"))
        if i >= 3:
            continue
        tokens += int(count)
        accepted += int(hits)
        proposed += int(drafts)
        time_ms += elapsed
        first.append(stamps[0] * 1000)
        ts = [x - stamps[0] for x in stamps]
        for step in range(30, floor(ts[-1] * 10) + 1):
            t = step / 10
            rates.append((bisect_right(ts, t) - bisect_right(ts, t - 3)) / 3)
    values = [tokens, tokens * 1000 / time_ms, max(rates), median(first),
              accepted, proposed, 100 * accepted / proposed]
    for actual, field in zip(values, expected):
        if not isclose(actual, float(field), abs_tol=0.0001):
            raise ValueError((run, actual, field))
    print(f"{run:>2}  {tokens} tokens  {values[1]:.2f} tok/s  "
          f"peak {values[2]:.2f}  TTFT {values[3]:.2f} ms  {values[-1]:.2f}% accepted")


for record in rows("comparison.csv"):
    check(record["setup"], [record[k] for k in (
        "tokens", "decode_tps", "peak3s_tps", "ttft_ms", "accepted", "proposed", "accept_pct")])
for record in rows("stock-3090-repeats.csv"):
    check("C" + record["run"], [record[k] for k in (
        "total", "avg", "peak", "ttft", "accepted", "offered", "accept_pct")])
