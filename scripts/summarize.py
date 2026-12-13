#!/usr/bin/env python3
"""Turns the two timing CSVs into a Markdown table (results/summary.md)."""

import csv
import pathlib


def load(path):
    with open(path, newline="") as handle:
        return {(r["image"], r["backend"]): r for r in csv.DictReader(handle)}


def main():
    results = pathlib.Path("results")
    tiled = load(results / "timings_tiled.csv")
    sweep = load(results / "timings_sweep.csv")
    lines = [
        "| Image | CPU ms | GPU sweep ms (passes) | GPU tiled ms (passes) "
        "| Speedup (tiled) | Mismatched pixels |",
        "|---|---|---|---|---|---|",
    ]
    for (image, backend), cpu in tiled.items():
        if backend != "cpu":
            continue
        fast = tiled[(image, "gpu_tiled")]
        slow = sweep[(image, "gpu_sweep")]
        speedup = float(cpu["total_ms"]) / float(fast["total_ms"])
        lines.append(
            f"| {image} | {float(cpu['total_ms']):.2f} "
            f"| {float(slow['total_ms']):.2f} ({slow['hysteresis_passes']}) "
            f"| {float(fast['total_ms']):.2f} ({fast['hysteresis_passes']}) "
            f"| {speedup:.1f}x | {fast['mismatched_pixels']} |")
    text = "\n".join(lines) + "\n"
    (results / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
