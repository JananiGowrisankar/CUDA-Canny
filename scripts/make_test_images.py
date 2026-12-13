#!/usr/bin/env python3
"""Generates deterministic PGM/PPM test images at several sizes."""

import argparse
import pathlib

import numpy as np
from PIL import Image

SIZES = [(256, 256), (512, 512), (1024, 1024), (1920, 1080), (3840, 2160),
         (4096, 4096)]


def shapes(width, height, rng):
    """Random discs and rectangles on a gradient, plus sensor-like noise."""
    yy, xx = np.mgrid[0:height, 0:width]
    image = (40 + 60 * xx / width).astype(np.float32)
    short = min(width, height)
    for i in range(40):
        cx, cy = rng.integers(0, width), rng.integers(0, height)
        r = int(rng.integers(short // 40, short // 8))
        value = float(rng.integers(0, 256))
        if i % 2:
            image[(xx - cx) ** 2 + (yy - cy) ** 2 < r * r] = value
        else:
            image[(np.abs(xx - cx) < r) & (np.abs(yy - cy) < r // 2)] = value
    image += rng.normal(0, 4, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def spiral(side):
    """One long edge: the worst case for iterative hysteresis."""
    yy, xx = np.mgrid[0:side, 0:side] - side / 2
    radius = np.hypot(xx, yy)
    phase = (radius / 40.0 - np.arctan2(yy, xx) / (2 * np.pi)) % 1.0
    # Faint almost everywhere (weak), bright in one patch (strong seed).
    contrast = np.where((np.abs(xx) < 30) & (yy > 0), 120, 35)
    return (80 + contrast * (phase < 0.5)).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data", type=pathlib.Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)
    for width, height in SIZES:
        gray = shapes(width, height, rng)
        Image.fromarray(gray).save(args.out / f"shapes_{width}x{height}.pgm")
    color = np.dstack([shapes(640, 480, rng) for _ in range(3)])
    Image.fromarray(color).save(args.out / "color_640x480.ppm")
    Image.fromarray(spiral(1024)).save(args.out / "spiral_1024x1024.pgm")
    print(f"Wrote {len(SIZES) + 2} images to {args.out}/")


if __name__ == "__main__":
    main()
