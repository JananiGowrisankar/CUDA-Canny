#!/usr/bin/env python3
"""Converts images between formats.

  to-pnm: any image (jpg, png, tiff, ...) -> PGM/PPM for the canny program.
  to-png: PGM/PPM -> PNG, so results display on GitHub.
"""

import argparse
import pathlib

from PIL import Image

INPUTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("direction", choices=["to-pnm", "to-png"])
    parser.add_argument("source", type=pathlib.Path)
    parser.add_argument("destination", type=pathlib.Path)
    args = parser.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    wanted = INPUTS if args.direction == "to-pnm" else {".pgm", ".ppm"}
    count = 0
    for path in sorted(args.source.iterdir()):
        if path.suffix.lower() not in wanted:
            continue
        image = Image.open(path)
        if args.direction == "to-png":
            image.save(args.destination / f"{path.stem}.png")
        elif image.mode in ("1", "L", "I;16"):
            image.convert("L").save(args.destination / f"{path.stem}.pgm")
        else:
            image.convert("RGB").save(args.destination / f"{path.stem}.ppm")
        count += 1
    print(f"Converted {count} images into {args.destination}/")


if __name__ == "__main__":
    main()
