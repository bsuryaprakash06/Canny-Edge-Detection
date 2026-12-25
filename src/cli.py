"""Command-line runner for standard and advanced Canny edge detection."""

import argparse
from pathlib import Path
from typing import Optional, Sequence

import cv2

from src.edges import (
    auto_canny,
    bilateral_canny,
    canny_standard,
    edge_density,
    load_image,
    multiscale_canny,
    otsu_canny,
)

MODES = ("standard", "auto", "otsu", "multiscale", "bilateral", "all")


def build_parser() -> argparse.ArgumentParser:
    """Create the argument parser for the Canny edge detection CLI."""
    parser = argparse.ArgumentParser(
        description="Run standard and advanced Canny edge detection pipelines."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("WhiteHouse.jpg"),
        help="Path to the input image (default: WhiteHouse.jpg).",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="all",
        help="Edge detection mode to run (default: all).",
    )
    parser.add_argument("--low", type=int, default=100, help="Low threshold for standard mode (default: 100).")
    parser.add_argument("--high", type=int, default=200, help="High threshold for standard mode (default: 200).")
    parser.add_argument("--l2", action="store_true", help="Use L2 gradient norm instead of L1 in standard/auto modes.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory where edge maps are written (default: output).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Execute selected Canny mode(s) and save resulting edge maps."""
    parser = build_parser()
    args = parser.parse_args(argv)

    image = load_image(args.input, grayscale=False)
    stem = args.input.stem
    args.output_dir.mkdir(parents=True, exist_ok=True)

    selected = MODES[:-1] if args.mode == "all" else (args.mode,)
    for mode in selected:
        if mode == "standard":
            out = canny_standard(image, low_threshold=args.low, high_threshold=args.high, l2_gradient=args.l2)
        elif mode == "auto":
            out, lo, hi = auto_canny(image, l2_gradient=args.l2)
            print(f"auto-canny thresholds: low={lo}, high={hi}")
        elif mode == "otsu":
            out, lo, hi = otsu_canny(image)
            print(f"otsu-canny thresholds: low={lo}, high={hi}")
        elif mode == "multiscale":
            out = multiscale_canny(image)
        elif mode == "bilateral":
            out = bilateral_canny(image)
        else:
            continue

        density = edge_density(out) * 100.0
        print(f"{mode}: edge_density={density:.2f}%")
        cv2.imwrite(str(args.output_dir / f"{stem}_{mode}.png"), out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
