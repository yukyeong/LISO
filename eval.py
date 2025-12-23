"""Batch image quality evaluation script.

This utility computes SSIM, MSE, and PSNR for corresponding images in two
folders. Images are paired by filename stem, and results can be exported to a
CSV file while aggregate statistics are printed to the console.
"""

import argparse
import csv
import pathlib
from typing import Dict, Iterable, List, Tuple

import numpy as np
from skimage import io
from liso.utils import calc_psnr, calc_ssim


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch compute SSIM, MSE, and PSNR between reference and evaluated images.",
    )
    parser.add_argument(
        "--ref",
        required=True,
        type=pathlib.Path,
        help="Directory containing reference/original images.",
    )
    parser.add_argument(
        "--pred",
        required=True,
        type=pathlib.Path,
        help="Directory containing images to evaluate.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=None,
        help="Optional path to save metrics as CSV (name,mse,ssim,psnr).",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".png", ".jpg", ".jpeg", ".bmp", ".tiff"],
        help="Image filename extensions (lowercase) to include during matching.",
    )
    return parser.parse_args()


def build_image_index(directory: pathlib.Path, exts: Iterable[str]) -> Dict[str, pathlib.Path]:
    """Map filename stems to file paths for supported extensions."""
    index: Dict[str, pathlib.Path] = {}
    for path in directory.iterdir():
        if path.suffix.lower() in exts and path.is_file():
            index[path.stem] = path
    return index


def load_image(path: pathlib.Path) -> np.ndarray:
    return io.imread(path)


def mse(img1: np.ndarray, img2: np.ndarray) -> float:
    diff = img1.astype(np.float32) - img2.astype(np.float32)
    return float(np.mean(np.square(diff)))


def compute_metrics(ref_img: np.ndarray, pred_img: np.ndarray) -> Tuple[float, float, float]:
    if ref_img.shape != pred_img.shape:
        raise ValueError(f"Image shapes do not match: {ref_img.shape} vs {pred_img.shape}")
    mse_value = mse(ref_img, pred_img)
    ssim_value = float(calc_ssim(ref_img, pred_img))
    psnr_value = float(calc_psnr(ref_img, pred_img))
    return mse_value, ssim_value, psnr_value


def evaluate(ref_dir: pathlib.Path, pred_dir: pathlib.Path, exts: List[str]) -> List[Tuple[str, float, float, float]]:
    ref_index = build_image_index(ref_dir, exts)
    pred_index = build_image_index(pred_dir, exts)

    missing = sorted(set(pred_index) - set(ref_index))
    if missing:
        raise FileNotFoundError(
            f"No reference images found for: {', '.join(missing)}. Ensure filenames match between directories."
        )

    results: List[Tuple[str, float, float, float]] = []
    for name, pred_path in sorted(pred_index.items()):
        ref_path = ref_index[name]
        ref_img = load_image(ref_path)
        pred_img = load_image(pred_path)
        mse_value, ssim_value, psnr_value = compute_metrics(ref_img, pred_img)
        results.append((name, mse_value, ssim_value, psnr_value))
    return results


def save_csv(output: pathlib.Path, rows: List[Tuple[str, float, float, float]]) -> None:
    with output.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "mse", "ssim", "psnr"])
        for row in rows:
            writer.writerow(row)


def print_summary(rows: List[Tuple[str, float, float, float]]) -> None:
    print("Image, MSE, SSIM, PSNR")
    for name, mse_value, ssim_value, psnr_value in rows:
        print(f"{name}, {mse_value:.4f}, {ssim_value:.4f}, {psnr_value:.2f}")

    if rows:
        mse_avg = np.mean([row[1] for row in rows])
        ssim_avg = np.mean([row[2] for row in rows])
        psnr_avg = np.mean([row[3] for row in rows])
        print("\nAverages:")
        print(f"MSE: {mse_avg:.4f}")
        print(f"SSIM: {ssim_avg:.4f}")
        print(f"PSNR: {psnr_avg:.2f}")


def main() -> None:
    args = parse_args()
    rows = evaluate(args.ref, args.pred, [ext.lower() for ext in args.extensions])
    print_summary(rows)
    if args.output is not None:
        save_csv(args.output, rows)
        print(f"\nSaved metrics to {args.output}")


if __name__ == "__main__":
    main()
