from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import sobel, uniform_filter

from nedi import (
    NEDIConfig,
    build_error_map,
    compute_metrics,
    downsample_by_decimation,
    load_grayscale_image,
    nedi_2x,
    resize_baseline,
    save_image,
)


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
DATA_DIR = RESULTS_DIR / "data"


def save_rgb_copy(source_path: Path, target_path: Path) -> None:
    image = Image.open(source_path).convert("RGB")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(target_path)


def ensure_dirs() -> None:
    for path in [RESULTS_DIR, FIGURES_DIR, TABLES_DIR, DATA_DIR]:
        path.mkdir(parents=True, exist_ok=True)


def find_interesting_crop(reference: np.ndarray, size: int = 128) -> Tuple[int, int, int, int]:
    gx = sobel(reference, axis=0, mode="reflect")
    gy = sobel(reference, axis=1, mode="reflect")
    energy = gx**2 + gy**2
    pooled = uniform_filter(energy, size=size, mode="reflect")
    row, col = np.unravel_index(np.argmax(pooled), pooled.shape)
    half = size // 2
    top = int(np.clip(row - half, 0, reference.shape[0] - size))
    left = int(np.clip(col - half, 0, reference.shape[1] - size))
    return top, left, top + size, left + size


def save_comparison_figure(
    path: Path,
    images: List[Tuple[str, np.ndarray]],
    crop_box: Tuple[int, int, int, int] | None = None,
) -> None:
    count = len(images)
    fig, axes = plt.subplots(1, count, figsize=(4 * count, 4), dpi=150)
    if count == 1:
        axes = [axes]
    for ax, (title, image) in zip(axes, images):
        if crop_box is not None:
            top, left, bottom, right = crop_box
            image = image[top:bottom, left:right]
        ax.imshow(np.clip(image, 0, 255), cmap="gray", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def save_error_figure(path: Path, error_maps: List[Tuple[str, np.ndarray]]) -> None:
    count = len(error_maps)
    fig, axes = plt.subplots(1, count, figsize=(4 * count, 4), dpi=150)
    if count == 1:
        axes = [axes]
    for ax, (title, image) in zip(axes, error_maps):
        ax.imshow(np.clip(image, 0, 255), cmap="inferno", vmin=0, vmax=255)
        ax.set_title(title)
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def run_scale_x2(gray: np.ndarray, config: NEDIConfig) -> Tuple[pd.DataFrame, Dict[str, float], Dict[str, object]]:
    reference = gray[:511, :511]
    low_res = downsample_by_decimation(reference, 2)
    output_shape = reference.shape

    baseline_defs = {
        "nearest": 0,
        "bilinear": 1,
        "bicubic": 3,
    }

    outputs: Dict[str, np.ndarray] = {}
    timings: Dict[str, float] = {}

    for name, order in baseline_defs.items():
        start = time.perf_counter()
        outputs[name] = resize_baseline(low_res, output_shape, order=order)
        timings[f"{name}_seconds"] = time.perf_counter() - start

    start = time.perf_counter()
    outputs["nedi"], nedi_stats = nedi_2x(low_res, config=config)
    timings["nedi_seconds"] = time.perf_counter() - start

    x2_dir = DATA_DIR / "x2"
    save_image(x2_dir / "reference.png", reference)
    save_image(x2_dir / "low_resolution.png", low_res)
    for name, image in outputs.items():
        save_image(x2_dir / f"{name}.png", image)
        save_image(x2_dir / f"{name}_error.png", build_error_map(reference, image))

    crop_box = find_interesting_crop(reference, size=128)
    metadata = {
        "reference_shape": list(reference.shape),
        "low_resolution_shape": list(low_res.shape),
        "crop_box": list(crop_box),
        "config": {
            "window_size": config.window_size,
            "edge_threshold": config.edge_threshold,
            "min_samples": config.min_samples,
        },
        "runtime_seconds": timings,
        "nedi_internal_stats": nedi_stats,
    }
    with (x2_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    save_comparison_figure(
        FIGURES_DIR / "x2_full_comparison.png",
        [
            ("Reference", reference),
            ("Nearest", outputs["nearest"]),
            ("Bilinear", outputs["bilinear"]),
            ("Bicubic", outputs["bicubic"]),
            ("NEDI", outputs["nedi"]),
        ],
    )
    save_comparison_figure(
        FIGURES_DIR / "x2_crop_comparison.png",
        [
            ("Reference", reference),
            ("Nearest", outputs["nearest"]),
            ("Bilinear", outputs["bilinear"]),
            ("Bicubic", outputs["bicubic"]),
            ("NEDI", outputs["nedi"]),
        ],
        crop_box=crop_box,
    )
    save_error_figure(
        FIGURES_DIR / "x2_error_maps.png",
        [
            ("Nearest Error", build_error_map(reference, outputs["nearest"])),
            ("Bilinear Error", build_error_map(reference, outputs["bilinear"])),
            ("Bicubic Error", build_error_map(reference, outputs["bicubic"])),
            ("NEDI Error", build_error_map(reference, outputs["nedi"])),
        ],
    )

    rows = []
    for name, image in outputs.items():
        metrics = compute_metrics(reference, image)
        rows.append(
            {
                "scale": "x2",
                "method": name,
                **metrics,
                "runtime_seconds": timings.get(f"{name}_seconds", np.nan),
            }
        )
    rows.append(
        {
            "scale": "x2",
            "method": "input_lr",
            "mse": np.nan,
            "mae": np.nan,
            "psnr": np.nan,
            "ssim": np.nan,
            "runtime_seconds": np.nan,
        }
    )
    return pd.DataFrame(rows), metadata["runtime_seconds"], metadata


def run_scale_x4(gray: np.ndarray, config: NEDIConfig) -> pd.DataFrame:
    reference = gray[:509, :509]
    low_res = downsample_by_decimation(reference, 4)
    output_shape = reference.shape

    outputs: Dict[str, np.ndarray] = {}
    timings: Dict[str, float] = {}
    for name, order in {"nearest": 0, "bilinear": 1, "bicubic": 3}.items():
        start = time.perf_counter()
        outputs[name] = resize_baseline(low_res, output_shape, order=order)
        timings[f"{name}_seconds"] = time.perf_counter() - start

    start = time.perf_counter()
    first_pass, stats_stage1 = nedi_2x(low_res, config=config)
    second_pass, stats_stage2 = nedi_2x(first_pass, config=config)
    outputs["nedi"] = second_pass
    timings["nedi_seconds"] = time.perf_counter() - start

    x4_dir = DATA_DIR / "x4"
    save_image(x4_dir / "reference.png", reference)
    save_image(x4_dir / "low_resolution.png", low_res)
    save_image(x4_dir / "nedi_stage1_x2.png", first_pass)
    for name, image in outputs.items():
        save_image(x4_dir / f"{name}.png", image)
        save_image(x4_dir / f"{name}_error.png", build_error_map(reference, image))

    crop_box = find_interesting_crop(reference, size=128)
    metadata = {
        "reference_shape": list(reference.shape),
        "low_resolution_shape": list(low_res.shape),
        "crop_box": list(crop_box),
        "config": {
            "window_size": config.window_size,
            "edge_threshold": config.edge_threshold,
            "min_samples": config.min_samples,
        },
        "runtime_seconds": timings,
        "nedi_internal_stats_stage1": stats_stage1,
        "nedi_internal_stats_stage2": stats_stage2,
    }
    with (x4_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    save_comparison_figure(
        FIGURES_DIR / "x4_crop_comparison.png",
        [
            ("Reference", reference),
            ("Nearest", outputs["nearest"]),
            ("Bilinear", outputs["bilinear"]),
            ("Bicubic", outputs["bicubic"]),
            ("NEDI", outputs["nedi"]),
        ],
        crop_box=crop_box,
    )
    save_error_figure(
        FIGURES_DIR / "x4_error_maps.png",
        [
            ("Nearest Error", build_error_map(reference, outputs["nearest"])),
            ("Bilinear Error", build_error_map(reference, outputs["bilinear"])),
            ("Bicubic Error", build_error_map(reference, outputs["bicubic"])),
            ("NEDI Error", build_error_map(reference, outputs["nedi"])),
        ],
    )

    rows = []
    for name, image in outputs.items():
        metrics = compute_metrics(reference, image)
        rows.append(
            {
                "scale": "x4",
                "method": name,
                **metrics,
                "runtime_seconds": timings.get(f"{name}_seconds", np.nan),
            }
        )
    return pd.DataFrame(rows)


def run_ablation(gray: np.ndarray) -> pd.DataFrame:
    reference = gray[:511, :511]
    low_res = downsample_by_decimation(reference, 2)
    rows = []
    settings = [
        ("w6_t12", NEDIConfig(window_size=6, edge_threshold=12.0, min_samples=10)),
        ("w8_t12", NEDIConfig(window_size=8, edge_threshold=12.0, min_samples=12)),
        ("w10_t12", NEDIConfig(window_size=10, edge_threshold=12.0, min_samples=16)),
        ("w8_t8", NEDIConfig(window_size=8, edge_threshold=8.0, min_samples=12)),
        ("w8_t16", NEDIConfig(window_size=8, edge_threshold=16.0, min_samples=12)),
    ]
    for tag, config in settings:
        start = time.perf_counter()
        estimate, stats = nedi_2x(low_res, config=config)
        runtime = time.perf_counter() - start
        metrics = compute_metrics(reference, estimate)
        save_image(DATA_DIR / "ablation" / f"{tag}.png", estimate)
        rows.append(
            {
                "setting": tag,
                "window_size": config.window_size,
                "edge_threshold": config.edge_threshold,
                "min_samples": config.min_samples,
                **metrics,
                "runtime_seconds": runtime,
                "nedi_ratio_total": stats["nedi_ratio_total"],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ensure_dirs()
    image_path = ROOT / "lena.png"
    save_rgb_copy(image_path, DATA_DIR / "source_rgb.png")
    gray = load_grayscale_image(image_path)
    save_image(DATA_DIR / "source_gray.png", gray)

    config = NEDIConfig(window_size=8, edge_threshold=12.0, min_samples=12)
    x2_metrics, x2_runtime, x2_metadata = run_scale_x2(gray, config=config)
    x4_metrics = run_scale_x4(gray, config=config)
    ablation_metrics = run_ablation(gray)

    metrics = pd.concat([x2_metrics, x4_metrics], ignore_index=True)
    metrics.to_csv(TABLES_DIR / "metrics.csv", index=False)
    ablation_metrics.to_csv(TABLES_DIR / "ablation.csv", index=False)

    summary = {
        "default_config": {
            "window_size": config.window_size,
            "edge_threshold": config.edge_threshold,
            "min_samples": config.min_samples,
        },
        "x2_runtime_seconds": x2_runtime,
        "x2_crop_box": x2_metadata["crop_box"],
    }
    with (TABLES_DIR / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Experiments completed.")
    print(f"Metrics: {TABLES_DIR / 'metrics.csv'}")
    print(f"Ablation: {TABLES_DIR / 'ablation.csv'}")


if __name__ == "__main__":
    main()
