from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.transform import resize


Array = np.ndarray


@dataclass
class NEDIConfig:
    window_size: int = 8
    edge_threshold: float = 12.0
    min_samples: int = 12
    fallback_mode: str = "bilinear"

    def __post_init__(self) -> None:
        if self.window_size < 4 or self.window_size % 2 != 0:
            raise ValueError("window_size must be an even integer >= 4")
        if self.min_samples < 4:
            raise ValueError("min_samples must be >= 4")
        if self.fallback_mode != "bilinear":
            raise ValueError("Only bilinear fallback is supported in this implementation")


def load_grayscale_image(path: Path) -> Array:
    image = Image.open(path).convert("RGB")
    gray = rgb2gray(np.asarray(image, dtype=np.float64) / 255.0)
    return gray * 255.0


def save_image(path: Path, image: Array) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.rint(image), 0, 255).astype(np.uint8)
    Image.fromarray(clipped).save(path)


def downsample_by_decimation(image: Array, factor: int) -> Array:
    if factor < 1:
        raise ValueError("factor must be >= 1")
    return image[::factor, ::factor]


def resize_baseline(image: Array, output_shape: Tuple[int, int], order: int) -> Array:
    return resize(
        image,
        output_shape,
        order=order,
        mode="reflect",
        anti_aliasing=False,
        preserve_range=True,
    ).astype(np.float64)


def compute_metrics(reference: Array, estimate: Array) -> Dict[str, float]:
    reference = reference.astype(np.float64)
    estimate = estimate.astype(np.float64)
    mse = float(np.mean((reference - estimate) ** 2))
    mae = float(np.mean(np.abs(reference - estimate)))
    psnr = float(peak_signal_noise_ratio(reference, estimate, data_range=255.0))
    ssim = float(structural_similarity(reference, estimate, data_range=255.0))
    return {
        "mse": mse,
        "mae": mae,
        "psnr": psnr,
        "ssim": ssim,
    }


def build_error_map(reference: Array, estimate: Array) -> Array:
    error = np.abs(reference - estimate)
    if float(error.max()) == 0.0:
        return np.zeros_like(error)
    return (error / float(error.max())) * 255.0


def make_comparison_panel(images: Iterable[Tuple[str, Array]]) -> Array:
    labeled = list(images)
    if not labeled:
        raise ValueError("images must not be empty")
    arrays = [np.clip(np.rint(img), 0, 255).astype(np.uint8) for _, img in labeled]
    height, width = arrays[0].shape
    canvas = np.full((height * len(arrays), width), 255, dtype=np.uint8)
    for idx, array in enumerate(arrays):
        canvas[idx * height : (idx + 1) * height, :] = array
    return canvas


def _fallback_predict(block: Array) -> float:
    return float(np.mean(block))


def _estimate_weights_from_window(
    padded: Array,
    i: int,
    j: int,
    half: int,
    edge_threshold: float,
    min_samples: int,
) -> Tuple[Array | None, int]:
    offsets = range(-half + 1, half + 1)
    rows = []
    targets = []
    for di in offsets:
        for dj in offsets:
            h = i + di
            k = j + dj
            ctmp = np.array(
                [
                    padded[h - 1, k - 1],
                    padded[h - 1, k + 1],
                    padded[h + 1, k - 1],
                    padded[h + 1, k + 1],
                ],
                dtype=np.float64,
            )
            if float(np.max(ctmp) - np.min(ctmp)) <= edge_threshold:
                continue
            rows.append(ctmp)
            targets.append(padded[h, k])

    sample_count = len(targets)
    if sample_count < min_samples:
        return None, sample_count

    c = np.asarray(rows, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    weights = np.linalg.pinv(c) @ y
    return weights, sample_count


def _fill_rotation_triangles(expanded: Array, row: int, col: int, i: int, j: int, m: int, n: int) -> None:
    if i == 0 and j > 0:
        for p in range(row - 1, -1, -1):
            expanded[p, col] = (expanded[p, col - 1] + expanded[p + 1, col]) / 2.0

    if i > 0 and j == 0:
        for p in range(row - 1, -1, -1):
            expanded[p, col] = (expanded[p, col + 1] + expanded[p + 1, col]) / 2.0

    if i == m - 1 and j > 0:
        for p in range(col - 1, -1, -1):
            expanded[row, p] = (expanded[row - 1, p] + expanded[row, p + 1]) / 2.0

    if i > 0 and j == n - 1:
        for p in range(col + 1, expanded.shape[1]):
            expanded[row, p] = (expanded[row - 1, p] + expanded[row, p - 1]) / 2.0


def _nedi_phase(image: Array, config: NEDIConfig, fill_triangles: bool) -> Tuple[Array, Dict[str, float]]:
    m, n = image.shape
    mm = m + n - 1
    expanded = np.zeros((mm, mm), dtype=np.float64)
    pad = (config.window_size // 2) + 2
    padded = np.pad(image, pad, mode="edge")
    stats = {
        "cells_total": float((m - 1) * (n - 1)),
        "cells_nedi": 0.0,
        "cells_fallback": 0.0,
        "samples_mean": 0.0,
    }
    sample_total = 0.0

    for i in range(m):
        for j in range(n):
            row = i + j
            col = (m - 1 - i) + j
            expanded[row, col] = image[i, j]

            if fill_triangles:
                _fill_rotation_triangles(expanded, row, col, i, j, m, n)

            if i >= m - 1 or j >= n - 1:
                continue

            block = padded[pad + i : pad + i + 2, pad + j : pad + j + 2]
            pmin = float(np.min(block))
            pmax = float(np.max(block))
            if (pmax - pmin) <= config.edge_threshold:
                prediction = _fallback_predict(block)
                stats["cells_fallback"] += 1.0
            else:
                weights, sample_count = _estimate_weights_from_window(
                    padded=padded,
                    i=pad + i,
                    j=pad + j,
                    half=config.window_size // 2,
                    edge_threshold=config.edge_threshold,
                    min_samples=config.min_samples,
                )
                if weights is None:
                    prediction = _fallback_predict(block)
                    stats["cells_fallback"] += 1.0
                else:
                    prediction = float(np.dot(weights, block.flatten()))
                    stats["cells_nedi"] += 1.0
                    sample_total += float(sample_count)

            prediction = float(np.clip(prediction, pmin, pmax))
            expanded[row + 1, col] = prediction

    if stats["cells_nedi"] > 0:
        stats["samples_mean"] = sample_total / stats["cells_nedi"]

    return expanded, stats


def nedi_2x(image: Array, config: NEDIConfig) -> Tuple[Array, Dict[str, float]]:
    phase1, stats1 = _nedi_phase(image, config, fill_triangles=True)
    phase2, stats2 = _nedi_phase(phase1, config, fill_triangles=False)

    target_size = (2 * (image.shape[0] - 1)) + 1
    start = (phase2.shape[0] - target_size) // 2
    cropped = phase2[start : start + target_size, start : start + target_size]
    result = np.rot90(cropped)

    stats = {
        "phase1_cells_total": stats1["cells_total"],
        "phase1_cells_nedi": stats1["cells_nedi"],
        "phase1_cells_fallback": stats1["cells_fallback"],
        "phase1_samples_mean": stats1["samples_mean"],
        "phase2_cells_total": stats2["cells_total"],
        "phase2_cells_nedi": stats2["cells_nedi"],
        "phase2_cells_fallback": stats2["cells_fallback"],
        "phase2_samples_mean": stats2["samples_mean"],
        "nedi_ratio_total": (stats1["cells_nedi"] + stats2["cells_nedi"])
        / max(1.0, stats1["cells_total"] + stats2["cells_total"]),
    }
    return result, stats
