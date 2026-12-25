"""Core standard and advanced Canny edge detection pipelines using OpenCV."""

from pathlib import Path
from typing import Sequence, Tuple, Union

import cv2
import numpy as np


def load_image(path: Union[str, Path], grayscale: bool = False) -> np.ndarray:
    """Load an image from disk after validating that the file exists."""
    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    flag = cv2.IMREAD_GRAYSCALE if grayscale else cv2.IMREAD_COLOR
    image = cv2.imread(str(image_path), flag)
    if image is None:
        raise ValueError(f"Failed to decode image file: {image_path}")
    return image


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Input image must be a non-empty NumPy array.")
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _validate_kernel_size(kernel_size: int) -> None:
    if not isinstance(kernel_size, int) or isinstance(kernel_size, bool) or kernel_size < 1 or kernel_size % 2 == 0:
        raise ValueError("kernel_size must be an odd positive integer (>= 1).")


def canny_standard(
    image: np.ndarray,
    low_threshold: int = 100,
    high_threshold: int = 200,
    kernel_size: int = 5,
    sigma: float = 0.1,
    l2_gradient: bool = False,
) -> np.ndarray:
    """Run Gaussian smoothing followed by Canny hysteresis thresholding."""
    _validate_kernel_size(kernel_size)
    if low_threshold < 0 or high_threshold < 0 or low_threshold > high_threshold:
        raise ValueError("Thresholds must be non-negative with low_threshold <= high_threshold.")

    gray = _to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (kernel_size, kernel_size), sigma)
    return cv2.Canny(blurred, low_threshold, high_threshold, L2gradient=l2_gradient)


def auto_canny(
    image: np.ndarray,
    sigma: float = 0.33,
    kernel_size: int = 5,
    l2_gradient: bool = False,
) -> Tuple[np.ndarray, int, int]:
    """Compute Canny edges with automatic median-based hysteresis thresholds."""
    if not 0.0 < sigma < 1.0:
        raise ValueError("sigma must be strictly between 0 and 1.")
    _validate_kernel_size(kernel_size)

    gray = _to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    median_val = float(np.median(blurred))
    lower = int(max(0, (1.0 - sigma) * median_val))
    upper = int(min(255, (1.0 + sigma) * median_val))
    edges = cv2.Canny(blurred, lower, upper, L2gradient=l2_gradient)
    return edges, lower, upper


def otsu_canny(
    image: np.ndarray,
    low_ratio: float = 0.5,
    kernel_size: int = 5,
    l2_gradient: bool = True,
) -> Tuple[np.ndarray, int, int]:
    """Compute Canny edges using Otsu's optimal threshold as the upper bound."""
    if not 0.0 < low_ratio < 1.0:
        raise ValueError("low_ratio must be strictly between 0 and 1.")
    _validate_kernel_size(kernel_size)

    gray = _to_grayscale(image)
    blurred = cv2.GaussianBlur(gray, (kernel_size, kernel_size), 0)
    high_thresh, _ = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    high_int = int(high_thresh)
    low_int = int(max(0, low_ratio * high_int))
    edges = cv2.Canny(blurred, low_int, high_int, L2gradient=l2_gradient)
    return edges, low_int, high_int


def multiscale_canny(
    image: np.ndarray,
    sigmas: Sequence[float] = (0.5, 1.5, 3.0),
    threshold_sigma: float = 0.33,
) -> np.ndarray:
    """Fuse auto-Canny edge maps across multiple Gaussian smoothing scales."""
    if not sigmas:
        raise ValueError("sigmas must be a non-empty sequence.")
    gray = _to_grayscale(image)
    accumulator = np.zeros(gray.shape, dtype=np.float32)

    for blur_sigma in sigmas:
        if blur_sigma <= 0:
            raise ValueError("Each blur sigma must be positive.")
        k = max(3, int(6 * blur_sigma + 1))
        if k % 2 == 0:
            k += 1
        blurred = cv2.GaussianBlur(gray, (k, k), blur_sigma)
        med = float(np.median(blurred))
        lo = int(max(0, (1.0 - threshold_sigma) * med))
        hi = int(min(255, (1.0 + threshold_sigma) * med))
        edges = cv2.Canny(blurred, lo, hi, L2gradient=True)
        accumulator += (edges > 0).astype(np.float32)

    fused = (accumulator >= max(1, len(sigmas) // 2 + 1)).astype(np.uint8) * 255
    return fused


def bilateral_canny(
    image: np.ndarray,
    diameter: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
    threshold_sigma: float = 0.33,
) -> np.ndarray:
    """Apply edge-preserving bilateral filtering prior to auto-Canny edge detection."""
    gray = _to_grayscale(image)
    smoothed = cv2.bilateralFilter(gray, diameter, sigma_color, sigma_space)
    med = float(np.median(smoothed))
    lo = int(max(0, (1.0 - threshold_sigma) * med))
    hi = int(min(255, (1.0 + threshold_sigma) * med))
    return cv2.Canny(smoothed, lo, hi, L2gradient=True)


def edge_density(edge_map: np.ndarray) -> float:
    """Return the fraction of non-zero edge pixels in a binary edge map."""
    if edge_map is None or edge_map.size == 0:
        raise ValueError("edge_map must be a non-empty NumPy array.")
    return float(np.count_nonzero(edge_map)) / float(edge_map.size)
