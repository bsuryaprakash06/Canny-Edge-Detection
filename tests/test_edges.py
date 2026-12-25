"""Unit tests for standard and advanced Canny edge detection."""

from pathlib import Path

import numpy as np
import pytest

from src.cli import main as cli_main
from src.edges import (
    auto_canny,
    bilateral_canny,
    canny_standard,
    edge_density,
    load_image,
    multiscale_canny,
    otsu_canny,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_IMAGE = REPO_ROOT / "WhiteHouse.jpg"


@pytest.fixture
def sample_img() -> np.ndarray:
    return load_image(SAMPLE_IMAGE, grayscale=False)


def test_load_missing_image_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "missing.jpg")


def test_standard_canny_threshold_monotonicity(sample_img):
    low_edges = canny_standard(sample_img, low_threshold=50, high_threshold=100)
    high_edges = canny_standard(sample_img, low_threshold=200, high_threshold=300)
    assert low_edges.shape == sample_img.shape[:2]
    assert high_edges.shape == sample_img.shape[:2]
    assert edge_density(low_edges) > edge_density(high_edges)


def test_standard_canny_validation(sample_img):
    with pytest.raises(ValueError, match="odd positive"):
        canny_standard(sample_img, kernel_size=4)
    with pytest.raises(ValueError, match="low_threshold"):
        canny_standard(sample_img, low_threshold=200, high_threshold=100)


def test_auto_and_otsu_canny(sample_img):
    auto_edges, a_lo, a_hi = auto_canny(sample_img)
    otsu_edges, o_lo, o_hi = otsu_canny(sample_img)
    assert auto_edges.shape == sample_img.shape[:2]
    assert otsu_edges.shape == sample_img.shape[:2]
    assert 0 <= a_lo <= a_hi <= 255
    assert 0 <= o_lo <= o_hi <= 255
    assert edge_density(auto_edges) > 0
    assert edge_density(otsu_edges) > 0


def test_multiscale_and_bilateral_canny(sample_img):
    ms_edges = multiscale_canny(sample_img)
    bi_edges = bilateral_canny(sample_img)
    assert ms_edges.shape == sample_img.shape[:2]
    assert bi_edges.shape == sample_img.shape[:2]
    assert set(np.unique(ms_edges)).issubset({0, 255})
    assert edge_density(ms_edges) > 0
    assert edge_density(bi_edges) > 0


def test_cli_generates_all_modes(tmp_path: Path):
    exit_code = cli_main(["--input", str(SAMPLE_IMAGE), "--mode", "all", "--output-dir", str(tmp_path)])
    assert exit_code == 0
    for mode in ("standard", "auto", "otsu", "multiscale", "bilateral"):
        assert (tmp_path / f"WhiteHouse_{mode}.png").is_file()
