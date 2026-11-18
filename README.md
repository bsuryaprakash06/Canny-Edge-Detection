# Canny Edge Detection

## Objective
This repository demonstrates the implementation and parameter sensitivity of the Canny edge detection algorithm using OpenCV and Python. Evaluated on an architectural photograph (`WhiteHouse.jpg`), the experiment investigates how adjustments to dual-threshold hysteresis bounds and Gaussian smoothing parameters influence edge continuity, noise suppression, and structural feature extraction.

## Algorithm / Approach
The Canny edge detector is a multi-stage boundary detection algorithm designed to optimize detection accuracy, localization precision, and single-pixel response. The processing pipeline implemented in `Canny-Edge-Detection.ipynb` includes:

1. **Grayscale Conversion**: Converts the input BGR image into a single-channel grayscale representation (`cv2.cvtColor`).
2. **Gaussian Smoothing**: Applies a Gaussian blur filter (`cv2.GaussianBlur`) to attenuate high-frequency noise that could otherwise produce spurious edges.
3. **Gradient Calculation and Non-Maximum Suppression**: Internally computes directional intensity gradients using Sobel operators and thins edge candidates down to 1-pixel-wide ridges by suppressing non-maximal responses along gradient vectors.
4. **Hysteresis Thresholding**: Applies two threshold values ($T_{\text{low}}$ and $T_{\text{high}}$) via `cv2.Canny`. Pixels exceeding $T_{\text{high}}$ are classified as strong edges, pixels below $T_{\text{low}}$ are rejected, and intermediate pixels are retained only if connected to strong edges.

The notebook evaluates four parameter configurations:
- **Low Thresholds (50, 100)**: Standard $5 \times 5$ kernel ($\sigma = 0.1$) with low hysteresis bounds.
- **Medium Thresholds (100, 200)**: Standard $5 \times 5$ kernel ($\sigma = 0.1$) with moderate hysteresis bounds.
- **High Thresholds (200, 300)**: Standard $5 \times 5$ kernel ($\sigma = 0.1$) with aggressive thresholding.
- **Strong Gaussian Blur (9x9, sigma=2)**: Larger $9 \times 9$ kernel with $\sigma = 2.0$ combined with medium thresholds (100, 200).

## Results
The notebook generates a $2 \times 2$ comparative subplot displaying the resulting binary edge maps for `WhiteHouse.jpg`:

- **Low Thresholds (50, 100)**: Captures extensive scene details, including delicate structural outlines and high-frequency textures in foliage and roofing, but admits noticeable background noise.
- **Medium Thresholds (100, 200)**: Delivers a balanced edge representation, isolating primary architectural components (columns, pediment, window frames) while rejecting superficial surface texture.
- **High Thresholds (200, 300)**: Retains only the most prominent, high-contrast intensity transitions, resulting in discontinuous or fragmented edge segments across weaker boundaries.
- **Strong Gaussian Blur (9x9, sigma=2)**: Heavily suppresses high-frequency texture prior to edge computation, eliminating fine vegetation and surface grain to yield clean, coarse structural contours.

## References
- Canny, J., "A Computational Approach to Edge Detection," *IEEE Transactions on Pattern Analysis and Machine Intelligence*, Vol. PAMI-8, No. 6, pp. 679–698, Nov. 1986.
- OpenCV Documentation: [Canny Edge Detection](https://docs.opencv.org/master/da/d22/tutorial_py_canny.html)
