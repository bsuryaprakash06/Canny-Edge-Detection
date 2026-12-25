# Canny Edge Detection

A Python project and Jupyter Notebook exploring standard and advanced Canny edge detection—including automatic hysteresis thresholding, multi-scale fusion, bilateral pre-filtering, and L1/L2 gradient norm comparison—on `WhiteHouse.jpg`.

## What the notebook covers

- Convert the input image from BGR to grayscale.
- Smooth the image with a Gaussian filter before edge detection.
- Compare Canny threshold pairs `(50, 100)`, `(100, 200)`, and `(200, 300)`.
- Compare the medium-threshold result with a larger 9x9 Gaussian kernel (`sigma=2`).
- Display the resulting binary edge maps side by side.

## Advanced Techniques

In addition to the four manual threshold/blur cases above, `src/edges.py` and the updated notebook (`Canny-Edge-Detection.ipynb`) include:

| Technique | Function | Description |
| :--- | :--- | :--- |
| **Auto-Canny** | `auto_canny` | Derives hysteresis thresholds automatically from the median pixel intensity |
| **Otsu-Canny** | `otsu_canny` | Uses Otsu's optimal global threshold as the upper hysteresis bound |
| **Multi-Scale Canny Fusion** | `multiscale_canny` | Fuses edge maps across multiple Gaussian scales via majority voting |
| **Bilateral + Canny** | `bilateral_canny` | Applies edge-preserving bilateral smoothing before hysteresis detection |
| **L1 vs L2 Norm & Edge Density** | `canny_standard`, `edge_density` | Quantifies edge coverage under both gradient norms |

## Requirements

Install Python 3 and set up a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Project Structure

```text
Canny-Edge-Detection/
├── src/
│   ├── __init__.py
│   ├── edges.py                    # Standard & advanced Canny edge detection pipelines
│   └── cli.py                      # Command-line runner with edge density reporting
├── tests/
│   ├── __init__.py
│   └── test_edges.py               # Unit tests covering all Canny modes and CLI
├── Canny-Edge-Detection.ipynb      # Notebook with manual & advanced techniques + outputs
├── WhiteHouse.jpg                  # Sample architectural image
├── pytest.ini
├── requirements.txt
├── LICENSE
└── README.md
```

## Run

Run all Canny modes via the CLI (prints thresholds and edge density percentages):

```bash
python -m src.cli --input WhiteHouse.jpg --mode all --output-dir output
```

Run a single mode with L2 gradient norm:

```bash
python -m src.cli --input WhiteHouse.jpg --mode auto --l2 --output-dir output
```

Or launch the notebook from the repository root and run its cells in order:

```bash
jupyter notebook Canny-Edge-Detection.ipynb
```

## Running Tests

```bash
python -m pytest -v
```

## References

- Canny, J. (1986). A Computational Approach to Edge Detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-8(6), 679-698.
- [OpenCV Canny edge detection tutorial](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
