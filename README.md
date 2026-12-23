# Canny Edge Detection

A Jupyter Notebook exploring Canny edge detection and how its thresholds and Gaussian smoothing affect edge continuity and noise in the included architectural image, `WhiteHouse.jpg`.

## What the notebook covers

- Convert the input image from BGR to grayscale.
- Smooth the image with a Gaussian filter before edge detection.
- Compare Canny threshold pairs `(50, 100)`, `(100, 200)`, and `(200, 300)`.
- Compare the medium-threshold result with a larger 9x9 Gaussian kernel (`sigma=2`).
- Display the resulting binary edge maps side by side.

## Requirements

Install Python 3 and the notebook dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install opencv-python numpy matplotlib notebook
```

## Run

Launch the notebook from the repository root and run its cells in order:

```bash
jupyter notebook Canny-Edge-Detection.ipynb
```

The notebook loads `WhiteHouse.jpg` through a relative path. Start Jupyter in the repository directory so the input image is available.

## Repository contents

```text
.
├── Canny-Edge-Detection.ipynb
├── WhiteHouse.jpg
├── LICENSE
└── README.md
```

## References

- Canny, J. (1986). A Computational Approach to Edge Detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, PAMI-8(6), 679-698.
- [OpenCV Canny edge detection tutorial](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)

## License

See [LICENSE](LICENSE) for the terms applicable to this repository.
