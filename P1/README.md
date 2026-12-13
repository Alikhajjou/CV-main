# CV_P1 — Computer Vision Assignment 1

First computer vision assignment: rigid transformations, plus basic image processing with OpenCV (resizing, Gabor filtering, Canny edge detection, and Gaussian/Laplacian pyramids).

## Exercises

| # | Task | Where |
|---|------|-------|
| 1 | Show that a rigid transformation (`P_B = R·P_A + t`) preserves distances and angles. | Notebook / report |
| 2 | Derive the rotation matrix `ᴬ_B R` for a rotation of angle θ about the x-axis (`i_A`) and the y-axis (`j_A`). | Notebook / report |
| 3 | Take a photo of a cluttered scene, resize it to 448×336, then read and display it with OpenCV. | `src/exercise3.py` |
| 4 | Apply a Gabor filter at 4 orientations, combine them by per-pixel maximum, and compare 3 parameter sets. | `src/exercise4.py` |
| 5 | Apply the Canny edge detector and compare the result with the Gabor output. | `src/exercise5.py` |
| 6 | Build Gaussian and Laplacian pyramids and comment on where the high and low frequencies appear. | `src/exercise6.py` |

The full write-up, including the derivations and discussion, is in [`report_amine_ali.pdf`](report_amine_ali.pdf). The original assignment statement is in [`guide/Assignment 1-1.pdf`](guide/Assignment%201-1.pdf).

## Repository layout

```
CV_P1/
├── data/
│   ├── pic.png            # input photo (cluttered scene)
│   ├── resized_img.png    # output of exercise 3
│   ├── ex4.png            # Gabor results figure
│   ├── ex5.png            # output of exercise 5 (gray / Canny / blur)
│   └── ex6.png            # output of exercise 6 (pyramids)
├── src/
│   ├── exercise3.py
│   ├── exercise4.py
│   ├── exercise5.py
│   └── exercise6.py
├── guide/
│   ├── Assignment 1-1.pdf          # assignment statement
│   ├── Assignment_1.ipynb          # notebook with all exercises
│   └── OpenCVTutorialsCodePS3/     # reference OpenCV C++ tutorials
└── report_amine_ali.pdf            # final report
```

## Setup

You need Python 3.8 or newer.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install opencv-python numpy matplotlib
```

## Running

The scripts use paths relative to the repository root (`./data/...`), so **run them from the root folder**:

```bash
python src/exercise3.py
python src/exercise4.py
python src/exercise5.py
python src/exercise6.py
```

Each script loads `data/pic.png`, resizes it to 448×336, and shows the result in a matplotlib window.

### What each script does

- **Exercise 3:** resizes the image, saves it to `data/resized_img.png`, and displays it (converted from BGR to RGB).
- **Exercise 4:** converts the image to grayscale and filters it with Gabor kernels at 0°, 45°, 90° and 135°. The four responses are combined by taking the per-pixel maximum of their absolute values. This is done for three parameter sets:

  | Config | ksize | σ | λ | γ |
  |--------|-------|---|---|---|
  | 1 | 21 | 4.0 | 10.0 | 0.5 |
  | 2 | 31 | 6.0 | 15.0 | 0.5 |
  | 3 | 41 | 8.0 | 20.0 | 0.8 |

- **Exercise 5:** converts to grayscale, applies a 5×5 Gaussian blur, then runs Canny with thresholds 50/150. The figure is saved to `data/ex5.png`.
- **Exercise 6:** builds a 5-level Gaussian pyramid with `pyrDown`. Each Laplacian level is computed as `G[i] − pyrUp(G[i+1])`, and the last level is the smallest Gaussian image. Gaussian levels go on the top row and normalized Laplacian levels on the bottom row. The figure is saved to `data/ex6.png`.

To use your own photo, replace `data/pic.png` or change `IMG_PATH` at the top of each script.

## Notebook

`guide/Assignment_1.ipynb` has all six exercises in one place, including the written answers to Exercises 1 and 2. To open it:

```bash
pip install notebook
jupyter notebook guide/Assignment_1.ipynb
```
