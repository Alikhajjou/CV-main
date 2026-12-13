# Part A – Segmentation

Segment the six target objects in two images and evaluate each result by
**segmented area (IoU)** and **number of objects (connected components)**.

| Image | Description |
|---|---|
| `Students/data/segment_uniform.png` | Six objects on an evenly lit background |
| `Students/data/segment_uneven.png` | Six blue objects on a tan background with a lighting gradient |
| `*_gt.png` | Reference (ground-truth) masks: 0 = background, 255 = object |

## Files

```
segmentation/
├── exercise1.py   Global thresholding + evaluation functions
├── exercise2.py   Adaptive thresholding + K-means (imports exercise1)
└── exercise3.py   Morphology + area filtering   (imports exercise1, exercise2)
```

Each exercise imports the previous ones instead of repeating code. Data paths are
resolved from the file location, so the scripts run from any folder:

```bash
py -3.14 segmentation/exercise1.py
py -3.14 segmentation/exercise2.py
py -3.14 segmentation/exercise3.py
```

Requirements: `opencv-python`, `numpy`, `matplotlib`.

---

## Exercise 1 – Global thresholding

### 1a. Manual threshold and Otsu

Both images are converted to grayscale (`cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)`),
then segmented with **one threshold for the whole image**.

```python
cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)
```

| Parameter | Meaning |
|---|---|
| `gray` | Grayscale input image |
| `t` | Threshold value (0–255) |
| `255` | Value given to foreground pixels |
| `THRESH_BINARY_INV` | Pixels **darker** than `t` become 255 (object), others 0. *Inverted* because the objects are darker than the background. |

**Manual threshold.** Chosen from the grayscale histograms at the valley between the
object peak and the background peak (the histogram code is kept in
`global_thresholding()`, commented out):

| Image | Threshold |
|---|---|
| Uniform | `t1 = 150` |
| Uneven  | `t2 = 165` |

**Otsu's method.** Adding `cv2.THRESH_OTSU` makes OpenCV ignore the given threshold
(`0`) and choose the one that best separates the two histogram classes
(minimum within-class variance). The chosen value is returned as the first output.

### 1b. Evaluation functions

**`compute_iou(pred, gt)`**: Intersection over Union of the foreground.

```
IoU = TP / (TP + FP + FN)
```

| Term | Meaning |
|---|---|
| TP | Object pixels in both prediction and ground truth |
| FP | Predicted object, actually background (noise / extra area) |
| FN | Ground-truth object, missed by the prediction (holes / missing area) |

Any pixel `> 0` counts as foreground, so masks with values 0/1 or 0/255 both work.
1.0 is a perfect match. If both masks are empty, the function returns 1.0.

**`count_components(mask, connectivity=8)`**: number of foreground connected
components (objects), using `cv2.connectedComponents`.

- `connectivity=8`: pixels touching by an edge **or a corner** belong to the same component
  (4 would mean edges only).
- OpenCV counts the background as label 0, so the function returns `num_labels - 1`.
- The target is **6** (the number of objects). More means noise or split objects. Fewer means merged or missed objects.

**`print_table(masks)`**: prints IoU, predicted #CC and ground-truth #CC for every
entry of the `masks` dict (`name → (prediction, ground_truth)`).

### Results

| Mask | IoU | #CC (target 6) |
|---|---|---|
| Manual – uniform | 0.974 | 87 |
| Otsu – uniform   | 0.974 | 87 |
| Manual – uneven  | 0.373 | 208 |
| Otsu – uneven    | 0.401 | 134 |

- **Uniform:** both methods find nearly the same threshold and the area is almost perfect.
  The extra 81 components are tiny specks of noise.
- **Uneven:** one threshold cannot handle a background that is darker on one side,
  so a large part of the background is labelled as object.

---

## Exercise 2 – Adaptive thresholding and K-means (uneven image)

### 2a. Adaptive mean thresholding

Each pixel gets **its own threshold**, computed from its neighbourhood, so a slow
lighting gradient no longer matters.

```python
cv2.adaptiveThreshold(gray_uneven, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                      cv2.THRESH_BINARY_INV, blockSize=window, C=5)
```

| Parameter | Meaning |
|---|---|
| `ADAPTIVE_THRESH_MEAN_C` | Local threshold = **mean** of the `blockSize × blockSize` window around the pixel, minus `C` |
| `blockSize` | Window size. Must be **odd** so the window has a centre pixel |
| `C = 5` | Constant subtracted from the mean: a pixel must be at least 5 levels darker than its surroundings to count as an object, which suppresses flat-background noise |
| `THRESH_BINARY_INV` | Darker than the local threshold → object |

Window sizes used (`odd_windows`): **51** (range 31–61) and **121** (range 91–151).

- **Small window (51):** smaller than the objects. Inside an object the window contains
  only object pixels, so the centre is compared with itself and drops out: the objects
  become **hollow rings**, plus many background specks.
- **Large window (121):** covers whole objects plus background, so the objects stay filled.
  There is still background noise.

### 2b. K-means on RGB pixel values

Every pixel is treated as a point `(R, G, B)` and grouped into `K` colour clusters.

```python
cv2.kmeans(pixels, 3, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
```

| Parameter | Value | Meaning |
|---|---|---|
| `pixels` | `N × 3` float32 | Image reshaped to one row per pixel (`reshape(-1, 3)`); `cv2.kmeans` requires float32 |
| `K` | `3` | Number of clusters |
| `bestLabels` | `None` | No initial labels |
| `criteria` | `(EPS + MAX_ITER, 100, 0.2)` | Stop after 100 iterations **or** when centres move less than 0.2 |
| `attempts` | `10` | Run 10 times with different starts and keep the best (lowest compactness) |
| `flags` | `KMEANS_PP_CENTERS` | k-means++ initialisation: spreads the initial centres apart |

`cv2.setRNGSeed(0)` makes the result reproducible. The outputs are `compactness`
(sum of squared distances to the centres), `labels` (cluster of each pixel, reshaped back
into the label image that is displayed) and `centers` (mean RGB colour of each cluster).

**Selecting the object cluster.** The cluster centres are:

| Cluster | Mean RGB | Content |
|---|---|---|
| 0 | (89, 135, 181) | **Blue objects** |
| 1 | (207, 180, 144) | Light background |
| 2 | (158, 137, 110) | Shadowed background |

The objects are chosen as the **most blue** cluster:

```python
blueness = centers[:, 2] - centers[:, 0]   # B − R
obj_cluster = np.argmax(blueness)
```

Choosing the *darkest* cluster does **not** work: the shadowed background
(mean brightness 135) is slightly darker than the objects (136), which gave IoU = 0.
**Colour separates the objects. Brightness does not.**

### 2c. Evaluation (functions from Exercise 1)

| Mask | IoU | #CC (target 6) |
|---|---|---|
| Manual – uneven | 0.373 | 208 |
| Otsu – uneven | 0.401 | 134 |
| Adaptive w=51 | 0.649 | 1322 |
| Adaptive w=121 | 0.941 | 442 |
| **K-means K=3** | **1.000** | **6** |

- Adaptive thresholding fixes the lighting problem. The larger window is clearly better.
- K-means on colour is almost perfect. K=2 gives the same mask (IoU 0.999). Larger K only
  splits the background gradient into more bands.

---

## Exercise 3 – Morphological operations and area filtering

### 3a. Selected mask: Adaptive w=51 (uneven)

It is the only mask with **both** types of defect:

- **Noise:** 1322 components instead of 6
- **Holes:** the objects are hollow (about 13 800 object pixels missed)

So each operation has a visible effect. (Adaptive w=121 has almost no holes, and K-means
has no defects.)

### 3b. Opening and closing

```python
se = cv2.getStructuringElement(shape, (k, k))
cv2.morphologyEx(mask, cv2.MORPH_OPEN,  se)
cv2.morphologyEx(mask, cv2.MORPH_CLOSE, se)
```

| Operation | Steps | Effect |
|---|---|---|
| **Opening** | erosion → dilation | Removes white structures **smaller than the SE** (noise specks), keeps large objects |
| **Closing** | dilation → erosion | Fills black gaps **smaller than the SE** (holes, cracks), keeps the outer shape |

The **structuring element (SE)** is the shape that slides over the mask. Two configurations
(different shape **and** size):

| Name | Shape | Size |
|---|---|---|
| `rect 3x3` | `MORPH_RECT`: full square | 3 × 3 |
| `ellipse 5x5` | `MORPH_ELLIPSE`: disc, rounder result | 5 × 5 |

A larger SE has a stronger effect: more noise removed or more holes filled, but more
distortion of the object shapes.

### 3c. Connected-component area filtering

**`area_filter(mask, min_area, connectivity=8)`** keeps only components with at least
`min_area` pixels:

1. `cv2.connectedComponentsWithStats` labels every component and returns its statistics.
2. `stats[:, cv2.CC_STAT_AREA]` gives the pixel area of each component.
3. Label 0 (background) is skipped, and labels with `area >= min_area` are kept.
4. `np.isin(labels, keep)` rebuilds the binary mask.

**`min_area = 100`.** The 10 largest components are
`[16 17 19 20 4213 4347 4490 4859 5440 5590]`. The largest speck is 20 px and the smallest
object is 4213 px, so any value from 21 to 4213 gives the same result.

### 3d. Comparison

| Mask | IoU | #CC (target 6) |
|---|---|---|
| Original (adaptive w=51) | 0.649 | 1322 |
| Opening rect 3×3 | 0.622 | 16 |
| Opening ellipse 5×5 | 0.600 | 6 |
| Closing rect 3×3 | 0.697 | 1063 |
| Closing ellipse 5×5 | **0.725** | 1009 |
| Area filter ≥ 100 | 0.663 | **6** |

- **Opening** removes the noise (6 components with the ellipse) but **lowers IoU**: erosion
  also eats the inner edge of each hollow object, so the holes grow.
- **Closing** fills part of the holes, which gives the **best IoU**, but cannot remove noise.
  Nearby specks can even merge.
- **Area filtering** is the cleanest way to remove noise: exactly 6 components and IoU
  **increases**, because whole specks are removed without touching the objects.
- **No single operation fixes both defects.** Each one handles one type, and the holes are
  larger than a 5×5 SE. Combining closing and area filtering would address both, but the
  assignment asks for each operation separately.

`exercise3.py` also shows every processed mask next to the ground truth, with its IoU and
#CC in the title, for visual inspection.
