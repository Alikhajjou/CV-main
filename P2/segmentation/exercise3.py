"""Exercise 3 – Morphological operations and area filtering.

Reuses the masks from Exercises 1-2 and the evaluation functions from Exercise 1.
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from exercise1 import global_thresholding, compute_iou, count_components
from exercise2 import adaptive_thresholding


def area_filter(mask, min_area, connectivity=8):
    # Label components and get their stats (area, bounding box, ...)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)

    areas = stats[:, cv2.CC_STAT_AREA]
    keep = [i for i in range(1, num_labels) if areas[i] >= min_area]   # label 0 = background, skip it

    return np.isin(labels, keep).astype(np.uint8) * 255


def main():
    img2, gray_imgs, img1_gt, img2_gt, masks = global_thresholding()
    adaptive_thresholding(gray_imgs[1], img2_gt, masks)

    # 3a: selected mask – shows both noise (1322 components) and holes inside the objects
    selected_name = "Adaptive w=51 – uneven"
    selected, gt = masks[selected_name]

    # Component sizes: noise specks are tiny, objects are large -> used to choose min_area
    _, _, stats, _ = cv2.connectedComponentsWithStats(selected, connectivity=8)
    print("10 largest component areas:", np.sort(stats[1:, cv2.CC_STAT_AREA])[-10:])

    # 3b: opening and closing, two structuring-element configurations (different shape and size)
    se_configs = {
        "rect 3x3":    cv2.getStructuringElement(cv2.MORPH_RECT,    (3, 3)),
        "ellipse 5x5": cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    }

    processed = {"Original": selected}
    for name, se in se_configs.items():
        processed[f"Opening {name}"] = cv2.morphologyEx(selected, cv2.MORPH_OPEN, se)
    for name, se in se_configs.items():
        processed[f"Closing {name}"] = cv2.morphologyEx(selected, cv2.MORPH_CLOSE, se)

    # 3c: connected-component area filtering
    min_area = 100
    processed[f"Area filter >= {min_area}"] = area_filter(selected, min_area)

    # 3d: compare with the selected mask using the Exercise 1 functions ...
    print(f"\nSelected mask: {selected_name}")
    print(f"{'Mask':<24} {'IoU':>6} {'#CC pred':>9} {'#CC GT':>7}")
    for name, m in processed.items():
        print(f"{name:<24} {compute_iou(m, gt):>6.3f} "
              f"{count_components(m):>9} {count_components(gt):>7}")

    # ... and visual inspection of noise, holes and object shapes
    panels = list(processed.items()) + [("Ground truth", gt)]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax in axes.ravel():
        ax.axis('off')   # hides the unused 8th panel
    for ax, (name, m) in zip(axes.ravel(), panels):
        ax.imshow(m, cmap='gray', vmin=0, vmax=255)
        ax.set_title(f"{name}\nIoU={compute_iou(m, gt):.3f}, #CC={count_components(m)}")
        ax.axis('off')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
