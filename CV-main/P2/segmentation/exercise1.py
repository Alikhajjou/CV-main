"""Exercise 1 – Global thresholding (manual + Otsu) and evaluation functions."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

# Data folder: P2/Students/data (works no matter where the script is run from)
DATA_DIR = Path(__file__).resolve().parent.parent / "Students" / "data"


# ---------------------------------------------------------------------------
# Evaluation functions (reused in Exercise 2)
# ---------------------------------------------------------------------------
def compute_iou(pred, _gt) -> float:
    p, g = pred > 0, _gt > 0

    tp = np.sum(p & g)
    fp = np.sum(p & ~g)
    fn = np.sum(~p & g)

    denom = tp + fp + fn
    return tp / denom if denom > 0 else 1.0


def count_components(mask, connectivity=8):
    binary = (mask > 0).astype(np.uint8)
    num_labels, _ = cv2.connectedComponents(binary, connectivity=connectivity)

    return num_labels - 1


def print_table(masks):
    print(f"{'Mask':<26} {'IoU':>6} {'#CC pred':>9} {'#CC GT':>7}")
    for name, (pred, gt) in masks.items():
        print(f"{name:<26} {compute_iou(pred, gt):>6.3f} "
              f"{count_components(pred):>9} {count_components(gt):>7}")


# ---------------------------------------------------------------------------
# Exercise 1
# ---------------------------------------------------------------------------
def global_thresholding():
    img1 = cv2.imread(str(DATA_DIR / "segment_uniform.png"))
    img2 = cv2.imread(str(DATA_DIR / "segment_uneven.png"))

    img1_gt = cv2.imread(str(DATA_DIR / "segment_uniform_gt.png"), cv2.IMREAD_GRAYSCALE)
    img2_gt = cv2.imread(str(DATA_DIR / "segment_uneven_gt.png"), cv2.IMREAD_GRAYSCALE)

    gray_imgs = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in (img1, img2)]

    # Histogram for both grayscaled images
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, g, name in zip(axes, gray_imgs, ["uniform", "uneven"]):
        ax.hist(g.ravel(), bins=256, range=(0, 256))
        ax.set_title(f"Histogram – {name}")
    plt.show()
    """

    # After histogram we chose the peak valley for threshold
    t1 = 150
    t2 = 165

    _, manual1 = cv2.threshold(gray_imgs[0], t1, 255, cv2.THRESH_BINARY_INV)
    _, manual2 = cv2.threshold(gray_imgs[1], t2, 255, cv2.THRESH_BINARY_INV)

    t1, otsu1 = cv2.threshold(gray_imgs[0], 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    t2, otsu2 = cv2.threshold(gray_imgs[1], 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    results = [
        ("Gray",   gray_imgs),
        ("Manual", [manual1, manual2]),
        ("Otsu",   [otsu1, otsu2]),
        ("GT",     [img1_gt, img2_gt]),
    ]

    # fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    # for col, (title, imgs) in enumerate(results):
    #     for row in range(2):
    #         axes[row, col].imshow(imgs[row], cmap='gray', vmin=0, vmax=255)
    #         axes[row, col].set_title(f"{title} – {['uniform', 'uneven'][row]}")
    #         axes[row, col].axis('off')
    # plt.tight_layout()
    # plt.show()

    masks = {
        "Manual – uniform": (manual1, img1_gt),
        "Otsu – uniform":   (otsu1,   img1_gt),
        "Manual – uneven":  (manual2, img2_gt),
        "Otsu – uneven":    (otsu2,   img2_gt),
    }

    return img2, gray_imgs, img1_gt, img2_gt, masks


def main():
    img2, gray_imgs, img1_gt, img2_gt, masks = global_thresholding()

    otsu1 = masks["Otsu – uniform"][0]
    otsu2 = masks["Otsu – uneven"][0]
    print(f"iou1 = {compute_iou(otsu1, img1_gt)} \niou2 = {compute_iou(otsu2, img2_gt)}")

    print_table(masks)


if __name__ == "__main__":
    main()
