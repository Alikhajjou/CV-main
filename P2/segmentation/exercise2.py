"""Exercise 2 – Adaptive thresholding and K-means on the uneven image.

Reuses the masks and the evaluation functions from Exercise 1.
"""
import cv2
import matplotlib.pyplot as plt
import numpy as np

from exercise1 import global_thresholding, print_table


def adaptive_thresholding(gray_uneven, img2_gt, masks):
    odd_windows = [51, 121]

    adapt = {}

    for window in odd_windows:
        adapt[window] = cv2.adaptiveThreshold(gray_uneven, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blockSize=window, C=5)

    for window, pred in adapt.items():
        masks[f"Adaptive w={window} – uneven"] = (pred, img2_gt)


def kmeans_segmentation(img2, img2_gt, masks):
    img2_rgb = cv2.cvtColor(img2, cv2.COLOR_BGR2RGB)
    pixels = img2_rgb.reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 0.2)

    cv2.setRNGSeed(0)

    compactness, labels, centers = cv2.kmeans(
        pixels,        # data
        3,             # number of clusters
        None,          # no initial labels
        criteria,      # stop after 100 iterations or when centres move < 0.2
        10,            # attempts: run 10 times, keep the best
        cv2.KMEANS_PP_CENTERS   # smart initialisation (k-means++)
    )

    label_img = labels.reshape(img2.shape[:2])

    plt.imshow(label_img, cmap='tab10', vmin=0, vmax=9)
    plt.colorbar(ticks=range(3))
    plt.title(f"K-means labels, K={3}")
    plt.axis('off')
    plt.show()

    print(centers.astype(int))   # mean RGB colour of each cluster

    blueness = centers[:, 2] - centers[:, 0]   # B − R per cluster (centers are RGB)
    obj_cluster = np.argmax(blueness)

    kmeans_mask = np.where(label_img == obj_cluster, 255, 0).astype(np.uint8)

    masks["K-means K=3 – uneven"] = (kmeans_mask, img2_gt)


def main():
    # Exercise 1 results (manual + Otsu masks)
    img2, gray_imgs, img1_gt, img2_gt, masks = global_thresholding()

    adaptive_thresholding(gray_imgs[1], img2_gt, masks)
    kmeans_segmentation(img2, img2_gt, masks)

    # 2c: evaluate with the functions from Exercise 1
    print_table(masks)


if __name__ == "__main__":
    main()
