import cv2
import matplotlib.pyplot as plt
import numpy as np

def compute_iou(pred, _gt) -> float:
    p, g = pred > 0, _gt > 0
    
    tp=np.sum(p & g)
    fp=np.sum(p & ~g)
    fn=np.sum(~p & g)

    denom = tp + fp + fn
    return tp / denom if denom > 0 else 1.0

def count_components(mask, connectivity=8):
    binary = (mask > 0).astype(np.uint8)
    num_labels, _ = cv2.connectedComponents(binary, connectivity=connectivity)
    
    return num_labels - 1

def main():
    img1 = cv2.imread("./Students/data/segment_uniform.png")
    img2 = cv2.imread("./Students/data/segment_uneven.png")

    img1_gt = cv2.imread("./Students/data/segment_uniform_gt.png", cv2.IMREAD_GRAYSCALE)
    img2_gt = cv2.imread("./Students/data/segment_uneven_gt.png", cv2.IMREAD_GRAYSCALE)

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

    gt1 = cv2.imread("./Students/data/segment_uniform_gt.png", cv2.IMREAD_GRAYSCALE)
    gt2 = cv2.imread("./Students/data/segment_uneven_gt.png", cv2.IMREAD_GRAYSCALE)

    print(f"iou1 = {compute_iou(otsu1, gt1)} \niou2 = {compute_iou(otsu2, gt2)}")

    masks = {
        "Manual – uniform": (manual1, img1_gt),
        "Otsu – uniform":   (otsu1,   img1_gt),
        "Manual – uneven":  (manual2, img2_gt),
        "Otsu – uneven":    (otsu2,   img2_gt),
    }


    odd_windows = [51, 121]

    adapt = {}

    for window in odd_windows: 
        adapt[window] = cv2.adaptiveThreshold(gray_imgs[1], 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, blockSize=window , C=5)

    for window, pred in adapt.items():
        masks[f"Adaptive w={window} – uneven"] = (pred, img2_gt)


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

    print(f"{'Mask':<26} {'IoU':>6} {'#CC pred':>9} {'#CC GT':>7}")
    for name, (pred, gt) in masks.items():
        print(f"{name:<26} {compute_iou(pred, gt):>6.3f} "
              f"{count_components(pred):>9} {count_components(gt):>7}")

if __name__ == "__main__":
    main()