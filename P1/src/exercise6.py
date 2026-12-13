"""Exercise 6: Gaussian and Laplacian image pyramids."""

import cv2
import numpy as np
import matplotlib.pyplot as plt

IMG_PATH = "./data/pic.png"
OUTPUT_PATH = "./data/ex6.png"
TARGET_SIZE = (448, 336)
PYRAMID_LEVELS = 4


def load_image(path):
    """Read an image from disk, raising if it does not exist."""
    img = cv2.imread(path)

    if img is None:
        raise FileNotFoundError(f"Source {path} does not exist.")

    print(f"Original image dimension is: {img.shape}")
    return img


def resize_image(img, size):
    """Resize the image to the given (width, height)."""
    resized_img = cv2.resize(img, size)
    print(f"Resized image dimension is: {resized_img.shape}")
    return resized_img


def build_gaussian_pyramid(image, levels):
    """Repeatedly downsample the image with pyrDown."""
    gaussian_pyramid = [image]

    for _ in range(levels):
        gaussian_pyramid.append(cv2.pyrDown(gaussian_pyramid[-1]))

    return gaussian_pyramid


def build_laplacian_pyramid(gaussian_pyramid):
    """Each level is G[i] minus the upsampled G[i + 1]; the last is G[-1]."""
    laplacian_pyramid = []

    for i in range(len(gaussian_pyramid) - 1):
        current = gaussian_pyramid[i]
        dstsize = (current.shape[1], current.shape[0])
        upsampled = cv2.pyrUp(np.float32(gaussian_pyramid[i + 1]), dstsize=dstsize)
        laplacian_pyramid.append(cv2.subtract(np.float32(current), upsampled))

    laplacian_pyramid.append(gaussian_pyramid[-1])
    return laplacian_pyramid


def plot_pyramids(gaussian_pyramid, laplacian_pyramid, output_path):
    """Gaussian pyramid on the top row, Laplacian on the bottom row."""
    fig, axes = plt.subplots(2, len(gaussian_pyramid), figsize=(15, 7))

    # Gaussian pyramid (top row)
    for i, ax in enumerate(axes[0]):
        ax.imshow(gaussian_pyramid[i], cmap="gray")
        ax.set_title(f"Gaussian G{i}")
        ax.axis("off")

    # Laplacian pyramid (bottom row)
    for i, ax in enumerate(axes[1]):
        normalized = cv2.normalize(
            laplacian_pyramid[i], None, 0, 255, cv2.NORM_MINMAX
        )
        ax.imshow(normalized, cmap="gray")
        ax.set_title(f"Laplacian L{i}")
        ax.axis("off")

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.tight_layout()
    plt.show()


def main():
    try:
        img = load_image(IMG_PATH)
        resized_img = resize_image(img, TARGET_SIZE)

        # Convert opencv BGR to GRAY
        gray_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)

        gaussian_pyramid = build_gaussian_pyramid(gray_img, PYRAMID_LEVELS)
        laplacian_pyramid = build_laplacian_pyramid(gaussian_pyramid)

        plot_pyramids(gaussian_pyramid, laplacian_pyramid, OUTPUT_PATH)

    except FileNotFoundError as e:
        print(e)


if __name__ == "__main__":
    main()
