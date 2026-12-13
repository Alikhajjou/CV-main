"""Exercise 5: grayscale, Gaussian blur and Canny edge detection."""

import cv2
import numpy as np
import matplotlib.pyplot as plt

IMG_PATH = "./data/pic.png"
OUTPUT_PATH = "./data/ex5.png"
TARGET_SIZE = (448, 336)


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


def process_image(resized_img):
    """Return the grayscale, blurred and edge images."""
    # Convert opencv BGR to RGB, then RGB to GRAY
    rgb_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2RGB)

    gray_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    blured_img = cv2.GaussianBlur(gray_img, (5, 5), 0)
    edges = cv2.Canny(blured_img, 50, 150)

    return gray_img, blured_img, edges


def plot_images(my_images, output_path):
    """Show the images side by side and save the figure."""
    fig, axes = plt.subplots(1, len(my_images), figsize=(15, 5))

    for i, item in enumerate(my_images):
        axes[i].imshow(item["image"], cmap="gray")
        axes[i].set_title(item["name"])
        axes[i].axis("off")

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.tight_layout()
    plt.show()


def main():
    try:
        img = load_image(IMG_PATH)
        resized_img = resize_image(img, TARGET_SIZE)

        gray_img, blured_img, edges = process_image(resized_img)

        my_images = [
            {"image": gray_img, "name": "Gray Image"},
            {"image": edges, "name": "Edged Image"},
            {"image": blured_img, "name": "Blured Image"},
        ]

        plot_images(my_images, OUTPUT_PATH)

    except FileNotFoundError as e:
        print(e)


if __name__ == "__main__":
    main()
