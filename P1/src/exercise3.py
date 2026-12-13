"""Exercise 3: resize a picture, save it and display it."""

import cv2
import numpy as np
import matplotlib.pyplot as plt

IMG_PATH = "./data/pic.png"
OUTPUT_PATH = "./data/resized_img.png"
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


def show_image(img):
    """Display a BGR image with matplotlib (converted to RGB)."""
    # Convert opencv BGR to RGB
    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    plt.imshow(rgb_img)
    plt.title(f"Resized img {rgb_img.shape}")
    plt.axis("off")
    plt.show()


def main():
    try:
        img = load_image(IMG_PATH)
        resized_img = resize_image(img, TARGET_SIZE)

        cv2.imwrite(OUTPUT_PATH, resized_img)

        show_image(resized_img)

    except FileNotFoundError as e:
        print(e)


if __name__ == "__main__":
    main()
