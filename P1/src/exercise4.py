"""Exercise 4: Gabor filter bank with three parameter configurations."""

import cv2
import numpy as np
import matplotlib.pyplot as plt

IMG_PATH = "./data/pic.png"
TARGET_SIZE = (448, 336)

# Four orientations: 0, 45, 90 and 135 degrees
ORIENTATIONS = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]

PARAMETER_SETS = [
    {
        "name": "Configuration 1",
        "ksize": 21,
        "sigma": 4.0,
        "lambd": 10.0,
        "gamma": 0.5,
    },
    {
        "name": "Configuration 2",
        "ksize": 31,
        "sigma": 6.0,
        "lambd": 15.0,
        "gamma": 0.5,
    },
    {
        "name": "Configuration 3",
        "ksize": 41,
        "sigma": 8.0,
        "lambd": 20.0,
        "gamma": 0.8,
    },
]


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


def apply_gabor_filters(image, ksize, sigma, lambd, gamma, psi=0):
    """Filter the image at every orientation and combine by per-pixel max."""
    responses = []
    for theta in ORIENTATIONS:
        # Create Gabor kernel
        kernel = cv2.getGaborKernel(
            (ksize, ksize),
            sigma,
            theta,
            lambd,
            gamma,
            psi,
            ktype=cv2.CV_32F,
        )
        # Apply filter to image
        filtered = cv2.filter2D(image, cv2.CV_32F, kernel)
        # Store absolute response
        responses.append(np.abs(filtered))

    # Combine orientations using maximum response per pixel
    combined = np.maximum.reduce(responses)
    return combined, responses


def run_gabor_configurations(gray_img, parameter_sets):
    """Run the Gabor filter bank for each configuration."""
    gabor_results = {}

    for params in parameter_sets:
        combined, responses = apply_gabor_filters(
            gray_img,
            params["ksize"],
            params["sigma"],
            params["lambd"],
            params["gamma"],
        )
        gabor_results[params["name"]] = combined

    print("All three Gabor configurations completed!")
    return gabor_results


def plot_results(gabor_results):
    """Show each combined Gabor response side by side."""
    fig, axes = plt.subplots(1, len(gabor_results), figsize=(15, 5))

    for i, (name, image) in enumerate(gabor_results.items()):
        axes[i].imshow(image, cmap="gray")
        axes[i].set_title(name)
        axes[i].axis("off")

    plt.tight_layout()
    plt.show()


def main():
    try:
        img = load_image(IMG_PATH)
        resized_img = resize_image(img, TARGET_SIZE)

        # Convert opencv BGR to GRAY
        gray_img = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)

        gabor_results = run_gabor_configurations(gray_img, PARAMETER_SETS)
        plot_results(gabor_results)

    except FileNotFoundError as e:
        print(e)


if __name__ == "__main__":
    main()
