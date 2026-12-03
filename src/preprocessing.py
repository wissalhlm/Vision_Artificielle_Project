
import cv2
from pathlib import Path


def load_image(image_path):
    """Load the original image."""
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    return image


def convert_to_grayscale(image):
    """Convert image to grayscale."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(gray_image, kernel_size=(5, 5)):
    """Reduce noise using Gaussian Blur."""
    return cv2.GaussianBlur(gray_image, kernel_size, 0)


def apply_global_threshold(blurred_image, threshold_value=120):
    """Apply Global Thresholding."""
    _, binary = cv2.threshold(
        blurred_image,
        threshold_value,
        255,
        cv2.THRESH_BINARY
    )
    return binary


def apply_otsu_threshold(blurred_image):
    """Apply Otsu Thresholding."""
    otsu_value, binary = cv2.threshold(
        blurred_image,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return otsu_value, binary


def preprocess_image(image_path):
    """Execute the complete preprocessing pipeline."""

    original = load_image(image_path)
    gray = convert_to_grayscale(original)
    blurred = apply_gaussian_blur(gray)

    binary_global = apply_global_threshold(blurred)

    otsu_value, binary_otsu = apply_otsu_threshold(blurred)

    return {
        "original": original,
        "gray": gray,
        "blurred": blurred,
        "binary_global": binary_global,
        "otsu_value": otsu_value,
        "binary_otsu": binary_otsu
    }


if __name__ == "__main__":

    project_dir = Path(__file__).resolve().parent.parent

    image_path = project_dir / "dataset" / "coins.png"
    results_dir = project_dir / "results"
    results_dir.mkdir(exist_ok=True)

    results = preprocess_image(image_path)

    cv2.imwrite(
        str(results_dir / "coins_binary_global.png"),
        results["binary_global"]
    )

    cv2.imwrite(
        str(results_dir / "coins_binary_otsu.png"),
        results["binary_otsu"]
    )

    print("Preprocessing completed successfully!")
    print("Otsu threshold:", results["otsu_value"])
