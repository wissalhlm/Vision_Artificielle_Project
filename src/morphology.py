
import cv2
import numpy as np


def apply_erosion(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.erode(image, kernel, iterations=iterations)


def apply_dilation(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.dilate(image, kernel, iterations=iterations)


def apply_opening(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(
        image, cv2.MORPH_OPEN, kernel, iterations=iterations
    )


def apply_closing(image, kernel_size=3, iterations=1):
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    return cv2.morphologyEx(
        image, cv2.MORPH_CLOSE, kernel, iterations=iterations
    )


def clean_binary_image(image, kernel_size=3):
    return apply_opening(image, kernel_size)
