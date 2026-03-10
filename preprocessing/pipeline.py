import cv2
import numpy as np

def assess_quality(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return gray.std()

def preprocess(image_path):
    image = cv2.imread(image_path)
    quality = assess_quality(image)
    steps_applied = []

    # Always grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    steps_applied.append("grayscale")

    if quality < 50:  # low quality image
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        steps_applied.append("contrast_enhancement")

        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        steps_applied.append("noise_reduction")

        gray = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 11, 2
        )
        steps_applied.append("adaptive_threshold")

    else:  # good quality image
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        steps_applied.append("contrast_enhancement")

    # Always scale
    scale = 2.0
    width = int(gray.shape[1] * scale)
    height = int(gray.shape[0] * scale)
    gray = cv2.resize(gray, (width, height))
    steps_applied.append("resolution_scaling")

    return gray, steps_applied