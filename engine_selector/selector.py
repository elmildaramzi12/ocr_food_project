import cv2
import numpy as np

def is_flat_surface(image):
    edges = cv2.Canny(image, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    return edge_density < 0.1

def get_contrast(image):
    return image.std()

def select_engine(processed_image):
    contrast = get_contrast(processed_image)
    flat = is_flat_surface(processed_image)

    if contrast > 50 and flat:
        return "tesseract"
    else:
        return "google_vision"