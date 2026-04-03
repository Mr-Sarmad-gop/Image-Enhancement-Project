import cv2
import numpy as np
import matplotlib.pyplot as plt

# Phase 1: Image Acquisition
# 1. Load Image
img_bgr = cv2.imread('../images/input/input.jpg')
if img_bgr is None:
    print("Error loading image. Check path.")
else:
    img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 2. Analysis
    print(f"Resolution: {img_gray.shape}")
    print(f"Data Type: {img_gray.dtype}")
    print(f"Partial Matrix (Top 5x5):\\n{img_gray[:5, :5]}")

    plt.imshow(img_gray, cmap='gray')
    plt.title("Original Grayscale")
    plt.show()

