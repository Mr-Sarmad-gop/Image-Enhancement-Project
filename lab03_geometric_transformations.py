import cv2
import numpy as np
import matplotlib.pyplot as plt

# Phase 3: Geometric Transformations
img_gray = cv2.imread('../images/input/input.jpg', cv2.IMREAD_GRAYSCALE)
rows, cols = img_gray.shape

# Rotation 45 degrees
M = cv2.getRotationMatrix2D((cols/2, rows/2), 45, 1)
img_rotated = cv2.warpAffine(img_gray, M, (cols, rows))

# Inverse: Rotate back -45 degrees
M_inv = cv2.getRotationMatrix2D((cols/2, rows/2), -45, 1)
img_restored = cv2.warpAffine(img_rotated, M_inv, (cols, rows))

plt.figure(figsize=(12,4))
plt.subplot(131), plt.imshow(img_gray, cmap='gray'), plt.title('Original')
plt.subplot(132), plt.imshow(img_rotated, cmap='gray'), plt.title('Rotated 45°')
plt.subplot(133), plt.imshow(img_restored, cmap='gray'), plt.title('Restored')
plt.show()

