import cv2
import numpy as np
import matplotlib.pyplot as plt

# Phase 5: Histogram Processing
img_gray = cv2.imread('../images/input/input.jpg', cv2.IMREAD_GRAYSCALE)

# Histogram Equalization
img_equ = cv2.equalizeHist(img_gray)

# Plotting Comparison
plt.figure(figsize=(10,5))
plt.subplot(121)
plt.hist(img_gray.ravel(), 256, [0,256])
plt.title('Original Histogram')
plt.subplot(122)
plt.hist(img_equ.ravel(), 256, [0,256])
plt.title('Equalized Histogram')
plt.show()

plt.figure(figsize=(10,4))
plt.subplot(121), plt.imshow(img_gray, cmap='gray'), plt.title('Original')
plt.subplot(122), plt.imshow(img_equ, cmap='gray'), plt.title('Equalized')
plt.show()

