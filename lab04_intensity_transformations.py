import cv2
import numpy as np
import matplotlib.pyplot as plt

# Phase 4: Intensity Transformations
img_gray = cv2.imread('../images/input/input.jpg', cv2.IMREAD_GRAYSCALE)

# Gamma Correction (Gamma = 0.5 for brightening)
gamma = 0.5
img_gamma = np.array(255 * (img_gray / 255) ** gamma, dtype='uint8')

# Log Transformation
c = 255 / np.log(1 + np.max(img_gray))
img_log = c * (np.log(img_gray + 1))
img_log = np.array(img_log, dtype='uint8')

plt.figure(figsize=(12,4))
plt.subplot(131), plt.imshow(img_gray, cmap='gray'), plt.title('Original')
plt.subplot(132), plt.imshow(img_gamma, cmap='gray'), plt.title('Gamma (0.5)')
plt.subplot(133), plt.imshow(img_log, cmap='gray'), plt.title('Log Transform')
plt.show()

