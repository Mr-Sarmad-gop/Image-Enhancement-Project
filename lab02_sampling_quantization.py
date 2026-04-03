import cv2
import numpy as np
import matplotlib.pyplot as plt

# Phase 2: Sampling & Quantization
img_gray = cv2.imread('../images/input/input.jpg', cv2.IMREAD_GRAYSCALE)

# Down-sampling Example (0.5 scale)
height, width = img_gray.shape
new_width = int(width * 0.5)
new_height = int(height * 0.5)
img_down = cv2.resize(img_gray, (new_width, new_height), interpolation=cv2.INTER_LINEAR)

# Quantization (Reducing to 2-bit / 4 levels)
bits = 2
levels = 2**bits
interval = 256 / levels
img_quant = (np.floor(img_gray / interval) * interval).astype(np.uint8)

plt.figure(figsize=(10,5))
plt.subplot(131), plt.imshow(img_gray, cmap='gray'), plt.title('Original')
plt.subplot(132), plt.imshow(img_down, cmap='gray'), plt.title('Down-sampled')
plt.subplot(133), plt.imshow(img_quant, cmap='gray'), plt.title('Quantized (2-bit)')
plt.show()

