import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TARGET_SIZE = (512, 512)
INPUT_DIR = os.path.join(BASE_DIR, "Dataset")
OUTPUT_DIR = os.path.join(BASE_DIR, "Dataset_resized")
HISTOGRAM_PATH = os.path.join(BASE_DIR, "histogram_final.png")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(HISTOGRAM_PATH), exist_ok=True)

def resize_with_padding(img, target_size):
    h, w = img.shape[:2]
    scale = min(target_size[0]/w, target_size[1]/h)
    new_w, new_h = int(w*scale), int(h*scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    padded = np.zeros((target_size[1], target_size[0], 3), dtype=np.uint8)
    x_offset = (target_size[0] - new_w) // 2
    y_offset = (target_size[1] - new_h) // 2
    padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return padded

def compute_histogram(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
    hist = hist.flatten() / hist.sum()
    return hist

images = sorted(os.listdir(INPUT_DIR))
all_hist_before = np.zeros(256)
all_hist_after = np.zeros(256)
count = 0

for img_file in images:
    img_path = os.path.join(INPUT_DIR, img_file)
    try:
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    except:
        print(f"Skipped {img_file}")
        continue

    all_hist_before += compute_histogram(image)

    resized = resize_with_padding(image, TARGET_SIZE)

    output_path = os.path.join(OUTPUT_DIR, os.path.splitext(img_file)[0] + ".png")
    cv2.imwrite(output_path, cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))

    all_hist_after += compute_histogram(resized)
    count += 1
    print(f"Processed {count}/{len(images)} images")

all_hist_before /= count
all_hist_after /= count


plt.figure(figsize=(12, 6))
plt.plot(all_hist_before, color='tab:orange', linewidth=2, label='Before Resizing')
plt.plot(all_hist_after, color='tab:green', linewidth=2, label='After Resizing')

plt.grid(True, linestyle='--', alpha=0.5)
plt.xlim(0, 255)
plt.xticks(fontsize=12)
plt.yticks(fontsize=12)
plt.xlabel('Pixel Intensity (0-255)', fontsize=14)
plt.ylabel('Normalized Frequency', fontsize=14)
plt.title('Pixel Intensity Distribution Before and After Resizing', fontsize=16)
plt.legend(fontsize=12, loc='upper right')

plt.tight_layout()
plt.savefig(HISTOGRAM_PATH, dpi=300)
plt.show()
