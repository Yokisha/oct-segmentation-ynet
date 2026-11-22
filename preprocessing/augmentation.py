import os
import cv2
import numpy as np
import random
import albumentations as A
import matplotlib.pyplot as plt

random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGE_DIR = os.path.join(BASE_DIR, "images")
MASK_DIR = os.path.join(BASE_DIR, "masks")
AUG_IMAGE_DIR = os.path.join(BASE_DIR, "augmented_images")
AUG_MASK_DIR = os.path.join(BASE_DIR, "augmented_masks")

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif")
TARGET_TOTAL = 2500
AUG_PER_IMAGE = 12

os.makedirs(AUG_IMAGE_DIR, exist_ok=True)
os.makedirs(AUG_MASK_DIR, exist_ok=True)

transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Rotate(limit=15, border_mode=cv2.BORDER_REFLECT_101, p=0.7),
    A.Affine(translate_percent=0.05, scale=(0.9, 1.1),
             border_mode=cv2.BORDER_REFLECT_101, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.1,
                               contrast_limit=0.1, p=0.5),
], additional_targets={"mask": "mask"})

images = sorted([f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(VALID_EXTENSIONS)])
if len(images) == 0:
    raise ValueError("No images found in images folder")
print(f"Found {len(images)} original images")

augmented_count = 0

for img_file in images:
    img_path = os.path.join(IMAGE_DIR, img_file)
    mask_path = os.path.join(MASK_DIR, img_file)

    image = cv2.imread(img_path)
    if image is None:
        continue
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
    else:
        print(f"Mask missing for {img_file}")
        continue

    cv2.imwrite(os.path.join(AUG_IMAGE_DIR, img_file),
                cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(AUG_MASK_DIR, img_file), mask)
    augmented_count += 1

    for i in range(AUG_PER_IMAGE):
        augmented = transform(image=image, mask=mask)
        aug_img = augmented["image"]
        aug_mask = augmented["mask"]

        aug_name = f"{os.path.splitext(img_file)[0]}_aug{i}.png"
        cv2.imwrite(os.path.join(AUG_IMAGE_DIR, aug_name),
                    cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(AUG_MASK_DIR, aug_name), aug_mask)
        augmented_count += 1

print(f"After base augmentation: {augmented_count}")

while augmented_count < TARGET_TOTAL:
    img_file = random.choice(images)
    img_path = os.path.join(IMAGE_DIR, img_file)
    mask_path = os.path.join(MASK_DIR, img_file)

    image = cv2.imread(img_path)
    if image is None or not os.path.exists(mask_path):
        continue

    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    augmented = transform(image=image, mask=mask)
    aug_img = augmented["image"]
    aug_mask = augmented["mask"]

    aug_name = f"extra_aug_{augmented_count}.png"
    cv2.imwrite(os.path.join(AUG_IMAGE_DIR, aug_name),
                cv2.cvtColor(aug_img, cv2.COLOR_RGB2BGR))
    cv2.imwrite(os.path.join(AUG_MASK_DIR, aug_name), aug_mask)
    augmented_count += 1

    if augmented_count % 100 == 0:
        print(f"{augmented_count}/{TARGET_TOTAL} created")

print(f"\nDONE! Exactly {augmented_count} images generated.")

print("\nCollecting pixel data for histogram...")

image_pixels = []
mask_pixels = []

for file in os.listdir(AUG_IMAGE_DIR):
    if file.lower().endswith(VALID_EXTENSIONS):
        img = cv2.imread(os.path.join(AUG_IMAGE_DIR, file), cv2.IMREAD_GRAYSCALE)
        if img is not None:
            image_pixels += img.ravel().tolist()

for file in os.listdir(AUG_MASK_DIR):
    if file.lower().endswith(VALID_EXTENSIONS):
        mask = cv2.imread(os.path.join(AUG_MASK_DIR, file), cv2.IMREAD_GRAYSCALE)
        if mask is not None:
            mask_pixels += mask.ravel().tolist()

plt.figure(figsize=(12, 6))
plt.hist(image_pixels, bins=256, color='blue', alpha=0.6, label='Images')
plt.hist(mask_pixels, bins=256, color='orange', alpha=0.6, label='Masks')
plt.xlabel("Pixel Intensity (0-255)")
plt.ylabel("Frequency")
plt.title("Pixel Intensity Distribution - Images vs Masks")
plt.xlim(0, 255)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

print("\nPixel analysis complete.")
