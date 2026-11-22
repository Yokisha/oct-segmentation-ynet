import json
import os
from PIL import Image, ImageDraw

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

coco_json_paths = [
    os.path.join(BASE_DIR, "instances_default.json"),
    os.path.join(BASE_DIR, "instances_default_2.json")
]

output_folder = os.path.join(BASE_DIR, "masks")
os.makedirs(output_folder, exist_ok=True)

class_colors = {
    "DME": (255, 0, 0),
    "IRF": (0, 255, 255)
}

for coco_json_path in coco_json_paths:

    print(f"\nProcessing: {coco_json_path}")

    with open(coco_json_path, "r") as f:
        coco = json.load(f)

    images_dict = {img['id']: img for img in coco['images']}

    ann_dict = {}
    for ann in coco['annotations']:
        ann_dict.setdefault(ann['image_id'], []).append(ann)

    cat_map = {cat['id']: cat['name'] for cat in coco['categories']}

    for image_id, anns in ann_dict.items():

        img_info = images_dict[image_id]
        height = img_info['height']
        width = img_info['width']

        merged_mask = Image.new("RGB", (width, height), (0, 0, 0))

        for ann in anns:

            class_name = cat_map[ann['category_id']]

            if class_name not in class_colors:
                continue

            color = class_colors[class_name]

            if isinstance(ann['segmentation'], list):

                for poly in ann['segmentation']:

                    if len(poly) < 6:
                        x = int(round(poly[0]))
                        y = int(round(poly[1]))
                        merged_mask.putpixel((x, y), color)

                    else:
                        points = [
                            (poly[i], poly[i+1])
                            for i in range(0, len(poly), 2)
                        ]

                        temp_mask = Image.new("RGB", (width, height), (0, 0, 0))
                        ImageDraw.Draw(temp_mask).polygon(points, fill=color)

                        merged_mask = Image.composite(
                            temp_mask,
                            merged_mask,
                            temp_mask.convert("L")
                        )

        output_path = os.path.join(output_folder, img_info['file_name'])
        merged_mask.save(output_path)

        print(f"Saved: {output_path}")

print("\nAll masks saved with original PNG names!")
