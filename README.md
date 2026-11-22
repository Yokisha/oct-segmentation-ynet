# OCT Retinal Segmentation: U-Net, U-Net++ and Y-Net

Segmentation of diabetic macular edema (DME) and intraretinal fluid (IRF) regions in OCT B-scans with U-Net, U-Net++ and a dual-decoder Y-Net. This repository contains the preprocessing scripts, the training and evaluation notebooks and the shared training code.

## Paper

Pyakurel, D., Poudel, Y., Prasai, S., Acharya, S., Shrestha, T., & Rauniyar, A. K. (2026). Comparative Study On Optical Coherence Tomography (OCT) Retinal Disease Segmentation. Journal of Hillside College of Engineering, 1(1), 115-133. https://doi.org/10.3126/jhce.v1i1.100223

## My contribution

Second author. I proposed the idea, designed the dual-decoder Y-Net variant, wrote most of the code and did the segmentation annotation, with friends helping on part of the CVAT annotation.

## Dataset

Images come from the Retinal OCT Image Classification - C8 dataset by Obuli Sai Naren (Kaggle, 2021): https://www.kaggle.com/datasets/obulisainaren/retinal-oct-c8. The paper reports 400 DME-positive images annotated at pixel level in CVAT. The images are not included in this repository. The CVAT annotation exports for the DME and IRF classes are `preprocessing/instances_default.json` and `preprocessing/instances_default_2.json`.

## Repository layout

- `preprocessing/`: `resize.py`, `mask.py`, `augmentation.py` and the CVAT annotation exports
- `oct_training_common.py`: dataset class, grouped train/validation/test split and training utilities
- `Y-NET.ipynb`, `U-NET.ipynb`, `U-NET++.ipynb`: training notebooks for the three models
- `ema.ipynb`: training notebook for the `_ema` checkpoints
- `EVALUATE-ALL-MODELS.ipynb`: evaluation of the three models
- `conversion-mask.ipynb`: mask conversion
- `history.json`, `unet_training_curves.png`: saved training history and curves
- `results/splits_seed42.json`: the saved train/validation/test split

## Preprocessing

- `resize.py` resizes images to 512x512, keeping the aspect ratio and padding with black. It reads `preprocessing/Dataset` and writes `preprocessing/Dataset_resized`.
- `mask.py` converts the CVAT COCO polygon annotations (classes DME and IRF) into colour masks, drawn at the width and height stored in the annotation files.
- `augmentation.py` reads `preprocessing/images` and `preprocessing/masks` and writes every original plus 12 augmented copies (flips, rotation, affine, brightness and contrast) to `augmented_images` and `augmented_masks`. Images and masks must have the same dimensions.

## Data split

`oct_training_common.py` splits with `GroupShuffleSplit` (seed 42, train 0.7, validation 0.15, test 0.15). An image and its `_augN` copies share one group, and `assert_no_group_leakage` checks that no group appears in two splits.

The training notebooks read `augmented_images/` and `augmented_masks/` from the repository root and write to `artifacts/`. Move or copy `preprocessing/augmented_images` and `preprocessing/augmented_masks` to the repository root before training.

## Differences from the paper

The pipeline in this repository is not identical to the one in the paper. The paper resized images to 256x256, split the 400 images 280/60/60 before augmentation and augmented only the training split to about 2,500 images. Here `resize.py` targets 512x512 and `augmentation.py` augments every image in its input folder, and the grouped split is made afterwards, so the validation and test splits contain augmented copies of the images held out for them.

## Results

Paper, Table 1 (validation set, 256x256, single run per model):

| Model | F1 | IoU |
|---|---|---|
| U-Net | 0.8246 | 0.7599 |
| U-Net++ | 0.8432 | 0.7925 |
| Y-Net | 0.8651 | 0.8142 |

Output of `EVALUATE-ALL-MODELS.ipynb` in this repository (single run per model):

```
=================================================================
  FINAL SUMMARY
=================================================================

  VAL:
    U-Net    -> Loss: 0.3475 | F1: 0.7824 | IoU: 0.6436 | Acc: 0.9770
    U-Net++  -> Loss: 0.3447 | F1: 0.8049 | IoU: 0.6743 | Acc: 0.9789
    Y-Net    -> Loss: 0.3483 | F1: 0.7905 | IoU: 0.6552 | Acc: 0.9774

  TEST:
    U-Net    -> Loss: 0.3442 | F1: 0.8038 | IoU: 0.6719 | Acc: 0.9810
    U-Net++  -> Loss: 0.3419 | F1: 0.8153 | IoU: 0.6882 | Acc: 0.9820
    Y-Net    -> Loss: 0.3456 | F1: 0.8100 | IoU: 0.6809 | Acc: 0.9812

  Best Val  IoU : U-Net++  (0.6743)
  Best Test IoU : U-Net++ (0.6882)

  Evaluation finished without any retraining.
=================================================================
```

The numbers produced by this repository's pipeline differ from the paper's Table 1, and the ranking of the models differs. They come from different preprocessing, split and checkpoints and should not be read as a reproduction of the paper.

## Setup

```
pip install -r requirements.txt
```

The dataset and trained weights are not included. Download the images, annotate or reuse the exports in `preprocessing/`, then run the preprocessing scripts and the notebooks.

## Weights

Checkpoints are not stored in Git. They are hosted at WEIGHTS_URL in two folders: `backend/` holds the `best_*_production.pth` files loaded by the web interface, and `training/` holds the `best_*_production_ema.pth` files from the training folder. The two sets contain different trained weights.

## Related

The web interface that serves these models is in the `medscan-ai-interface` repository.

## License

MIT, see `LICENSE`.
