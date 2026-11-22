from __future__ import annotations

import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True


@dataclass(frozen=True)
class TrainConfig:
    image_size: int = 256
    num_classes: int = 3
    batch_size: int = 8
    epochs: int = 50
    learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    patience: int = 12
    num_workers: int = 0
    grad_clip_norm: float = 1.0
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42


def project_paths(project_root: Path) -> Dict[str, Path]:
    return {
        "images": project_root / "augmented_images",
        "masks": project_root / "augmented_masks",
        "final_masks": project_root / "final_masks_converted",
        "artifacts": project_root / "artifacts",
    }


def _file_map(directory: Path, extensions: Sequence[str]) -> Dict[str, str]:
    return {
        f.stem.lower().strip(): f.name
        for f in directory.iterdir()
        if f.is_file() and f.suffix.lower() in extensions
    }


def discover_pairs(image_dir: Path, mask_dir: Path) -> List[Tuple[str, str]]:
    img_files = _file_map(image_dir, (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
    mask_files = _file_map(mask_dir, (".npy", ".png", ".jpg", ".jpeg"))

    pairs: List[Tuple[str, str]] = []
    for key, img_file in img_files.items():
        if key in mask_files:
            pairs.append((img_file, mask_files[key]))

    if not pairs:
        raise RuntimeError("No image/mask pairs were discovered. Check dataset folders.")
    return sorted(pairs)


def group_key_from_filename(filename: str) -> str:
    stem = Path(filename).stem.lower().strip()
    stem = re.sub(r"_aug\d+$", "", stem)
    return stem


def grouped_train_val_test_split(
    pairs: Sequence[Tuple[str, str]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    random_seed: int = 42,
) -> Dict[str, List[Tuple[str, str]]]:
    total = train_ratio + val_ratio + test_ratio
    if not np.isclose(total, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    groups = np.array([group_key_from_filename(img) for img, _ in pairs])
    items = np.array(pairs, dtype=object)

    holdout_ratio = val_ratio + test_ratio
    outer_splitter = GroupShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=random_seed)
    train_idx, holdout_idx = next(outer_splitter.split(items, groups=groups))

    holdout_items = items[holdout_idx]
    holdout_groups = groups[holdout_idx]

    test_share_in_holdout = test_ratio / holdout_ratio
    inner_splitter = GroupShuffleSplit(n_splits=1, test_size=test_share_in_holdout, random_state=random_seed)
    val_idx, test_idx = next(inner_splitter.split(holdout_items, groups=holdout_groups))

    return {
        "train": items[train_idx].tolist(),
        "val": holdout_items[val_idx].tolist(),
        "test": holdout_items[test_idx].tolist(),
    }


def assert_no_group_leakage(splits: Dict[str, Sequence[Tuple[str, str]]]) -> None:
    split_groups = {}
    for split_name, split_pairs in splits.items():
        split_groups[split_name] = {group_key_from_filename(img) for img, _ in split_pairs}

    overlaps = []
    names = list(split_groups.keys())
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = split_groups[left] & split_groups[right]
            if overlap:
                overlaps.append((left, right, sorted(overlap)[:5]))

    if overlaps:
        detail = "; ".join([f"{a}-{b}: {g}" for a, b, g in overlaps])
        raise RuntimeError(f"Group leakage detected across splits: {detail}")


def write_split_manifest(path: Path, splits: Dict[str, Sequence[Tuple[str, str]]], seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": seed,
        "counts": {k: len(v) for k, v in splits.items()},
        "splits": {
            k: [{"image": img, "mask": mask, "group": group_key_from_filename(img)} for img, mask in v]
            for k, v in splits.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


class OCTPathologyDataset(Dataset):
    def __init__(self, image_dir: Path, mask_dir: Path, pairs: Sequence[Tuple[str, str]], image_size: int = 256):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.pairs = list(pairs)
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.pairs)

    @staticmethod
    def _remap_grayscale(mask: np.ndarray) -> np.ndarray:
        out = np.zeros_like(mask, dtype=np.uint8)
        unique_values = np.unique(mask)

        if set(unique_values.tolist()).issubset({0, 1, 2}):
            return mask.astype(np.uint8)

        if 125 in unique_values or 255 in unique_values:
            out[mask == 125] = 1
            out[mask == 255] = 2
            return out

        value_to_class = {
            22: 2,
            111: 1,
            132: 1,
            125: 1,
            158: 1,
            164: 1,
        }
        for value, cls in value_to_class.items():
            out[mask == value] = cls

        out[(mask > 0) & (out == 0)] = 1
        return out

    def _load_mask(self, path: Path) -> torch.Tensor:
        if path.suffix.lower() == ".npy":
            if not path.exists():
                raise FileNotFoundError(f"Mask file not found: {path}")
            mask_raw = np.load(str(path), allow_pickle=True)
            mask_final = _mask_to_class_map(mask_raw, image_size=self.image_size)
        else:
            mask_raw = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if mask_raw is None:
                raise ValueError(f"Failed to read mask image: {path}")
            mask_resized = cv2.resize(mask_raw, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
            mask_final = self._remap_grayscale(mask_resized)

        return torch.from_numpy(mask_final).long()

    def __getitem__(self, index: int):
        image_name, mask_name = self.pairs[index]

        try:
            image_path = self.image_dir / image_name
            image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"Failed to read image file: {image_path}")

            image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
            image = image.astype(np.float32) / 255.0
            image_tensor = torch.from_numpy(image).unsqueeze(0)

            mask_tensor = self._load_mask(self.mask_dir / mask_name)
            return image_tensor, mask_tensor, image_name
        except Exception as exc:
            raise RuntimeError(
                f"Dataset error at index={index}, image='{image_name}', mask='{mask_name}'"
            ) from exc


def _mask_to_class_map(mask_raw: np.ndarray, image_size: int | None = None) -> np.ndarray:
    if isinstance(mask_raw, np.ndarray) and mask_raw.ndim == 0:
        mask_raw = mask_raw.item()
    if not isinstance(mask_raw, np.ndarray):
        mask_raw = np.array(mask_raw)

    if mask_raw.ndim == 3 and mask_raw.shape[0] in (2, 3):
        mask_raw = np.transpose(mask_raw, (1, 2, 0))

    if image_size is not None:
        mask_raw = cv2.resize(mask_raw.astype(np.float32), (image_size, image_size), interpolation=cv2.INTER_NEAREST)

    if mask_raw.ndim == 3:
        class_map = np.zeros(mask_raw.shape[:2], dtype=np.uint8)
        class_map[mask_raw[..., 0] > 0] = 1
        class_map[mask_raw[..., 1] > 0] = 2
        return class_map

    return OCTPathologyDataset._remap_grayscale(mask_raw.astype(np.uint8))


def create_dataloaders(
    train_dataset: Dataset,
    val_dataset: Dataset,
    test_dataset: Dataset,
    batch_size: int,
    num_workers: int,
    device: torch.device,
):
    requested_workers = max(0, int(num_workers))
    is_windows_notebook = os.name == "nt" and "ipykernel" in sys.modules
    effective_workers = 0 if is_windows_notebook else requested_workers

    if is_windows_notebook and requested_workers > 0:
        print(
            f"[DataLoader] Windows/Jupyter detected; overriding num_workers={requested_workers} to 0 for stability."
        )

    pin_memory = device.type == "cuda"
    train_persistent_workers = effective_workers > 0

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=effective_workers,
        pin_memory=pin_memory,
        persistent_workers=train_persistent_workers,
    )

    eval_workers = 0
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=eval_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=eval_workers,
        pin_memory=pin_memory,
        persistent_workers=False,
    )

    return train_loader, val_loader, test_loader


class MetricTracker:
    def __init__(self, num_classes: int, device: torch.device):
        self.num_classes = num_classes
        self.device = device
        self.reset()

    def reset(self) -> None:
        self.tp = torch.zeros(self.num_classes, device=self.device)
        self.fp = torch.zeros(self.num_classes, device=self.device)
        self.fn = torch.zeros(self.num_classes, device=self.device)
        self.tn = torch.zeros(self.num_classes, device=self.device)

    @torch.no_grad()
    def update(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        for cls in range(self.num_classes):
            p = preds == cls
            t = targets == cls
            self.tp[cls] += (p & t).sum()
            self.fp[cls] += (p & ~t).sum()
            self.fn[cls] += (~p & t).sum()
            self.tn[cls] += (~p & ~t).sum()

    def compute(self) -> Dict[str, float]:
        precision = self.tp / (self.tp + self.fp + 1e-7)
        recall = self.tp / (self.tp + self.fn + 1e-7)
        f1 = 2 * self.tp / (2 * self.tp + self.fp + self.fn + 1e-7)
        iou = self.tp / (self.tp + self.fp + self.fn + 1e-7)
        accuracy = (self.tp + self.tn) / (self.tp + self.fp + self.fn + self.tn + 1e-7)

        return {
            "macro_f1": f1[1:].mean().item(),
            "macro_iou": iou[1:].mean().item(),
            "macro_accuracy": accuracy[1:].mean().item(),
            "irf_precision": precision[1].item(),
            "irf_recall": recall[1].item(),
            "irf_accuracy": accuracy[1].item(),
            "dme_precision": precision[2].item(),
            "dme_recall": recall[2].item(),
            "dme_accuracy": accuracy[2].item(),
        }


class FocalDiceLoss(nn.Module):
    def __init__(self, num_classes: int = 3, class_weights: Sequence[float] = (0.1, 4.0, 2.0), gamma: float = 2.0):
        super().__init__()
        self.num_classes = num_classes
        self.register_buffer("alpha", torch.tensor(class_weights, dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(logits, target, weight=self.alpha, reduction="none")
        pt = torch.exp(-ce_loss)
        focal = ((1.0 - pt) ** self.gamma * ce_loss).mean()

        probs = F.softmax(logits, dim=1)
        target_one_hot = F.one_hot(target, self.num_classes).permute(0, 3, 1, 2).float()

        inter = (probs[:, 1:] * target_one_hot[:, 1:]).sum(dim=(0, 2, 3))
        union = probs[:, 1:].sum(dim=(0, 2, 3)) + target_one_hot[:, 1:].sum(dim=(0, 2, 3))
        dice = 1.0 - ((2.0 * inter + 1e-5) / (union + 1e-5)).mean()

        return focal + 2.0 * dice


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    num_classes: int,
    scaler: torch.cuda.amp.GradScaler,
    grad_clip_norm: float,
):
    is_train = optimizer is not None
    model.train(is_train)

    meter = MetricTracker(num_classes=num_classes, device=device)
    total_loss = 0.0

    context = torch.enable_grad if is_train else torch.no_grad
    with context():
        for images, masks, _ in tqdm(loader, leave=False):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, masks)

            if is_train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()

            total_loss += loss.item()
            meter.update(torch.argmax(logits, dim=1), masks)

    metrics = meter.compute()
    metrics["loss"] = total_loss / max(1, len(loader))
    return metrics


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
    config: TrainConfig,
    device: torch.device,
    checkpoint_path: Path,
):
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_f1": [],
        "val_f1": [],
        "train_iou": [],
        "val_iou": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_iou = -1.0
    patience_counter = 0

    for epoch in range(config.epochs):
        train_metrics = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            num_classes=config.num_classes,
            scaler=scaler,
            grad_clip_norm=config.grad_clip_norm,
        )
        val_metrics = run_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
            num_classes=config.num_classes,
            scaler=scaler,
            grad_clip_norm=config.grad_clip_norm,
        )

        scheduler.step(val_metrics["macro_iou"])

        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["train_f1"].append(train_metrics["macro_f1"])
        history["val_f1"].append(val_metrics["macro_f1"])
        history["train_iou"].append(train_metrics["macro_iou"])
        history["val_iou"].append(val_metrics["macro_iou"])
        history["train_acc"].append(train_metrics["macro_accuracy"])
        history["val_acc"].append(val_metrics["macro_accuracy"])
        history["lr"].append(optimizer.param_groups[0]["lr"])

        print(f"\nEPOCH {epoch + 1} SUMMARY")
        print(
            f"  TRAIN -> Loss: {train_metrics['loss']:.4f} | F1: {train_metrics['macro_f1']:.4f} | "
            f"IoU: {train_metrics['macro_iou']:.4f} | Acc: {train_metrics['macro_accuracy']:.4f}"
        )
        print(
            f"  VAL   -> Loss: {val_metrics['loss']:.4f} | F1: {val_metrics['macro_f1']:.4f} | "
            f"IoU: {val_metrics['macro_iou']:.4f} | Acc: {val_metrics['macro_accuracy']:.4f}"
        )
        print("  VAL DETAILS ->")
        print(
            "    IRF: "
            f"Precision: {val_metrics['irf_precision']:.4f}, "
            f"Recall: {val_metrics['irf_recall']:.4f}, "
            f"Acc: {val_metrics['irf_accuracy']:.4f}"
        )
        print(
            "    DME: "
            f"Precision: {val_metrics['dme_precision']:.4f}, "
            f"Recall: {val_metrics['dme_recall']:.4f}, "
            f"Acc: {val_metrics['dme_accuracy']:.4f}"
        )

        if val_metrics["macro_iou"] > best_val_iou:
            best_val_iou = val_metrics["macro_iou"]
            torch.save(model.state_dict(), str(checkpoint_path))
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print("Early stopping triggered.")
                break

    if checkpoint_path.exists():
        model.load_state_dict(torch.load(str(checkpoint_path), map_location=device))

    return history


def evaluate_model(model: nn.Module, loader: DataLoader, criterion: nn.Module, config: TrainConfig, device: torch.device):
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    model.eval()
    return run_one_epoch(
        model=model,
        loader=loader,
        criterion=criterion,
        optimizer=None,
        device=device,
        num_classes=config.num_classes,
        scaler=scaler,
        grad_clip_norm=config.grad_clip_norm,
    )


def post_process_mask(mask: np.ndarray) -> np.ndarray:
    final_mask = np.zeros_like(mask, dtype=np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for cls in (1, 2):
        cls_mask = (mask == cls).astype(np.uint8)
        cls_mask = cv2.morphologyEx(cls_mask, cv2.MORPH_CLOSE, kernel)
        final_mask[cls_mask == 1] = cls
    return final_mask


def plot_training_history(history: Dict[str, List[float]], title_prefix: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, ax = plt.subplots(2, 2, figsize=(16, 10))

    ax[0, 0].plot(epochs, history["train_loss"], label="Train")
    ax[0, 0].plot(epochs, history["val_loss"], label="Val")
    ax[0, 0].set_title(f"{title_prefix} Loss")
    ax[0, 0].legend()

    ax[0, 1].plot(epochs, history["train_f1"], label="Train")
    ax[0, 1].plot(epochs, history["val_f1"], label="Val")
    ax[0, 1].set_title(f"{title_prefix} Macro F1")
    ax[0, 1].legend()

    ax[1, 0].plot(epochs, history["train_iou"], label="Train")
    ax[1, 0].plot(epochs, history["val_iou"], label="Val")
    ax[1, 0].set_title(f"{title_prefix} Macro IoU")
    ax[1, 0].legend()

    ax[1, 1].plot(epochs, history["train_acc"], label="Train")
    ax[1, 1].plot(epochs, history["val_acc"], label="Val")
    ax[1, 1].set_title(f"{title_prefix} Macro Accuracy")
    ax[1, 1].legend()

    for axes in ax.reshape(-1):
        axes.grid(alpha=0.3)
        axes.set_xlabel("Epoch")

    plt.tight_layout()
    plt.show()


def visualize_prediction(
    model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    model_name: str,
    final_mask_dir: Path | None = None,
    index: int | None = None,
) -> None:
    dataset_size = len(dataset)
    if dataset_size == 0:
        print("Dataset is empty; skipping visualization.")
        return

    if index is None:
        index = np.random.randint(0, dataset_size)

    image_tensor, gt_mask, image_name = dataset[index]

    if final_mask_dir is None:
        final_mask_dir = Path.cwd() / "final_masks_converted"

    gt_for_plot = gt_mask.numpy()
    candidate_npy = final_mask_dir / f"{Path(image_name).stem}.npy"
    if final_mask_dir.exists() and candidate_npy.exists():
        gt_for_plot = _mask_to_class_map(np.load(str(candidate_npy), allow_pickle=True), image_size=gt_for_plot.shape[0])

    model.eval()
    with torch.no_grad():
        logits = model(image_tensor.unsqueeze(0).to(device))

    pred = torch.argmax(logits, dim=1).cpu().squeeze(0).numpy()
    pred = post_process_mask(pred)

    cmap = mcolors.ListedColormap(["black", "#7fffd4", "#083bff"])

    plt.figure(figsize=(18, 6))
    plt.subplot(1, 3, 1)
    plt.imshow(image_tensor.squeeze().numpy(), cmap="gray")
    plt.title(f"OCT Image ({image_name})")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(gt_for_plot, cmap=cmap, vmin=0, vmax=2)
    plt.title("Ground Truth")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(pred, cmap=cmap, vmin=0, vmax=2)
    plt.title(f"{model_name} Prediction")
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def print_split_report(splits: Dict[str, Sequence[Tuple[str, str]]]) -> None:
    print("Split report")
    for split_name, split_pairs in splits.items():
        groups = {group_key_from_filename(img) for img, _ in split_pairs}
        print(f"  {split_name.upper()}: {len(split_pairs)} pairs | {len(groups)} groups")

