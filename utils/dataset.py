from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMG_SIZE = 256


def get_transforms():
    train_tf = A.Compose(
        [
            A.RandomResizedCrop(
                size=(IMG_SIZE, IMG_SIZE), scale=(0.4, 1.0), ratio=(0.75, 1.33), p=1.0
            )
        ]
    )
    val_tf = A.Compose([A.Resize(IMG_SIZE, IMG_SIZE)])
    return train_tf, val_tf


class DocSegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, transform=None):
        self.img_dir = Path(img_dir)
        self.mask_dir = Path(mask_dir)
        self.transform = transform
        self.files = sorted(self.img_dir.glob("*.jpg"))

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img_path = self.files[idx]
        mask_path = self.mask_dir / (img_path.stem + ".png")

        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Missing image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Missing mask: {mask_path}")
        mask = (mask > 127).astype(np.float32)

        if self.transform:
            out = self.transform(image=image, mask=mask)
            image = out["image"]
            mask = out["mask"]

        image = image.transpose(2, 0, 1).astype(np.float32) / 255.0
        mask = np.expand_dims(mask, 0)

        return torch.tensor(image), torch.tensor(mask)


def prepare_dataset(data_dir):
    from datasets import load_dataset

    data_dir = Path(data_dir)
    splits = {
        "train": data_dir / "train",
        "validation": data_dir / "val",
        "test": data_dir / "test",
    }

    all_exist = all((p / "images").exists() and len(list((p / "images").glob("*.jpg"))) > 0 for p in splits.values())
    if all_exist:
        print("Dataset already prepared on disk.")
        return {name: {"images": p / "images", "masks": p / "masks"} for name, p in splits.items()}

    print("Downloading dataset from HuggingFace...")
    dataset = load_dataset("mapo80/DocCornerDataset")

    for split_name, split_out in splits.items():
        img_dir = split_out / "images"
        mask_dir = split_out / "masks"
        img_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)

        hf_split = dataset[split_name]
        for i, sample in enumerate(hf_split):
            if sample["is_negative"]:
                continue
            image = np.array(sample["image"])
            h, w = image.shape[:2]
            corners = [
                [sample["corner_tl_x"] * w, sample["corner_tl_y"] * h],
                [sample["corner_tr_x"] * w, sample["corner_tr_y"] * h],
                [sample["corner_br_x"] * w, sample["corner_br_y"] * h],
                [sample["corner_bl_x"] * w, sample["corner_bl_y"] * h],
            ]
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, [np.array(corners, dtype=np.int32)], 255)
            base = f"{i:07d}"
            cv2.imwrite(str(img_dir / f"{base}.jpg"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(mask_dir / f"{base}.png"), mask)

    print(f"Dataset saved to {data_dir}")
    return {name: {"images": p / "images", "masks": p / "masks"} for name, p in splits.items()}
