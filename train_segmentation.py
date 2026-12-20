"""Train U-Net from explicitly separated, pixel-labelled photo/mask pairs."""
import argparse
import hashlib
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from unet import CHECKPOINT, FORMAT_VERSION, UNet, image_tensor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class MaskDataset(Dataset):
    def __init__(self, split, size):
        self.size = size
        photos = sorted(p for p in (split / "images").glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
        if not photos:
            raise ValueError(f"No images found in {split / 'images'}.")
        if len({p.stem for p in photos}) != len(photos):
            raise ValueError(f"Duplicate image stems in {split}.")
        self.pairs = [(photo, split / "masks" / (photo.stem + ".png")) for photo in photos]
        for photo, mask in self.pairs:
            if not mask.is_file():
                raise ValueError(f"Missing mask for {photo.name}: {mask}")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        photo, mask = self.pairs[index]
        with Image.open(photo) as original, Image.open(mask) as annotation:
            if original.size != annotation.size:
                raise ValueError(f"Photo and mask dimensions differ: {photo.name}")
            raw = np.asarray(annotation.convert("L"))
            if not np.isin(raw, [0, 1, 255]).all():
                raise ValueError(f"Mask must contain only 0 (background) and 1/255 (corrosion): {mask.name}")
            target = np.asarray(annotation.convert("L").resize((self.size, self.size), Image.Resampling.NEAREST)) > 0
            tensor = image_tensor(original, self.size)
        return tensor, torch.from_numpy(target.astype(np.float32)).unsqueeze(0)


def evaluate(model, loader, device):
    model.eval()
    intersection = predicted = positives = 0
    with torch.inference_mode():
        for images, labels in loader:
            prediction = model(images.to(device)).sigmoid() > .5
            labels = labels.to(device).bool()
            intersection += int((prediction & labels).sum().item())
            predicted += int(prediction.sum().item())
            positives += int(labels.sum().item())
    union = predicted + positives - intersection
    return {"dice": 2 * intersection / (predicted + positives) if predicted + positives else 1.,
            "iou": intersection / union if union else 1.}


def train_unet(root, dataset_name, dataset_kind, output=CHECKPOINT, epochs=20, image_size=256, batch_size=4):
    if not dataset_name.strip() or dataset_kind not in {"labelled", "synthetic"}:
        raise ValueError("Specify a dataset name and its provenance.")
    if image_size < 32 or image_size > 1024 or image_size % 4 or epochs < 1 or batch_size < 1:
        raise ValueError("Image size must be a multiple of four between 32 and 1024; epochs and batch size must be positive.")
    torch.manual_seed(42)
    datasets = {name: MaskDataset(Path(root) / name, image_size) for name in ("train", "val", "test")}
    if any(len(dataset) < 2 for dataset in datasets.values()):
        raise ValueError("At least two labelled images are required in each split.")
    # Catch exact duplicate images across splits. Group near-duplicate photos by asset before splitting.
    seen = {}
    for name, dataset in datasets.items():
        for photo, _ in dataset.pairs:
            digest = hashlib.sha256(photo.read_bytes()).digest()
            if digest in seen and seen[digest] != name:
                raise ValueError(f"Identical photographs occur across splits: {photo.name}")
            seen[digest] = name
    loaders = {name: DataLoader(ds, batch_size=batch_size, shuffle=name == "train") for name, ds in datasets.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    bce = nn.BCEWithLogitsLoss()
    best_score = -1
    best_weights = None
    best_epoch = 0
    for epoch in range(epochs):
        model.train()
        loss_sum = 0.
        for images, labels in loaders["train"]:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            probs = logits.sigmoid()
            dice_loss = 1 - (2 * (probs * labels).sum() + 1) / (probs.sum() + labels.sum() + 1)
            loss = bce(logits, labels) + dice_loss
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
        scores = evaluate(model, loaders["val"], device)
        print(f"Epoch {epoch + 1}: loss={loss_sum / len(loaders['train']):.4f}, val Dice={scores['dice']:.4f}, IoU={scores['iou']:.4f}", flush=True)
        if scores["dice"] > best_score:
            best_score = scores["dice"]
            best_epoch = epoch + 1
            best_weights = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    model.load_state_dict(best_weights)
    test_scores = evaluate(model, loaders["test"], device)
    metadata = {"dataset_name": dataset_name, "dataset_kind": dataset_kind, "image_size": image_size,
                "best_epoch": best_epoch, "validation_dice": best_score, "test_dice": test_scores["dice"],
                "test_iou": test_scores["iou"], "split_counts": {k: len(v) for k, v in datasets.items()}}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as file:
        temporary_path = Path(file.name)
    try:
        torch.save({"format_version": FORMAT_VERSION, "metadata": metadata, "state_dict": best_weights}, temporary_path)
        os.replace(temporary_path, output)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Saved {output}; held-out test results: {test_scores}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--dataset-name", required=True)
    parser.add_argument("--dataset-kind", choices=["labelled", "synthetic"], required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, default=CHECKPOINT)
    args = parser.parse_args()
    train_unet(args.dataset, args.dataset_name, args.dataset_kind, args.output, args.epochs, args.image_size, args.batch_size)

