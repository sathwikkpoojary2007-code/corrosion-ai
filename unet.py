"""Binary U-Net model and trusted locally-trained checkpoint inference."""
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from image_segmentation import result_from_mask

CHECKPOINT = Path(__file__).parent / "artifacts" / "corrosion_unet.pt"
FORMAT_VERSION = 1


def convolution(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels), nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1),
        nn.GroupNorm(4, out_channels), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = convolution(3, 16)
        self.enc2 = convolution(16, 32)
        self.bridge = convolution(32, 64)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(64, 32, 2, stride=2)
        self.dec2 = convolution(64, 32)
        self.up1 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.dec1 = convolution(32, 16)
        self.output = nn.Conv2d(16, 1, 1)

    def forward(self, x):
        first = self.enc1(x)
        second = self.enc2(self.pool(first))
        center = self.bridge(self.pool(second))
        decoded = self.dec2(torch.cat([self.up2(center), second], dim=1))
        decoded = self.dec1(torch.cat([self.up1(decoded), first], dim=1))
        return self.output(decoded)


def image_tensor(image, image_size):
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
    rgb = Image.alpha_composite(background, rgba).convert("RGB")
    array = np.asarray(rgb.resize((image_size, image_size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def load_checkpoint(path=CHECKPOINT):
    # The local training command writes tensors and primitive metadata only.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported U-Net checkpoint format.")
    metadata = checkpoint["metadata"]
    if metadata.get("dataset_kind") not in {"labelled", "synthetic"}:
        raise ValueError("Checkpoint has no recognized dataset provenance.")
    size = metadata["image_size"]
    if not isinstance(size, int) or size < 32 or size > 1024 or size % 4:
        raise ValueError("Checkpoint has an invalid image size.")
    model = UNet()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    return model, metadata


def infer(image, model, metadata, threshold=.5):
    if not 0 < threshold < 1:
        raise ValueError("Probability threshold must be between zero and one.")
    tensor = image_tensor(image, metadata["image_size"]).unsqueeze(0)
    with torch.inference_mode():
        probability = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
    resized = Image.fromarray(probability).resize(image.size, Image.Resampling.BILINEAR)
    return result_from_mask(image, np.asarray(resized) >= threshold)
