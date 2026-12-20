"""Unsupervised, rust-colour segmentation for photographs of metal surfaces."""
from dataclasses import dataclass
from io import BytesIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from sklearn.cluster import MiniBatchKMeans

MAX_PIXELS = 25_000_000
ANALYSIS_SIDE = 1600


@dataclass
class CorrosionResult:
    overlay: Image.Image
    mask: Image.Image
    affected_pixels: int
    visible_pixels: int
    regions: int
    coverage: float
    severity: str

    @property
    def unaffected_pixels(self):
        return self.visible_pixels - self.affected_pixels


def read_image(data: bytes) -> Image.Image:
    """Decode and orient common photo formats, retaining transparency."""
    try:
        with Image.open(BytesIO(data)) as original:
            if original.format not in {"JPEG", "PNG"}:
                raise ValueError("Choose a JPG, JPEG or PNG image.")
            if original.width * original.height > MAX_PIXELS:
                raise ValueError("Image must contain at most 25 megapixels.")
            image = ImageOps.exif_transpose(original).convert("RGBA")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("The image is invalid or could not be decoded.") from exc
    if not np.asarray(image)[..., 3].any():
        raise ValueError("The uploaded image has no visible pixels.")
    return image


def _colour_evidence(lab, hsv):
    """Continuous evidence for reddish-brown and orange iron-oxide colours."""
    a = lab[..., 1].astype(np.float32) - 128
    b = lab[..., 2].astype(np.float32) - 128
    hue = hsv[..., 0].astype(np.float32)
    saturation = hsv[..., 1].astype(np.float32)
    warmth = np.clip((a - 2) / 18, 0, 1)
    yellowness = np.clip((b - 1) / 20, 0, 1)
    chroma = np.clip((saturation - 25) / 80, 0, 1)
    hue_distance = np.minimum(abs(hue - 12), 180 - abs(hue - 12))
    hue_match = np.clip(1 - hue_distance / 30, 0, 1)
    return (.30 * warmth + .22 * yellowness + .28 * chroma + .20 * hue_match)


def visual_severity(coverage: float) -> str:
    if coverage == 0:
        return "No visible rust detected"
    if coverage < 5:
        return "Trace"
    if coverage < 20:
        return "Mild"
    if coverage < 50:
        return "Moderate"
    return "Extensive"


def analyse_image(image: Image.Image, sensitivity: int = 50) -> CorrosionResult:
    """Cluster visible pixels in Lab space, refine a rust mask and render it."""
    if not 0 <= sensitivity <= 100:
        raise ValueError("Sensitivity must be between 0 and 100.")
    original = np.asarray(image.convert("RGBA"))
    height, width = original.shape[:2]
    visible = original[..., 3] > 0
    count = int(visible.sum())
    if count == 0:
        raise ValueError("Image has no visible pixels.")

    scale = min(1.0, ANALYSIS_SIDE / max(width, height))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    rgb = cv2.resize(original[..., :3], size, interpolation=cv2.INTER_AREA) if scale < 1 else original[..., :3]
    small_visible = cv2.resize(visible.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    evidence = _colour_evidence(lab, hsv)

    # Learn colour groups from this specific image; no labelled photos are required.
    pixels = lab[small_visible].astype(np.float32)
    if not len(pixels):
        mask = np.zeros(size[::-1], dtype=np.uint8)
    else:
        rng = np.random.default_rng(42)
        sample_indices = rng.choice(len(pixels), min(len(pixels), 12000), replace=False)
        sample = pixels[sample_indices]
        groups = min(8, len(np.unique(sample, axis=0)))
        if groups > 1:
            # Attenuate brightness so shadows do not dominate chromatic groups.
            weights = np.array([.45, 1., 1.], dtype=np.float32)
            clustering = MiniBatchKMeans(n_clusters=groups, random_state=42, n_init=3, batch_size=1024)
            clustering.fit(sample * weights)
            labels = clustering.predict(pixels * weights)
            pixel_evidence = evidence[small_visible]
            means = np.bincount(labels, weights=pixel_evidence, minlength=groups) / np.maximum(1, np.bincount(labels, minlength=groups))
            evidence[small_visible] = .75 * pixel_evidence + .25 * means[labels]
        threshold = .78 - .004 * sensitivity
        # Require actual warm chromatic evidence to exclude neutral metals.
        warm = (lab[..., 1] > 130) & (lab[..., 2] > 128) & (hsv[..., 1] > 25)
        mask = ((evidence >= threshold) & warm & small_visible).astype(np.uint8)

    if min(size) >= 5:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask &= small_visible.astype(np.uint8)
    number, components, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    minimum = max(4, round(mask.size * .00003))
    keep = np.zeros(number, dtype=np.uint8)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= minimum
    mask = keep[components]
    if scale < 1:
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    mask = mask.astype(bool) & visible
    return result_from_mask(image, mask)


def render_overlay(image: Image.Image, mask: Image.Image, opacity: float = .48) -> Image.Image:
    """Render correctly aligned mask shading and independent red boundaries."""
    if not 0 <= opacity <= 1:
        raise ValueError("Overlay opacity must be between 0 and 1.")
    original = np.asarray(image.convert("RGBA"))
    height, width = original.shape[:2]
    visible = original[..., 3] > 0
    selected = (np.asarray(mask.convert("L")) > 0) & visible
    overlay = original.copy()
    red = np.array([255, 25, 35], dtype=np.float32)
    overlay[..., :3][selected] = np.round((1 - opacity) * original[..., :3][selected] + opacity * red).astype(np.uint8)
    boundaries = selected.astype(np.uint8) * 255
    contours, _ = cv2.findContours(boundaries, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    outline = np.zeros_like(boundaries)
    cv2.drawContours(outline, contours, -1, 255, max(1, round(max(width, height) / 700)))
    overlay[..., :3][(outline > 0) & visible] = [255, 20, 30]
    return Image.fromarray(overlay)


def result_from_mask(image: Image.Image, mask: np.ndarray) -> CorrosionResult:
    """Calculate exact visible-image coverage for any segmentation method."""
    visible = np.asarray(image.convert("RGBA"))[..., 3] > 0
    if mask.shape != visible.shape:
        raise ValueError("Segmentation dimensions must match the original photograph.")
    mask = mask.astype(bool) & visible
    affected = int(mask.sum())
    count = int(visible.sum())
    if not count:
        raise ValueError("Image has no visible pixels.")
    coverage = 100 * affected / count
    boundaries = mask.astype(np.uint8) * 255
    mask_image = Image.fromarray(boundaries)
    regions = cv2.connectedComponents(boundaries, connectivity=8)[0] - 1
    return CorrosionResult(render_overlay(image, mask_image), mask_image, affected,
                           count, regions, coverage, visual_severity(coverage))

def png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

