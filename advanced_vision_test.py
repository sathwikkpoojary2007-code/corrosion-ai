"""Exercise real U-Net optimization, checkpoint, inference, and comparison UI."""
from io import BytesIO
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from streamlit.testing.v1 import AppTest

from image_segmentation import analyse_image, png_bytes, render_overlay
from progression_page import progression_summary
from train_segmentation import train_unet
from unet import load_checkpoint, infer

torch.set_num_threads(2)
with tempfile.TemporaryDirectory() as folder:
    root = Path(folder)
    for n, split in enumerate(("train", "val", "test")):
        (root / split / "images").mkdir(parents=True)
        (root / split / "masks").mkdir()
        for i in range(2):
            pixels = np.full((32, 32, 3), 120 + n * 5 + i, dtype=np.uint8)
            mask = np.zeros((32,32), dtype=np.uint8)
            mask[4:15+n, 5:15+i] = 255
            pixels[mask > 0] = [155, 63, 30]
            Image.fromarray(pixels).save(root / split / "images" / f"{i}.png")
            Image.fromarray(mask).save(root / split / "masks" / f"{i}.png")
    checkpoint = root / "test_only.pt"
    metadata = train_unet(root, "Synthetic unit-test masks", "synthetic", checkpoint, epochs=12, image_size=32, batch_size=2)
    assert metadata["dataset_kind"] == "synthetic"
    assert .5 <= metadata["test_dice"] <= 1
    model, loaded = load_checkpoint(checkpoint)
    result = infer(Image.new("RGB", (71, 42), (150, 70, 30)), model, loaded)
    assert result.mask.size == (71, 42)
    assert result.affected_pixels + result.unaffected_pixels == 71 * 42
    model_app = AppTest.from_file(str(Path(__file__).parent / "app.py"), default_timeout=120)
    model_app.run()
    model_app.sidebar.radio[0].set_value("Image-Based Corrosion Detection").run()
    upload = BytesIO(png_bytes(Image.new("RGB", (71, 42), (150, 70, 30))))
    upload.name = "synthetic_test_photo.png"
    with patch("vision_controls.MODEL_FILE", checkpoint), patch("streamlit.file_uploader", return_value=upload):
        model_app.run()
        assert not model_app.exception, model_app.exception
        model_app.selectbox[0].set_value("Trained U-Net segmentation").run()
        assert not model_app.exception, model_app.exception
        model_app.button[0].click().run()
        assert not model_app.exception, model_app.exception
        assert model_app.metric[0].value == f"{result.coverage:.2f}%"
        assert any("synthetic masks" in item.value for item in model_app.warning)

before_pixels = np.full((100, 100, 3), 150, dtype=np.uint8)
after_pixels = before_pixels.copy()
before_pixels[10:30, 10:30] = [157, 75, 35]
after_pixels[10:60, 10:60] = [157, 75, 35]
before_image, after_image = Image.fromarray(before_pixels), Image.fromarray(after_pixels)
before, after = analyse_image(before_image), analyse_image(after_image)
assert before.affected_pixels + before.unaffected_pixels == before.visible_pixels
difference, relative = progression_summary(before, after)
assert 20 < difference < 22 and relative > 0
assert np.array(render_overlay(after_image, after.mask, 0))[30, 30, 0] == 157
assert np.array(render_overlay(after_image, after.mask, 1))[30, 30, 0] == 255
assert progression_summary(analyse_image(Image.new("RGB", (100,100), (150,150,150))), after)[1] is None
app = AppTest.from_file(str(Path(__file__).parent / "app.py"), default_timeout=120)
app.run()
app.sidebar.radio[0].set_value("Corrosion Progression Monitoring").run()
assert not app.exception, app.exception
assert app.title[0].value == "Corrosion Progression Monitoring"
class Upload(BytesIO):
    def __init__(self, image, name):
        super().__init__(png_bytes(image))
        self.name = name
uploads = {"progress_before": Upload(before_image, "before.png"), "progress_after": Upload(after_image, "after.png")}
with patch("streamlit.file_uploader", side_effect=lambda *args, **kwargs: uploads[kwargs["key"]]):
    app.run()
    assert not app.exception, app.exception
    app.button[0].click().run()
    assert not app.exception, app.exception
    assert app.metric[0].value == f"{before.coverage:.2f}%"
    assert app.metric[1].value == f"{after.coverage:.2f}%"
    assert len(app.get("download_button")) == 3
print("U-Net training/checkpoint/inference, overlay opacity, progression metrics and comparisons passed.")



