"""Check segmentation, coverage, image outputs and page integration."""
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from image_segmentation import analyse_image, png_bytes, read_image

# A controlled synthetic image with an exactly known rusty-coloured region.
pixels = np.full((200, 300, 3), 150, dtype=np.uint8)
pixels[40:160, 30:130] = [157, 75, 35]
pixels[100:140, 220:260] = [184, 90, 44]
expected = (12000 + 1600) / 60000 * 100
image = Image.fromarray(pixels)
data = png_bytes(image)
decoded = read_image(data)
result = analyse_image(decoded)
assert abs(result.coverage - expected) < .5, (result.coverage, expected)
assert result.regions == 2
assert result.overlay.size == image.size
assert np.array(result.mask)[75, 75] == 255
assert np.array(result.mask)[5, 5] == 0
assert np.array(result.overlay)[75, 75, 0] > pixels[75, 75, 0]
assert png_bytes(result.overlay).startswith(b"\x89PNG")
assert analyse_image(Image.new("RGB", (200, 300), (160, 160, 160))).coverage == 0
assert analyse_image(Image.new("RGB", (200, 300), (145, 65, 30))).coverage == 100
transparent = Image.new("RGBA", (100, 100), (150, 150, 150, 255))
transparent.paste((150, 70, 30, 0), (0, 0, 50, 100))
assert analyse_image(transparent).coverage == 0
for malformed in (b"not an image", b""):
    try:
        read_image(malformed)
        raise AssertionError("Invalid image accepted")
    except ValueError:
        pass

app = AppTest.from_file(str(Path(__file__).parent / "app.py"), default_timeout=120)
app.run()
assert not app.exception, app.exception
app.sidebar.radio[0].set_value("Image-Based Corrosion Detection").run()
assert not app.exception, app.exception
assert app.title[0].value == "AI Corrosion Image Analyzer"
print(f"Image segmentation tests passed: {result.coverage:.2f}% expected {expected:.2f}%, {result.regions} regions")
print("Navigation and image analyzer page passed.")

fake_upload = BytesIO(data)
fake_upload.name = "controlled_rust.png"
with patch("streamlit.file_uploader", return_value=fake_upload):
    app.run()
    assert not app.exception, app.exception
    assert app.button[0].label == "ANALYSE IMAGE"
    app.button[0].click().run()
    assert not app.exception, app.exception
    assert app.metric[0].value == f"{result.coverage:.2f}%"
    assert app.metric[2].value == "2"
    assert len(app.get("download_button")) == 2
print("Uploaded-image analysis, result metrics and download controls passed.")
