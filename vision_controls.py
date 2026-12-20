"""Shared detector controls and provenance for image analysis and progression."""
from pathlib import Path
import importlib.util

import streamlit as st
from image_segmentation import analyse_image

MODEL_FILE = Path(__file__).parent / "artifacts" / "corrosion_unet.pt"
DEMO = "Demonstration · colour clustering"
TRAINED = "Trained U-Net segmentation"


@st.cache_resource(show_spinner=False)
def cached_model(path, version):
    from unet import load_checkpoint
    return load_checkpoint(path)


def detector_controls(prefix):
    available = MODEL_FILE.is_file() and importlib.util.find_spec("torch") is not None
    method = st.selectbox("Segmentation method", [DEMO, TRAINED] if available else [DEMO],
                          index=1 if available else 0, key=f"{prefix}_detector")
    if method == TRAINED:
        try:
            version = MODEL_FILE.stat().st_mtime_ns
            model, metadata = cached_model(str(MODEL_FILE), version)
        except Exception as exc:
            st.error(f"The U-Net checkpoint could not be loaded: {exc}")
            st.stop()
        if metadata["dataset_kind"] == "synthetic":
            st.warning("U-Net was trained on synthetic masks. Its inference is a demonstration.")
        else:
            st.success("Trained U-Net inference · dataset provenance supplied by model trainer.")
        st.caption(f"Dataset: {metadata['dataset_name']} · Held-out Dice {metadata['test_dice']:.3f} · IoU {metadata['test_iou']:.3f}")
        threshold = st.slider("Mask probability threshold", .10, .90, .50, .05, key=f"{prefix}_threshold")
        from unet import infer
        return (method, version, threshold), lambda image: infer(image, model, metadata, threshold), f"{method} · {metadata['dataset_kind']} · {metadata['dataset_name']}"
    st.info("Demonstration mode · Unsupervised colour clustering estimates reddish-brown rust. Trained U-Net inference requires a pixel-labelled dataset and local checkpoint.")
    with st.expander("Train a U-Net segmentation model"):
        st.markdown("Use the included training pipeline with paired photographs and binary masks. Training, validation and test splits must be provided separately.")
        st.code("python train_segmentation.py path/to/dataset --dataset-name \"My corrosion photos\" --dataset-kind labelled")
        st.caption("See README.md for dataset layout, optional PyTorch installation and evaluation details.")
    sensitivity = st.slider("Detection sensitivity", 0, 100, 50,
                            help="Higher sensitivity detects fainter rust colours but can increase false positives.",
                            key=f"{prefix}_sensitivity")
    return (method, sensitivity), lambda image: analyse_image(image, sensitivity), method
