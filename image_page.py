"""Streamlit interface for corrosion image analysis."""
import hashlib
from pathlib import Path

import numpy as np
import plotly.express as px
import streamlit as st

from image_segmentation import png_bytes, read_image, render_overlay
from vision_controls import detector_controls


def render_image_analyzer():
    st.title("AI Corrosion Image Analyzer")
    st.caption("Upload a metal surface image to detect and visualize corrosion automatically.")
    uploaded = st.file_uploader("Metal surface photograph", type=["jpg", "jpeg", "png"], key="corrosion_photo")
    if uploaded is None:
        st.session_state.pop("image_analysis_result", None)
        detector_controls("image")
        st.caption("Choose a close-up photograph with even lighting and minimal background.")
        return

    data = uploaded.getvalue()
    key = hashlib.sha256(data).hexdigest()
    try:
        image = read_image(data)
    except ValueError as exc:
        st.error(str(exc))
        return

    with st.container(border=True):
        st.subheader("Image preview")
        st.image(image, width="stretch")
        st.caption(f"{image.width:,} × {image.height:,} pixels")
        detector_key, detect, provenance = detector_controls("image")
        if st.button("ANALYSE IMAGE", type="primary", width="stretch"):
            with st.spinner("Segmenting visible corrosion and tracing boundaries..."):
                try:
                    result = detect(image)
                except Exception as exc:
                    st.error(f"Analysis could not be completed: {exc}")
                    return
                st.session_state.image_analysis_result = (key, detector_key, result, provenance)

    saved = st.session_state.get("image_analysis_result")
    if saved is None or saved[:2] != (key, detector_key):
        st.caption("Select ANALYSE IMAGE to calculate the corrosion mask.")
        return
    result = saved[2]

    st.subheader("Analysis results")
    st.caption(saved[3])
    a, b, c = st.columns(3)
    a.metric("Visible corrosion coverage", f"{result.coverage:.2f}%")
    b.metric("Estimated visual severity", result.severity)
    c.metric("Detected regions", f"{result.regions:,}")
    a, b = st.columns(2)
    a.metric("Corroded pixels", f"{result.affected_pixels:,}")
    b.metric("Non-corroded pixels", f"{result.unaffected_pixels:,}")
    st.progress(min(1., result.coverage / 100), text=f"{result.affected_pixels:,} of {result.visible_pixels:,} visible image pixels")
    opacity = st.slider("Red overlay opacity (%)", 0, 100, 48, key="image_opacity")
    overlay = render_overlay(image, result.mask, opacity / 100)
    image_views = {"Original image": image, "Segmentation mask": result.mask, "AI-detected image": overlay}
    for column, (title, view) in zip(st.columns(3), image_views.items()):
        with column:
            with st.container(border=True):
                st.subheader(title)
                st.image(view, width="stretch")
    st.caption("White pixels in the mask indicate detected corrosion. Red outlines remain visible at any overlay opacity.")
    with st.expander("Zoom and full-screen image preview"):
        selected = st.selectbox("Inspect image", list(image_views), index=2)
        preview = image_views[selected].copy()
        preview.thumbnail((1600, 1600))
        fig = px.imshow(np.asarray(preview), binary_string=True)
        fig.update_layout(dragmode="zoom", margin=dict(t=5,b=5,l=5,r=5), height=550)
        fig.update_xaxes(visible=False)
        fig.update_yaxes(visible=False)
        st.plotly_chart(fig, width="stretch", config={"scrollZoom": True, "displayModeBar": True})
        st.caption("Scroll or drag to zoom. Use the chart's full-screen control to enlarge the preview.")
    name = Path(uploaded.name).stem
    a, b = st.columns(2)
    a.download_button("Download annotated image (PNG)", png_bytes(overlay),
                      f"{name}_corrosion_overlay.png", "image/png", width="stretch")
    b.download_button("Download binary mask (PNG)", png_bytes(result.mask),
                      f"{name}_corrosion_mask.png", "image/png", width="stretch")
    st.caption("Coverage is based on visible image pixels. Severity bands are illustrative: Trace <5%, Mild <20%, Moderate <50%, Extensive ≥50%.")
    st.warning("Surface colour, paint, dirt, lighting and corrosion products can affect segmentation. Verify detected regions before engineering decisions.")
