"""Before/after coverage comparison for the same photographed surface."""
from datetime import date, timedelta
import hashlib

import pandas as pd
import plotly.express as px
import streamlit as st

from image_segmentation import png_bytes, read_image, render_overlay
from vision_controls import detector_controls


def progression_summary(before, after):
    difference = after.coverage - before.coverage
    relative = difference / before.coverage * 100 if before.coverage > 0 else None
    return difference, relative


def render_progression():
    st.title("Corrosion Progression Monitoring")
    st.caption("Compare before and after photographs of the same metal surface to monitor changes in visible corrosion.")
    st.info("Use the same surface, camera angle, crop and lighting for both photographs. Coverage differences are image-based estimates.")
    asset = st.text_input("Asset or inspection reference", placeholder="e.g. Pipe A-17")
    left, right = st.columns(2)
    with left:
        before_file = st.file_uploader("Before photograph", type=["jpg", "jpeg", "png"], key="progress_before")
        before_date = st.date_input("Before inspection date", value=date.today() - timedelta(days=30), key="before_date")
    with right:
        after_file = st.file_uploader("After photograph", type=["jpg", "jpeg", "png"], key="progress_after")
        after_date = st.date_input("After inspection date", value=date.today(), key="after_date")
    detector_key, detect, provenance = detector_controls("progression")
    if not before_file or not after_file:
        st.session_state.pop("progression_result", None)
        st.caption("Upload both inspection photographs to begin.")
        return
    if after_date <= before_date:
        st.error("The after inspection date must be later than the before date.")
        return
    before_data, after_data = before_file.getvalue(), after_file.getvalue()
    try:
        before_image, after_image = read_image(before_data), read_image(after_data)
    except ValueError as exc:
        st.error(str(exc))
        return
    left.image(before_image, width="stretch")
    right.image(after_image, width="stretch")
    identity = (hashlib.sha256(before_data).hexdigest(), hashlib.sha256(after_data).hexdigest(), detector_key)
    if st.button("COMPARE CORROSION PROGRESSION", type="primary", width="stretch"):
        with st.spinner("Segmenting both inspection photographs..."):
            try:
                before = detect(before_image)
                after = detect(after_image)
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")
                return
        st.session_state.progression_result = (identity, before, after, provenance)
    saved = st.session_state.get("progression_result")
    if not saved or saved[0] != identity:
        return
    _, before, after, provenance = saved
    difference, relative = progression_summary(before, after)
    st.subheader("Progression results")
    st.caption(provenance)
    a, b, c = st.columns(3)
    a.metric("Before coverage", f"{before.coverage:.2f}%")
    b.metric("After coverage", f"{after.coverage:.2f}%")
    c.metric("Coverage change", f"{difference:+.2f} pp", delta_color="inverse")
    st.caption(f"Relative change: {relative:+.2f}%" if relative is not None else "Relative change is undefined because baseline coverage is zero.")
    elapsed = (after_date - before_date).days
    st.write(f"Inspection interval: {elapsed} days · {before.severity} → {after.severity}")
    opacity = st.slider("Red overlay opacity (%)", 0, 100, 48, key="progression_opacity")
    before_overlay = render_overlay(before_image, before.mask, opacity / 100)
    after_overlay = render_overlay(after_image, after.mask, opacity / 100)
    a, b = st.columns(2)
    with a:
        st.subheader("Before · detected regions")
        st.image(before_overlay, width="stretch")
        st.download_button("Download before annotation", png_bytes(before_overlay), "before_corrosion.png", "image/png")
    with b:
        st.subheader("After · detected regions")
        st.image(after_overlay, width="stretch")
        st.download_button("Download after annotation", png_bytes(after_overlay), "after_corrosion.png", "image/png")
    with st.expander("View segmentation masks"):
        a, b = st.columns(2)
        a.image(before.mask, caption="Before", width="stretch")
        b.image(after.mask, caption="After", width="stretch")
    observations = pd.DataFrame([
        {"Asset": asset, "Inspection": label, "Date": day.isoformat(), "Coverage (%)": result.coverage,
         "Corroded pixels": result.affected_pixels, "Non-corroded pixels": result.unaffected_pixels,
         "Regions": result.regions, "Visual severity": result.severity, "Detector": provenance}
        for label, day, result in (("Before", before_date, before), ("After", after_date, after))
    ])
    fig = px.line(observations, x="Date", y="Coverage (%)", markers=True, title="Visible corrosion over time")
    fig.update_yaxes(range=[0, max(5, min(100, max(before.coverage, after.coverage) + 10))])
    st.plotly_chart(fig, width="stretch")
    st.dataframe(observations, hide_index=True)
    report = observations.assign(**{"Coverage change (pp)": difference,
        "Relative change (%)": relative, "Interval (days)": elapsed})
    st.download_button("Download progression report (CSV)", report.to_csv(index=False),
                       "corrosion_progression.csv", "text/csv")
    st.caption("Percentage points measure the difference between coverage estimates. Changes can reflect image framing, illumination or surface colour. This comparison does not estimate corrosion penetration or mm/year.")
