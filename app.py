"""CORROSION AI Streamlit application."""
from datetime import datetime, timezone
from pathlib import Path
import hashlib
from io import BytesIO
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from data import sample_data, clean_data, append_observations, REQUIRED, TARGET, LABELS, LIMITS
from model import train, save, load, ARTIFACT
from report import prediction_pdf

st.set_page_config(page_title="Corrosion AI", page_icon="⚙", layout="wide")
st.markdown("""
<style>
.block-container {max-width: 1450px; padding-top: 2rem;}
[data-testid="stSidebar"] {border-right: 1px solid #8094ab33;}
[data-testid="stMetric"] {border: 1px solid #8297ad50; border-radius: 13px; padding: 17px 16px; background: #6486a209;}
[data-testid="stMetricLabel"] {font-size: .85rem;}
[data-testid="stMetricValue"] {font-size: clamp(1.1rem,2.05vw,1.85rem);}
div[data-testid="stVerticalBlockBorderWrapper"] {border-radius: 14px;}
.hero {background: linear-gradient(110deg,#102b48,#104e67); color:#f4f9ff; padding: 26px 30px; border-radius: 16px; margin-bottom: 24px;}
.hero h1 {margin:0; font-size: 2.4rem; letter-spacing:-.04em; color:#fff;}
.hero p {margin:8px 0 0; color:#d5e8f1;}
.hero small {color:#74e2e9; font-weight:650; letter-spacing:.12em;}
</style>
""", unsafe_allow_html=True)

SOURCE = "Synthetic demonstration data"
PUBLIC_HOSTING = Path(__file__).with_name(".public-hosting").is_file()
if "df" not in st.session_state:
    st.session_state.df = sample_data()
    st.session_state.source = SOURCE
    st.session_state.raw = st.session_state.df.copy()
    st.session_state.history = []
    st.session_state.bundle = None
    st.session_state.features = [c for c in st.session_state.df if c != TARGET]

@st.cache_resource(show_spinner="Training demonstration models...")
def demo_models(data):
    return train(data, [c for c in data if c != TARGET and data[c].notna().any()], SOURCE)

if st.session_state.bundle is None and st.session_state.source == SOURCE:
    st.session_state.bundle = demo_models(st.session_state.df)

def label(col):
    return LABELS.get(col, col.replace("_", " ").title())

def chart(fig):
    fig.update_layout(height=320, margin=dict(l=12,r=12,t=48,b=12),
                      colorway=["#1689cf","#13b8ba","#f29a45","#7e8fea"])
    st.plotly_chart(fig, width="stretch")

def scatter(df, field):
    chart(px.scatter(df, x=field, y=TARGET, color="material", opacity=.6,
                     labels=LABELS, title=f"{label(field)} vs corrosion rate"))

def section(title, detail):
    st.title(title)
    st.caption(detail)

with st.sidebar:
    st.markdown("## ⚙ CORROSION AI")
    st.caption("MATERIALS INTELLIGENCE")
    page = st.radio("Workspace", ["Overview", "Data management", "Feature engineering",
                                 "Model training", "Model evaluation", "Predict corrosion", "Image-Based Corrosion Detection", "Corrosion Progression Monitoring"],
                    label_visibility="collapsed")
    st.divider()
    st.caption("ACTIVE DATASET")
    st.write(st.session_state.source)
    st.caption(f"{len(st.session_state.df):,} clean records")
    if st.session_state.bundle:
        st.caption(f"{len(st.session_state.bundle['models'])} models available")
    st.divider()
    st.caption("Smart & AI Materials · Research workspace")

df = st.session_state.df
bundle = st.session_state.bundle
if page == "Overview":
    st.markdown("""<div class="hero"><small>SMART & AI MATERIALS</small><h1>CORROSION AI</h1>
    <p><b>AI-Powered Corrosion Monitoring, Detection and Predictive Maintenance System</b></p>
    <p>Predict material degradation. Understand corrosion behaviour. Enable smarter maintenance.</p></div>""", unsafe_allow_html=True)
    if st.session_state.source == SOURCE:
        st.info("Demonstration dataset · Generated observations, not laboratory measurements.")
    else:
        st.info(f"User-uploaded dataset · {st.session_state.source}")
    cols = st.columns(5)
    cols[0].metric("Dataset records", f"{len(df):,}")
    cols[1].metric("Trained models", len(bundle["models"]) if bundle else 0)
    cols[2].metric("Best model", bundle["best"] if bundle else "—")
    cols[3].metric("Best model test R²", f"{bundle['metrics'].iloc[0]['R²']:.3f}" if bundle else "—")
    average = np.mean(bundle["predictions"][bundle["best"]]["Predicted"]) if bundle else None
    cols[4].metric("Mean test prediction", f"{average:.3f} mm/y" if average is not None else "—")
    if bundle:
        st.caption(f"Model evaluation dataset: {bundle['source']}")
    st.subheader("Corrosion overview")
    left, right = st.columns(2)
    with left:
        chart(px.histogram(df,x=TARGET,nbins=35,labels=LABELS,title="Corrosion rate distribution"))
    with right:
        scatter(df,"temperature")
    left, right = st.columns(2)
    with left:
        scatter(df,"ph")
    with right:
        scatter(df,"humidity")
    chart(px.box(df,x="material",y=TARGET,color="material",labels=LABELS,title="Material-wise corrosion comparison"))
    st.subheader("Recent predictions")
    if st.session_state.history:
        st.dataframe(pd.DataFrame(st.session_state.history[::-1][:10]), hide_index=True)
    else:
        st.caption("Predictions from this session will appear here.")
    with st.expander("Project information"):
        st.markdown("Corrosion is gradual chemical or electrochemical degradation of materials. Predicting its rate can support inspection planning and maintenance prioritization. Machine learning can capture nonlinear relationships among exposure conditions and material properties. Potential applications include pipelines, infrastructure, marine equipment, chemical processing and manufacturing.")

elif page == "Data management":
    section("Data management", "Import, inspect and validate corrosion observations.")
    activated = st.session_state.pop("dataset_activation_message", None)
    if activated:
        st.toast(activated, icon="✅")
        st.success(activated)
        st.info("Open Feature engineering to review the active inputs, then Model training to train models for this dataset.")
    st.download_button("Download synthetic sample CSV", sample_data().to_csv(index=False), "synthetic_corrosion.csv", "text/csv")
    st.caption("Required CSV columns: temperature, ph, humidity, exposure_days, material, corrosion_rate. Units: °C, %, days and mm/year. Optional alloy/property columns may be numeric or categorical.")
    uploaded = st.file_uploader("Upload corrosion CSV", type="csv")
    import_mode = st.radio("Import mode", ["Replace dataset", "Append to active dataset"], horizontal=True,
                           help="Replace uses only the uploaded CSV. Append combines the uploaded CSV with the active dataset and validates the combined observations.")
    missing = st.radio("Missing values", ["Impute predictors", "Drop incomplete rows"], horizontal=True)
    raw = st.session_state.raw
    appending = uploaded is not None and import_mode == "Append to active dataset"
    st.caption(f"Active dataset: {len(df):,} records")
    if uploaded:
        try:
            raw = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"CSV could not be read: {exc}")
            st.stop()
        st.caption(f"Uploaded CSV: {len(raw):,} records")
        if appending:
            try:
                raw = append_observations(df, raw)
            except ValueError as exc:
                st.error(str(exc))
                st.stop()
            st.caption(f"Combined dataset before validation: {len(raw):,} records")
    elif import_mode == "Append to active dataset":
        st.info("Upload a CSV to append its records to the active dataset.")
    a,b,c = st.columns(3)
    a.metric("Rows",len(raw)); b.metric("Columns",len(raw.columns)); c.metric("Missing cells",int(raw.isna().sum().sum()))
    st.dataframe(raw.head(100), hide_index=True)
    st.dataframe(raw.isna().sum().rename("Missing values").to_frame())
    try:
        cleaned, report = clean_data(raw, missing)
        st.subheader("Validation results")
        st.dataframe(pd.DataFrame([report]), hide_index=True)
        st.metric("Cleaned records", f"{len(cleaned):,}",
                  delta=len(cleaned) - len(df) if appending else None)
        st.dataframe(cleaned.head(100), hide_index=True)
        st.download_button("Download cleaned dataset", cleaned.to_csv(index=False), "cleaned_corrosion.csv", "text/csv")
        st.caption("Use the cleaned dataset as the active dataset for analysis and training.")
        if st.button("Use cleaned dataset", type="primary",
                     disabled=uploaded is None and import_mode == "Append to active dataset"):
            if appending and cleaned.equals(df):
                st.session_state.dataset_activation_message = f"No new unique records added. Active dataset: {len(df):,} records."
                st.rerun()
            st.session_state.df = cleaned
            st.session_state.raw = raw
            if appending:
                st.session_state.source = f"Combined · {st.session_state.source} + {uploaded.name}"
            elif uploaded:
                st.session_state.source = f"Uploaded · {uploaded.name}"
            st.session_state.features = [col for col in cleaned if col != TARGET and cleaned[col].notna().any()]
            st.session_state.bundle = None
            st.session_state.dataset_activation_message = f"Cleaned dataset activated: {len(cleaned):,} records."
            st.rerun()
    except ValueError as exc:
        st.error(str(exc))
    if st.button("Restore synthetic demonstration dataset"):
        st.session_state.df = sample_data()
        st.session_state.raw = sample_data()
        st.session_state.source = SOURCE
        st.session_state.features = [c for c in sample_data() if c != TARGET]
        st.session_state.bundle = None
        st.rerun()

elif page == "Feature engineering":
    section("Feature engineering", "Explore relationships and configure the model inputs.")
    options = [c for c in df if c != TARGET and df[c].notna().any()]
    selected = st.multiselect("Features for next training run", options, default=[c for c in st.session_state.features if c in options], format_func=label)
    if selected:
        st.session_state.features = selected
    else:
        st.warning("Select at least one feature.")
    st.caption("Training fits median or most-frequent imputation, one-hot encoding and optional numerical scaling independently in each training fold.")
    encoded = pd.get_dummies(df, columns=df.select_dtypes(exclude="number").columns, dtype=float)
    corr = encoded.corr(numeric_only=True)
    chart(px.imshow(corr, color_continuous_scale="RdBu_r", zmin=-1,zmax=1, title="Pearson correlation heatmap", aspect="auto"))
    strengths = corr[TARGET].drop(TARGET).dropna().sort_values(key=abs)
    chart(px.bar(strengths, orientation="h", title="Strongest target correlations", labels={"value":"Pearson correlation","index":"Feature"}))
    if bundle:
        model = st.selectbox("Trained model importance", list(bundle["models"]))
        chart(px.bar(bundle["importance"][model],x="Importance",y="Feature",orientation="h",title="Permutation feature importance"))
        st.caption("Importance measures the increase in held-out MAE when a feature is shuffled.")

elif page == "Model training":
    section("Model training", "Train three independent regression algorithms on a shared data split.")
    st.write("Selected features:", ", ".join(map(label,st.session_state.features)))
    a,b = st.columns(2)
    with a:
        depth = st.slider("Maximum tree depth", 2, 25, 8)
        trees = st.slider("Random forest trees", 25, 300, 100, 25)
        split = st.slider("Test fraction", .15,.40,.20,.05)
    with b:
        layers = st.selectbox("Neural network hidden layers", [(32,), (64,32), (128,64,32)], index=1)
        scale = st.checkbox("Scale numerical features for tree models", value=False)
        st.caption("The neural network always uses standard scaling. Selection uses 3-fold cross-validation on training data; test rows are held out.")
    if st.button("Train all three models", type="primary"):
        with st.spinner("Fitting pipelines and evaluating held-out predictions..."):
            try:
                result = train(df,st.session_state.features,st.session_state.source,split,depth,trees,layers,scale)
                if not PUBLIC_HOSTING:
                    save(result)
                st.session_state.bundle = result
                st.success("Training finished. Models are available in your session." if PUBLIC_HOSTING else "Training finished and model pipelines saved.")
            except Exception as exc:
                st.error(f"Training failed: {exc}")
    if not PUBLIC_HOSTING and ARTIFACT.exists() and st.button("Load last locally saved models"):
        try:
            st.session_state.bundle = load()
            st.success("Saved models loaded. Model provenance is shown below.")
        except Exception as exc:
            st.error(f"Could not load models: {exc}")
    if st.session_state.bundle:
        b = st.session_state.bundle
        st.caption(f"Model dataset: {b['source']} · {b['train_count']} training / {b['test_count']} test records")
        st.dataframe(b["metrics"].round(4), hide_index=True)
        if PUBLIC_HOSTING:
            st.caption("Uploaded datasets and trained models are kept in your browser session. Download your model bundle to retain it.")
            buffer = BytesIO()
            joblib.dump(b, buffer)
            st.download_button("Download trained model bundle", buffer.getvalue(), "corrosion_models.joblib", "application/octet-stream")

elif page == "Model evaluation":
    section("Model evaluation", "Compare measured performance on held-out observations.")
    if not bundle:
        st.info("Train models before evaluating.")
        st.stop()
    st.info(f"Model dataset: {bundle['source']} · Best by cross-validation RMSE: {bundle['best']}")
    st.dataframe(bundle["metrics"].round(4),hide_index=True)
    left,right = st.columns(2)
    with left:
        chart(px.bar(bundle["metrics"],x="Model",y=["MAE","RMSE","CV RMSE"],barmode="group",title="Error metrics (mm/year)"))
    with right:
        chart(px.bar(bundle["metrics"],x="Model",y="R²",title="Held-out R²"))
    chosen = st.selectbox("Inspect model",list(bundle["models"]),index=list(bundle["models"]).index(bundle["best"]))
    p = bundle["predictions"][chosen]
    fig = px.scatter(p,x="Actual",y="Predicted",title="Actual vs predicted")
    lo,hi = p[["Actual","Predicted"]].min().min(),p[["Actual","Predicted"]].max().max()
    fig.add_shape(type="line",x0=lo,y0=lo,x1=hi,y1=hi,line=dict(dash="dash",color="#f29a45"))
    a,b = st.columns(2)
    with a:
        chart(fig)
    with b:
        chart(px.histogram(p,x="Residual",title="Prediction error distribution"))
    fig = px.scatter(p,x="Predicted",y="Residual",title="Residual plot")
    fig.add_hline(y=0,line_dash="dash")
    chart(fig)
    st.markdown("**MAE** is the average absolute prediction error. **RMSE** penalizes larger errors more strongly. **R²** measures improvement over predicting the mean, with 1 indicating perfect predictions and negative values indicating worse performance than the mean.")

elif page == "Predict corrosion":
    section("Predict corrosion rate", "Enter exposure conditions and material characteristics.")
    if not bundle:
        st.info("Train or load a model first.")
        st.stop()
    st.info(f"Model dataset: {bundle['source']}")
    chosen = st.selectbox("Prediction model",list(bundle["models"]),index=list(bundle["models"]).index(bundle["best"]))
    with st.form("prediction"):
        inputs = {}
        columns = st.columns(2)
        for i,(col,spec) in enumerate(bundle["schema"].items()):
            with columns[i%2]:
                if spec["numeric"]:
                    limits = LIMITS.get(col,(0,100) if col.endswith("_pct") else (None,None))
                    inputs[col] = st.number_input(label(col),min_value=float(limits[0]) if limits[0] is not None else None,
                                                  max_value=float(limits[1]) if limits[1] is not None else None,
                                                  value=spec["default"],format="%.4f")
                    st.caption(f"Training range: {spec['min']:.3g} – {spec['max']:.3g}")
                else:
                    inputs[col] = st.selectbox(label(col),spec["options"])
        submitted = st.form_submit_button("PREDICT CORROSION RATE",type="primary",width="stretch")
    if submitted:
        if any(isinstance(v,float) and not np.isfinite(v) for v in inputs.values()):
            st.error("All numeric values must be finite.")
        else:
            prediction = float(bundle["models"][chosen].predict(pd.DataFrame([inputs]))[0])
            prediction = max(0.,prediction)
            low,high = bundle["reference"]
            category = "Lower" if prediction < low else "Higher" if prediction > high else "Middle"
            outside = [label(c) for c,s in bundle["schema"].items() if s["numeric"] and not s["min"] <= inputs[c] <= s["max"]]
            row = {"Timestamp": datetime.now(timezone.utc).isoformat(), **inputs, "Model": chosen,
                   "Predicted mm/year": prediction, "Dataset": bundle["source"], "Relative tier": category,
                   "Outside training range": ", ".join(outside)}
            st.session_state.history.append(row)
            st.session_state.last_result = row
    if "last_result" in st.session_state:
        row = st.session_state.last_result
        st.metric("Estimated corrosion rate",f"{row['Predicted mm/year']:.4f} mm/year")
        st.write(f"{row['Model']} · {row['Relative tier']} relative to training-data terciles")
        st.caption(f"Prediction source: {row['Dataset']}. Relative tiers describe the model's training distribution. They are not engineering acceptance limits.")
        if row["Outside training range"]:
            st.warning(f"Extrapolation beyond training range: {row['Outside training range']}")
        st.download_button("Download prediction report (CSV)",pd.DataFrame([row]).to_csv(index=False),"corrosion_prediction.csv","text/csv")


        st.download_button("Download printable report (PDF)",prediction_pdf(row),"corrosion_prediction.pdf","application/pdf")



elif page == "Image-Based Corrosion Detection":
    from image_page import render_image_analyzer
    render_image_analyzer()

elif page == "Corrosion Progression Monitoring":
    from progression_page import render_progression
    render_progression()

