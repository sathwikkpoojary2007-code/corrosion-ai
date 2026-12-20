# CORROSION AI

AI-Powered Corrosion Monitoring, Detection and Predictive Maintenance System.

## Run locally

From this directory, using Python 3.11–3.14 and compatible wheels:

    python -m venv .venv
    .venv\Scripts\python.exe -m pip install -r requirements.txt
    .venv\Scripts\python.exe -m streamlit run app.py

The Overview trains all three demonstration models on first launch. To persist a model, open Model training and select Train all three models. The saved local bundle can be loaded in later sessions.

## CSV contract

Required headers: temperature, ph, humidity, exposure_days, material, corrosion_rate.
Temperature in Celsius, humidity in percent, exposure in days, corrosion rate in millimetres per year. Optional alloy composition and material properties are additional columns (for example chromium_pct and nickel_pct). Select meaningful predictors in Feature engineering; exclude identifiers and any post-outcome fields.

The sample data is generated with a fixed seed and illustrative temperature, moisture, pH and material effects plus random noise. It is not laboratory data, and its performance does not establish industrial validity. Uploaded datasets are labeled by provenance; their authenticity is user-supplied.

The application removes duplicate and invalid rows, drops missing outcomes, and fits predictor imputation, encoding and scaling within training folds. Three-fold cross-validation on training rows selects the best model by RMSE. All displayed test metrics are calculated from the held-out split. Relative prediction tiers use training-target terciles, not safety thresholds.

Model bundles are locally generated joblib files; only load trusted local artifacts. Prediction reports are available as CSV and printable PDF. Recent predictions are session-local.

## Files

- app.py — Streamlit dashboard and all six workflows
- data.py — sample generation and data validation
- model.py — preprocessing pipelines, validation, training, persistence and importance
- report.py — printable PDF report
- smoke_test.py — end-to-end regression and Streamlit workflow checks
- requirements.txt — dependency manifest

To use light or dark mode, open Streamlit's Settings > Theme.

Run verification with .venv\Scripts\python.exe smoke_test.py.


## AI image-based corrosion detection

Select **Image-Based Corrosion Detection** from the sidebar. Upload a JPG, JPEG or PNG photograph and click **ANALYSE IMAGE**. The output includes the original photo, transparent red rust overlay, region boundaries, image-pixel coverage, severity estimate and downloadable PNG overlay and mask.

The detector uses OpenCV and unsupervised MiniBatchKMeans clustering of Lab colour pixels, combined with HSV warm-colour evidence and morphological mask refinement. No labelled corrosion photograph dataset or pretrained segmentation weights is required. It targets visible orange/red/brown iron rust, and may confuse other similarly coloured objects and miss non-rust corrosion products. Crop the photograph to the metal surface for a more relevant coverage estimate. Visual severity is based on image coverage bands and is not a corrosion-rate or structural-integrity measurement.

Run the image segmentation checks with .venv\Scripts\python.exe image_smoke_test.py.

## Advanced image segmentation (U-Net)

The image page distinguishes colour-clustering demonstration mode from locally trained U-Net checkpoints. No labelled real-photo weights are bundled. To train a model, install the optional CPU PyTorch dependency and prepare actual photos and binary corrosion masks (white/1/255 = corrosion, black/0 = background). Each image must have a same-stem PNG mask at the same resolution. Split by asset or inspection sequence to keep near-duplicate photos together.

    .venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu

Dataset layout:

    dataset/
      train/images/asset001.jpg
      train/masks/asset001.png
      val/images/asset002.jpg
      val/masks/asset002.png
      test/images/asset003.jpg
      test/masks/asset003.png

Provide at least two images per split. For real measurements, use a much larger, diverse labelled dataset. Use --dataset-kind synthetic for generated or synthetic datasets.

    .venv\Scripts\python.exe train_segmentation.py dataset --dataset-name "My corrosion photographs" --dataset-kind labelled --epochs 20 --image-size 256

Training uses a compact binary U-Net with BCE and Dice loss. It selects the best validation Dice checkpoint and calculates test Dice and IoU once on the held-out test split. The local checkpoint is saved to artifacts/corrosion_unet.pt and automatically appears in the app's method selector. Input images are resized to the model resolution; the mask probability is resized to the original photo before thresholding. Dataset provenance is supplied by the trainer and displayed in the app. A synthetic checkpoint is still labelled demonstration inference.

## Corrosion progression monitoring

Upload before and after photographs of the same surface with inspection dates. Both are processed with identical segmentation settings. The dashboard shows original photos, annotated images, masks, coverage, relative change, percentage-point change, visual severity, a time chart and downloadable CSV. Capture photos consistently; coverage differences are not measurements of thickness loss.

## Verification

    .venv\Scripts\python.exe image_smoke_test.py
    .venv\Scripts\python.exe advanced_vision_test.py
    .venv\Scripts\python.exe smoke_test.py

The advanced test uses temporary synthetic masks to exercise actual U-Net optimization and checkpoint inference. It does not install those test weights into the application.
