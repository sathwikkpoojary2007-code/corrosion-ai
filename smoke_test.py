import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from data import sample_data, clean_data, TARGET
import model

raw = sample_data(180)
dirty = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
dirty.loc[1, "humidity"] = 110
dirty.loc[2, "ph"] = np.nan
cleaned, report = clean_data(dirty)
assert report["Duplicates"] == 1 and report["Invalid rows"] == 1
assert len(cleaned) == 179
features = [c for c in cleaned if c != TARGET]
bundle = model.train(cleaned, features, "Synthetic test", trees=25, layers=(32,))
assert len(bundle["models"]) == 3
assert np.isfinite(bundle["metrics"].select_dtypes("number")).all().all()
assert bundle["best"] == bundle["metrics"].sort_values("CV RMSE").iloc[0]["Model"]
with tempfile.TemporaryDirectory() as folder:
    with patch.object(model, "ARTIFACT", Path(folder) / "models.joblib"):
        model.save(bundle)
        loaded = model.load()
        for name, pipe in loaded["models"].items():
            prediction = pipe.predict(cleaned[features].iloc[[0]])
            assert np.isfinite(prediction).all()
            np.testing.assert_allclose(prediction, bundle["models"][name].predict(cleaned[features].iloc[[0]]))
print(bundle["metrics"].to_string(index=False))
app = AppTest.from_file(str(Path(__file__).parent / "app.py"), default_timeout=120)
app.run()
assert not app.exception, app.exception
for page in ["Data management", "Feature engineering", "Model training", "Model evaluation", "Predict corrosion"]:
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception, (page, app.exception)
app.button[0].click().run()
assert not app.exception, app.exception
assert any("Estimated corrosion rate" == m.label for m in app.metric)
print("All workflows, model round trip and interactive prediction passed.")
