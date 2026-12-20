"""Train and evaluate reusable full estimators."""
from pathlib import Path
import os
import tempfile
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from data import TARGET

ARTIFACT = Path(__file__).parent / "artifacts" / "models.joblib"

def train(df, features, source, test_size=.2, depth=8, trees=100, layers=(64, 32), scale=True):
    X, y = df[features], df[TARGET]
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = [c for c in features if c not in numeric]
    pre = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                             ("scale", StandardScaler() if scale else "passthrough")]), numeric),
        ("category", Pipeline([("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                              ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ])
    estimators = {
        "Decision Tree": DecisionTreeRegressor(max_depth=depth, min_samples_leaf=3, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=trees, max_depth=depth, min_samples_leaf=2, random_state=42, n_jobs=-1),
        "Neural Network": MLPRegressor(hidden_layer_sizes=layers, max_iter=700, random_state=42, early_stopping=True),
    }
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42)
    models, results, predictions, importance = {}, [], {}, {}
    cv = KFold(n_splits=3, shuffle=True, random_state=42)
    from sklearn.base import clone
    for name, estimator in estimators.items():
        preprocessing = clone(pre)
        if name == "Neural Network":
            preprocessing.set_params(numeric__scale=StandardScaler())
        pipe = Pipeline([("prep", preprocessing), ("model", estimator)])
        cv_rmse = -cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="neg_root_mean_squared_error").mean()
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte).clip(min=0)
        models[name] = pipe
        results.append({"Model": name, "MAE": mean_absolute_error(yte, pred),
                        "RMSE": np.sqrt(mean_squared_error(yte, pred)), "R²": r2_score(yte, pred),
                        "CV RMSE": cv_rmse})
        predictions[name] = pd.DataFrame({"Actual": yte.to_numpy(), "Predicted": pred, "Residual": yte.to_numpy()-pred})
        scores = permutation_importance(pipe, Xte, yte, scoring="neg_mean_absolute_error", n_repeats=5, random_state=42)
        importance[name] = pd.DataFrame({"Feature": features, "Importance": scores.importances_mean}).sort_values("Importance")
    metrics = pd.DataFrame(results).sort_values("CV RMSE")
    schema = {}
    for col in features:
        vals = Xtr[col].dropna()
        if col in numeric:
            schema[col] = {"numeric": True, "min": float(vals.min()) if len(vals) else 0.,
                           "max": float(vals.max()) if len(vals) else 0., "default": float(vals.median()) if len(vals) else 0.}
        else:
            schema[col] = {"numeric": False, "options": sorted(map(str, vals.unique())) or ["Unknown"]}
    return {"models": models, "metrics": metrics, "predictions": predictions,
            "importance": importance, "best": metrics.iloc[0]["Model"], "schema": schema,
            "source": source, "features": features, "train_count": len(Xtr), "test_count": len(Xte),
            "reference": ytr.quantile([.33, .67]).tolist()}

def save(bundle):
    ARTIFACT.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=ARTIFACT.parent, delete=False) as file:
        temp = file.name
    try:
        joblib.dump(bundle, temp)
        os.replace(temp, ARTIFACT)
    finally:
        Path(temp).unlink(missing_ok=True)

def load():
    return joblib.load(ARTIFACT)
