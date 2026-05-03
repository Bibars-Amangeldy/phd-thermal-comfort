"""
SOTA ML/AI pipeline for thermal comfort prediction.
Models: Random Forest, XGBoost, LightGBM, MLP, Stacking Ensemble.
Explainability: SHAP.
Dimensionality reduction: PCA, t-SNE.
"""
import warnings
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, StackingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score, accuracy_score, f1_score,
)
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")

# ── Feature sets ──────────────────────────────────────────────────────────────
BASE_FEATURES = ["ta", "rh", "vel", "met", "clo", "tr"]
EXTENDED_FEATURES = BASE_FEATURES + ["top", "set", "t_out", "t_mot_isd", "age", "clo_d", "vel_r"]
TARGET_TS = "thermal_sensation"          # regression (–3 … +3)
TARGET_TS_CAT = "ts_class"               # classification (3-class)


def prepare_features(df: pd.DataFrame, features: list | None = None) -> pd.DataFrame:
    """Return a clean feature DF, coercing types and filling forward/backward."""
    feats = features or BASE_FEATURES
    available = [f for f in feats if f in df.columns]
    X = df[available].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median())
    return X


def make_ts_class(ts_series: pd.Series) -> pd.Series:
    """Map –3…+3 votes to 3-class labels: 'Cool', 'Neutral', 'Warm'."""
    def _cls(v):
        if pd.isna(v):
            return np.nan
        if v < -0.5:
            return "Cool"
        if v > 0.5:
            return "Warm"
        return "Neutral"
    return ts_series.apply(_cls)


def build_models() -> dict:
    """Return dict of named sklearn-compatible estimators."""
    return {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=2,
            n_jobs=-1, random_state=42,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42, verbosity=0,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300, max_depth=8, learning_rate=0.05,
            num_leaves=63, subsample=0.8,
            random_state=42, verbose=-1,
        ),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(
                hidden_layer_sizes=(256, 128, 64),
                activation="relu", max_iter=500,
                early_stopping=True, random_state=42,
            )),
        ]),
        "Stacking Ensemble": StackingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
                ("xgb", xgb.XGBClassifier(n_estimators=100, eval_metric="mlogloss",
                                           random_state=42, verbosity=0)),
                ("lgb", lgb.LGBMClassifier(n_estimators=100, random_state=42, verbose=-1)),
            ],
            final_estimator=LogisticRegression(max_iter=1000),
            cv=3, n_jobs=-1,
        ),
    }


def train_evaluate(
    df: pd.DataFrame,
    features: list | None = None,
    target: str = TARGET_TS_CAT,
    test_size: float = 0.2,
    selected_models: list | None = None,
) -> dict:
    """
    Train and evaluate all (or selected) models.
    Returns dict with per-model results.
    """
    feats = features or BASE_FEATURES
    X = prepare_features(df, feats)

    if target == TARGET_TS_CAT:
        y_raw = make_ts_class(df[TARGET_TS])
    else:
        y_raw = pd.to_numeric(df[target], errors="coerce")

    valid = X.index[y_raw.notna()]
    X = X.loc[valid]
    y = y_raw.loc[valid]

    if target == TARGET_TS_CAT:
        le = LabelEncoder()
        y_enc = le.fit_transform(y)
        classes = le.classes_
    else:
        y_enc = y.values
        le = None
        classes = None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=test_size, random_state=42,
        stratify=y_enc if target == TARGET_TS_CAT else None,
    )

    all_models = build_models()
    if selected_models:
        models_to_run = {k: v for k, v in all_models.items() if k in selected_models}
    else:
        models_to_run = all_models

    results = {}
    for name, model in models_to_run.items():
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            res = {
                "model": model,
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
                "y_pred": y_pred,
                "label_encoder": le,
                "classes": classes,
                "feature_names": list(X.columns),
            }
            if target == TARGET_TS_CAT:
                res["accuracy"] = accuracy_score(y_test, y_pred)
                res["f1_macro"] = f1_score(y_test, y_pred, average="macro")
                res["report"] = classification_report(
                    y_test, y_pred, target_names=classes, output_dict=True
                )
                res["confusion_matrix"] = confusion_matrix(y_test, y_pred)
            else:
                res["mae"] = mean_absolute_error(y_test, y_pred)
                res["rmse"] = mean_squared_error(y_test, y_pred) ** 0.5
                res["r2"] = r2_score(y_test, y_pred)
            results[name] = res
        except Exception as e:
            results[name] = {"error": str(e)}

    return results


def compute_shap(model, X: pd.DataFrame, max_samples: int = 500) -> tuple:
    """
    Compute SHAP values for tree-based models.
    Returns (shap_values_3d, explainer, sample_df).
    shap_values_3d always has shape (n_samples, n_features, n_classes) for
    multi-class or (n_samples, n_features) for binary/regression.
    """
    try:
        import shap
        sample = X.sample(min(max_samples, len(X)), random_state=42)
        # Unwrap Pipeline wrappers (e.g. MLP pipeline won't work with TreeExplainer)
        raw_model = model.named_steps["mlp"] if hasattr(model, "named_steps") else model
        explainer = shap.TreeExplainer(raw_model)
        shap_vals = explainer.shap_values(sample)
        # Normalise output: SHAP 0.41+ returns 3-D ndarray (n, f, c) for multi-class
        # Older SHAP returned a list-of-arrays [(n,f), (n,f), ...] - convert to 3D
        if isinstance(shap_vals, list):
            shap_vals = np.stack(shap_vals, axis=-1)   # → (n, f, n_classes)
        return shap_vals, explainer, sample
    except Exception as e:
        return None, None, None


def compute_pca(X: pd.DataFrame, n_components: int = 2) -> pd.DataFrame:
    """Return 2-component PCA of X."""
    scaler = StandardScaler()
    pca = PCA(n_components=n_components, random_state=42)
    Xs = scaler.fit_transform(X.fillna(X.median()))
    components = pca.fit_transform(Xs)
    cols = [f"PC{i+1}" for i in range(n_components)]
    df_out = pd.DataFrame(components, columns=cols, index=X.index)
    df_out["explained_variance"] = str(
        [f"{v:.1%}" for v in pca.explained_variance_ratio_]
    )
    return df_out, pca, scaler


def compute_tsne(X: pd.DataFrame, perplexity: int = 30, max_samples: int = 2000) -> pd.DataFrame:
    """Return 2-D t-SNE embedding (sampled for speed)."""
    sample = X.sample(min(max_samples, len(X)), random_state=42)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(sample.fillna(sample.median()))
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42, n_jobs=-1)
    emb = tsne.fit_transform(Xs)
    return pd.DataFrame(emb, columns=["TSNE1", "TSNE2"], index=sample.index)


def feature_importance_df(model, feature_names: list) -> pd.DataFrame:
    """Extract feature importances from tree model or pipeline."""
    raw = model.named_steps.get("mlp") if hasattr(model, "named_steps") else model
    if hasattr(raw, "feature_importances_"):
        fi = raw.feature_importances_
        return pd.DataFrame({"feature": feature_names, "importance": fi}).sort_values(
            "importance", ascending=False
        )
    if hasattr(raw, "coef_"):
        fi = np.abs(raw.coef_).mean(axis=0) if raw.coef_.ndim > 1 else np.abs(raw.coef_)
        return pd.DataFrame({"feature": feature_names, "importance": fi}).sort_values(
            "importance", ascending=False
        )
    return pd.DataFrame()
