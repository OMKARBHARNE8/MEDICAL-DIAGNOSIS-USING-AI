"""Train the five disease models and save the files used by app.py.

Run this file with: python train_models.py

Each .sav file contains preprocessing and Logistic Regression in one pipeline.
The script also creates models/meta.json and models/model_report.md.
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, make_scorer, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedGroupKFold,
                                     cross_validate)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA, OUT = ROOT / "Datasets", ROOT / "models"
OUT.mkdir(exist_ok=True)

SCORING = {
    "accuracy": "accuracy",
    "sensitivity": "recall",                                   # sick people caught
    "specificity": make_scorer(recall_score, pos_label=0),     # healthy people cleared
    "f1": "f1",
    "roc_auc": "roc_auc",
}
YESNO = [[1, "No"], [2, "Yes"]]      # lung dataset codes: 1 = No, 2 = Yes
BIN = [[0, "No"], [1, "Yes"]]


# Information used to build the input fields in the app
def num(col, label, kind="float", lo=None, hi=None, help=None, zero_unknown=False):
    return dict(col=col, label=label, kind=kind, lo=lo, hi=hi, help=help,
                zero_unknown=zero_unknown)


def choice(col, label, options, help=None):
    return dict(col=col, label=label, kind="choice", options=options, help=help)


def finish_fields(fields, X):
    """Fill in default / min / max for every field using the training data."""
    for f in fields:
        s = X[f["col"]]
        if f["kind"] == "choice":
            labels = {lab: val for val, lab in f["options"]}
            # yes/no questions start on "No" so an untouched form means "no symptoms"
            f["default"] = labels["No"] if set(labels) == {"No", "Yes"} else s.mode().iloc[0].item()
            continue
        s_nz = s[s != 0] if f.get("zero_unknown") else s
        lo = f["lo"] if f["lo"] is not None else float(s.min())
        hi = f["hi"] if f["hi"] is not None else float(s.max())
        if f["lo"] is None and f["hi"] is None:          # pad data range a little
            pad = 0.5 * (hi - lo)
            lo, hi = (max(0.0, lo - pad) if lo >= 0 else lo - pad), hi + pad
        f["lo"], f["hi"] = lo, hi
        f["default"] = float(s_nz.median())
        if f["kind"] == "int":
            f["lo"], f["hi"], f["default"] = int(lo), int(hi), int(round(f["default"]))
        else:
            rng = hi - lo
            f["decimals"] = int(max(2, min(8, np.ceil(-np.log10(rng)) + 3))) if rng > 0 else 3
            f["step"] = float(rng / 100) if rng > 0 else 0.01
    return fields


# Load each dataset and create its model
def load_diabetes():
    df = pd.read_csv(DATA / "diabetes_data.csv")
    X, y = df.drop(columns="Outcome"), df["Outcome"]
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
    # In these columns, zero means the measurement was not recorded.
    model = Pipeline([
        ("prep", ColumnTransformer(
            [("zeros_are_missing", SimpleImputer(missing_values=0, strategy="median"), zero_cols)],
            remainder="passthrough")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=5000)),
    ])
    h = "Enter 0 if unknown (the model then uses a typical value)."
    fields = [
        num("Pregnancies", "Pregnancies", "int", 0, 20),
        num("Glucose", "Glucose (mg/dL)", "int", 0, 300, h, True),
        num("BloodPressure", "Blood pressure (diastolic, mm Hg)", "int", 0, 200, h, True),
        num("SkinThickness", "Skin thickness (mm)", "int", 0, 100, h, True),
        num("Insulin", "Insulin (mu U/ml)", "int", 0, 900, h, True),
        num("BMI", "BMI", "float", 0.0, 70.0, h, True),
        num("DiabetesPedigreeFunction", "Diabetes pedigree function", "float", 0.05, 2.5),
        num("Age", "Age", "int", 18, 100),
    ]
    return dict(key="diabetes", title="Diabetes", file="diabetes_model.sav", X=X, y=y, model=model,
                fields=fields, groups=None,
                note="Moderate reliability. Screening aid only; trained on 768 records.")


def load_heart():
    df = pd.read_csv(DATA / "heart_disease_data.csv")
    X, y = df.drop(columns="target"), df["target"]
    # These values are category codes, not continuous measurements.
    nominal = ["cp", "restecg", "slope", "thal"]
    numeric = [column for column in X.columns if column not in nominal]
    model = Pipeline([
        ("prep", ColumnTransformer([
            ("nominal", OneHotEncoder(handle_unknown="ignore"), nominal),
            ("numeric", StandardScaler(), numeric),
        ])),
        ("clf", LogisticRegression(max_iter=5000)),
    ])
    fields = [
        num("age", "Age", "int", 1, 120),
        choice("sex", "Sex", [[0, "Female"], [1, "Male"]]),
        choice("cp", "Chest pain type (0-3)", [[i, str(i)] for i in range(4)]),
        num("trestbps", "Resting blood pressure (mm Hg)", "int", 50, 250),
        num("chol", "Serum cholesterol (mg/dL)", "int", 100, 600),
        choice("fbs", "Fasting blood sugar > 120 mg/dL", BIN),
        choice("restecg", "Resting ECG result (0-2)", [[i, str(i)] for i in range(3)]),
        num("thalach", "Maximum heart rate", "int", 60, 220),
        choice("exang", "Exercise-induced angina", BIN),
        num("oldpeak", "ST depression induced by exercise", "float", 0.0, 7.0),
        choice("slope", "Slope of peak exercise ST segment (0-2)", [[i, str(i)] for i in range(3)]),
        choice("ca", "Major vessels coloured by fluoroscopy (0-4)", [[i, str(i)] for i in range(5)]),
        choice("thal", "Thal (dataset code 0-3; 2 is most common)", [[i, str(i)] for i in range(4)],
               "Use the code from the source dataset (UCI Heart Disease / Kaggle copy)."),
    ]
    return dict(key="heart_disease", title="Heart Disease", file="heart_disease_model.sav",
                X=X, y=y, model=model, fields=fields, groups=None,
                note="Moderate reliability. Small dataset (303 patients).")


def load_parkinsons():
    df = pd.read_csv(DATA / "parkinson_data.csv")
    # Each person has several voice recordings. Keep their recordings together in CV.
    groups = df["name"].str.extract(r"(S\d+)")[0]
    X, y = df.drop(columns=["name", "status"]), df["status"]
    model = Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", C=0.05, max_iter=5000)),
    ])
    fields = [num(c, c) for c in X.columns]
    return dict(key="parkinsons", title="Parkinson's", file="parkinsons_model.sav", X=X, y=y,
                model=model, fields=fields, groups=groups,
                note="Patient-wise cross-validation results are reported below. "
                     "Small dataset; experimental screening demo only.")


def load_lung():
    df = pd.read_csv(DATA / "survey_lung_cancer.csv")
    df.columns = df.columns.str.strip()
    df["GENDER"] = df["GENDER"].map({"F": 0, "M": 1})
    df["LUNG_CANCER"] = df["LUNG_CANCER"].map({"NO": 0, "YES": 1})
    df = df.drop_duplicates()
    X, y = df.drop(columns="LUNG_CANCER"), df["LUNG_CANCER"]
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=5000))
    yn = lambda c, l: choice(c, l, YESNO)
    fields = [
        choice("GENDER", "Sex", [[0, "Female"], [1, "Male"]]),
        num("AGE", "Age", "int", 1, 120),
        yn("SMOKING", "Smoking"), yn("YELLOW_FINGERS", "Yellow fingers"), yn("ANXIETY", "Anxiety"),
        yn("PEER_PRESSURE", "Peer pressure"), yn("CHRONIC DISEASE", "Chronic disease"),
        yn("FATIGUE", "Fatigue"), yn("ALLERGY", "Allergy"), yn("WHEEZING", "Wheezing"),
        yn("ALCOHOL CONSUMING", "Alcohol consumption"), yn("COUGHING", "Coughing"),
        yn("SHORTNESS OF BREATH", "Shortness of breath"),
        yn("SWALLOWING DIFFICULTY", "Swallowing difficulty"), yn("CHEST PAIN", "Chest pain"),
    ]
    return dict(key="lung_cancer", title="Lung Cancer", file="lungs_disease_model.sav", X=X, y=y,
                model=model, fields=fields, groups=None,
                note="LOW reliability. Small survey dataset with very few negative cases "
                     f"({int((y == 0).sum())}). This is a symptom survey, not a clinical test.")


def load_thyroid():
    columns = ["age", "sex", "on thyroxine", "TSH", "T3 measured", "T3", "TT4", "binaryClass"]
    df = pd.read_csv(DATA / "hypothyroid.csv", na_values=["?"])[columns].copy()

    numeric_columns = ["age", "TSH", "T3", "TT4"]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["sex"] = df["sex"].map({"F": 0, "M": 1})
    for column in ["on thyroxine", "T3 measured"]:
        df[column] = df[column].map({"f": 0, "t": 1})
    df["binaryClass"] = df["binaryClass"].map({"P": 0, "N": 1})
    # Remove implausible ages; missing feature values are filled by the pipeline.
    df = df[df["age"].isna() | (df["age"] <= 120)].dropna(subset=["binaryClass"]).copy()

    X, y = df.drop(columns="binaryClass"), df["binaryClass"].astype(int)
    numeric_features = ["age", "TSH", "T3", "TT4"]
    binary_features = ["sex", "on thyroxine", "T3 measured"]
    model = Pipeline([
        ("prep", ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median"), numeric_features),
            ("binary", SimpleImputer(strategy="most_frequent"), binary_features),
        ])),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", max_iter=5000)),
    ])
    t3_fill = float(X["T3"].dropna().median())
    fields = [
        num("age", "Age", "int", 1, 120),
        choice("sex", "Sex", [[0, "Female"], [1, "Male"]]),
        choice("on thyroxine", "Currently on thyroxine", BIN),
        num("TSH", "TSH (mIU/L)", "float", 0.0, 600.0),
        choice("T3 measured", "T3 was measured", BIN),
        dict(num("T3", "T3 (nmol/L)", "float", 0.0, 12.0,
                 "Ignored (median value used) when T3 was not measured."),
             fill_if_zero="T3 measured", fill_value=t3_fill),
        num("TT4", "TT4 (nmol/L)", "float", 0.0, 450.0),
    ]
    return dict(key="thyroid", title="Hypo-Thyroid", file="thyroid_model.sav", X=X, y=y,
                model=model, fields=fields, groups=None,
                note="Imputation is learned inside the training pipeline; performance is cross-validated.")


# Evaluate each model
def evaluate(spec):
    X, y, model = spec["X"], spec["y"], spec["model"]
    if spec["groups"] is not None:
        # For Parkinson's, calculate metrics after combining all validation folds.
        runs = []
        for seed in range(5):
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            oof_pred = np.empty(len(y), dtype=int)
            oof_prob = np.empty(len(y), dtype=float)
            for train_idx, test_idx in cv.split(X, y, groups=spec["groups"]):
                fitted = clone(model).fit(X.iloc[train_idx], y.iloc[train_idx])
                oof_pred[test_idx] = fitted.predict(X.iloc[test_idx])
                positive_index = list(fitted.classes_).index(1)
                oof_prob[test_idx] = fitted.predict_proba(X.iloc[test_idx])[:, positive_index]
            runs.append({
                "accuracy": accuracy_score(y, oof_pred),
                "sensitivity": recall_score(y, oof_pred, pos_label=1, zero_division=0),
                "specificity": recall_score(y, oof_pred, pos_label=0, zero_division=0),
                "f1": f1_score(y, oof_pred, pos_label=1, zero_division=0),
                "roc_auc": roc_auc_score(y, oof_prob),
            })
        return {k: float(np.mean([run[k] for run in runs])) for k in SCORING}, \
            "5 repeats of patient-wise stratified 5-fold CV (OOF metrics aggregated per repeat)"
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    r = cross_validate(model, X, y, cv=cv, scoring=SCORING)
    return {k: float(r["test_" + k].mean()) for k in SCORING}, "3x repeated stratified 5-fold CV"


def main():
    specs = [load_diabetes(), load_heart(), load_parkinsons(), load_lung(), load_thyroid()]
    meta = {"sklearn_version": sklearn.__version__, "models": {}}
    rows = []
    for s in specs:
        print(f"\n=== {s['title']}  ({len(s['X'])} rows, {int(s['y'].sum())} positive) ===")
        metrics, how = evaluate(s)
        print("  " + how + ": " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
        if s["key"] == "parkinsons":
            n_patients = int(s["groups"].nunique())
            s["note"] = (
                f"Patient-wise CV across {n_patients} participants: ROC-AUC "
                f"{metrics['roc_auc']:.2f}, sensitivity {metrics['sensitivity']:.2f}, "
                f"specificity {metrics['specificity']:.2f}. Small dataset; "
                "experimental screening demo only."
            )
        s["model"].fit(s["X"], s["y"])
        with open(OUT / s["file"], "wb") as fh:
            pickle.dump(s["model"], fh)
        fields = finish_fields(s["fields"], s["X"])
        meta["models"][s["key"]] = dict(
            title=s["title"], file=s["file"], columns=list(s["X"].columns), fields=fields,
            metrics=metrics, evaluation=how, n_rows=int(len(s["X"])),
            n_positive=int(s["y"].sum()), note=s["note"])
        rows.append((s["title"], len(s["X"]), metrics))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, allow_nan=False))

    lines = ["# Model report (cross-validated)\n",
             "| Model | Rows | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC |",
             "|---|---|---|---|---|---|---|"]
    for t, n, m in rows:
        lines.append(f"| {t} | {n} | {m['accuracy']:.3f} | {m['sensitivity']:.3f} | "
                     f"{m['specificity']:.3f} | {m['f1']:.3f} | {m['roc_auc']:.3f} |")
    (OUT / "model_report.md").write_text("\n".join(lines) + "\n")
    print("\nSaved models + meta.json + model_report.md to", OUT)


if __name__ == "__main__":
    main()
