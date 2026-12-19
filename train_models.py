"""
Retrain all five disease models with the fixes found in the model audit.

Run:  python train_models.py

Writes to models/:
  *.sav        full scikit-learn Pipelines (preprocessing + classifier in ONE file)
  meta.json    input fields, ranges, defaults and cross-validated metrics (read by app.py)
  model_report.md   human-readable results table

What changed vs. the original notebooks
  * Class imbalance handled (class_weight="balanced") -> far fewer missed positives
  * Scaling is part of the saved pipeline, so the app can never forget it
  * Diabetes: 0 in Glucose/BloodPressure/SkinThickness/Insulin/BMI is treated as "unknown"
  * Lung cancer: duplicate survey rows removed (they leaked between train and test)
  * Thyroid: impossible age (455) removed; app fills T3 when it was not measured
  * Parkinson's: evaluated PATIENT-WISE (same person never in train and test)
  * Metrics are cross-validated and include sensitivity/specificity/AUC, not just accuracy
"""
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, recall_score
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedGroupKFold,
                                     cross_validate)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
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


# ----------------------------------------------------------------- field specs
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


# ---------------------------------------------------------------- the 5 datasets
def load_diabetes():
    df = pd.read_csv(DATA / "diabetes_data.csv")
    X, y = df.drop(columns="Outcome"), df["Outcome"]
    zero_cols = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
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
    # classes are already balanced (165 vs 138), so no class weights are needed here
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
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
    groups = df["name"].str.extract(r"(S\d+)")[0]          # one id per person
    X, y = df.drop(columns=["name", "status"]), df["status"]
    model = SVC(kernel="linear", probability=True, random_state=0)
    fields = [num(c, c) for c in X.columns]
    return dict(key="parkinsons", title="Parkinson's", file="parkinsons_model.sav", X=X, y=y,
                model=model, fields=fields, groups=groups,
                note="LOW reliability. Only 32 people in the training data; "
                     "patient-wise AUC is about 0.7. Experimental demo.")


def load_lung():
    df = pd.read_csv(DATA / "survey lung cancer.csv")
    df.columns = df.columns.str.strip()
    df["GENDER"] = LabelEncoder().fit_transform(df["GENDER"])          # F=0, M=1
    df["LUNG_CANCER"] = LabelEncoder().fit_transform(df["LUNG_CANCER"])  # NO=0, YES=1
    df = df.drop_duplicates()                                          # 33 duplicate rows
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
    df = pd.read_csv(DATA / "preprocessed_hypothyroid.csv")
    df = df[df["age"] <= 120]                                           # drops the age=455 row
    X, y = df.drop(columns="binaryClass"), df["binaryClass"]            # 1 = hypothyroid
    model = make_pipeline(StandardScaler(),
                          LogisticRegression(class_weight="balanced", max_iter=5000))
    t3_fill = float(X.loc[X["T3 measured"] == 1, "T3"].mean())
    fields = [
        num("age", "Age", "int", 1, 120),
        # NOTE: in this dataset F=1 and M=0 (the original app label had this backwards)
        choice("sex", "Sex", [[1, "Female"], [0, "Male"]]),
        choice("on thyroxine", "Currently on thyroxine", BIN),
        num("TSH", "TSH (mIU/L)", "float", 0.0, 600.0),
        choice("T3 measured", "T3 was measured", BIN),
        dict(num("T3", "T3 (nmol/L)", "float", 0.0, 12.0,
                 "Ignored (average value used) when T3 was not measured."),
             fill_if_zero="T3 measured", fill_value=t3_fill),
        num("TT4", "TT4 (nmol/L)", "float", 0.0, 450.0),
    ]
    # sex has a few imputed fractional values in the source file; use the real codes
    X = X.copy()
    return dict(key="thyroid", title="Hypo-Thyroid", file="Thyroid_model.sav", X=X, y=y,
                model=model, fields=fields, groups=None,
                note="Good separation on this dataset (high AUC) but trained on one public dataset.")


# ------------------------------------------------------------------- evaluation
def evaluate(spec):
    X, y, model = spec["X"], spec["y"], spec["model"]
    if spec["groups"] is not None:                       # patient-wise, averaged over 5 seeds
        runs = []
        for seed in range(5):
            cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            r = cross_validate(model, X, y, cv=cv, groups=spec["groups"], scoring=SCORING)
            runs.append({k: r["test_" + k].mean() for k in SCORING})
        return {k: float(np.mean([r[k] for r in runs])) for k in SCORING}, "5x patient-wise 5-fold CV"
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
        s["model"].fit(s["X"], s["y"])
        with open(OUT / s["file"], "wb") as fh:
            pickle.dump(s["model"], fh)
        fields = finish_fields(s["fields"], s["X"])
        meta["models"][s["key"]] = dict(
            title=s["title"], file=s["file"], columns=list(s["X"].columns), fields=fields,
            metrics=metrics, evaluation=how, n_rows=int(len(s["X"])),
            n_positive=int(s["y"].sum()), note=s["note"])
        rows.append((s["title"], len(s["X"]), metrics))
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))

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
