# AI-Powered Disease Risk Screening

A Streamlit app with five small machine-learning models (diabetes, heart disease, Parkinson's,
lung cancer, hypothyroidism). **It is an educational demo, not a medical device, and it cannot diagnose
anything.** Results are shown as a model risk score, never as a diagnosis.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_models.py        # retrains all models + writes models/meta.json (takes ~1 minute)
streamlit run app.py
```

Run `train_models.py` whenever you change scikit-learn versions: `.sav` files are Python pickles and
only load reliably with the version that created them. Only load `.sav` files you trust.

## Project layout

```
app.py                 Streamlit UI (builds every form from models/meta.json)
train_models.py        Retrains all five models, evaluates them, writes models/*
Datasets/              Source CSV files
models/                *.sav pipelines, meta.json, model_report.md   (generated)
notebooks/             Original exploratory notebooks (superseded by train_models.py)
```

## Model performance (cross-validated)

See `models/model_report.md` (regenerated on every training run). Current numbers:

| Model | Rows | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Diabetes | 768 | 0.757 | 0.721 | 0.777 | 0.675 | 0.838 |
| Heart Disease | 303 | 0.826 | 0.885 | 0.756 | 0.847 | 0.897 |
| Parkinson's | 195 | 0.816 | 0.919 | 0.467 | 0.882 | 0.767 |
| Lung Cancer | 276 | 0.869 | 0.882 | 0.793 | 0.921 | 0.946 |
| Hypo-Thyroid | 3771 | 0.974 | 0.937 | 0.977 | 0.847 | 0.988 |

Sensitivity = share of sick people the model catches. Specificity = share of healthy people it clears.

## Known limitations

* **Parkinson's** is evaluated patient-wise (32 people, ~6 recordings each); it is the weakest model and
  clears fewer than half of healthy people.
* **Lung cancer** uses a small symptom survey with only 38 negative cases after removing duplicates.
* **Diabetes** uses the Pima dataset (women of Pima heritage, age 21+); 0 in glucose / blood pressure /
  skin thickness / insulin / BMI means "unknown" and is imputed.
* **Heart** inputs use the dataset's own codes (e.g. `thal` 0-3), which may not match other coding schemes.
* Form defaults are dataset medians, not a "healthy" profile. Risk scores come from class-weighted
  models, so they are scores, not calibrated probabilities.

## Datasets

Pima Indians Diabetes, UCI Heart Disease (Cleveland), UCI Parkinson's (Oxford voice recordings),
Lung Cancer survey (Kaggle), UCI Thyroid Disease (hypothyroid). Check each source's licence before redistributing.
