# Medical Diagnosis Using Machine Learning

This project is a small Streamlit application that uses machine learning to estimate risk for five conditions: diabetes, heart disease, Parkinson's disease, lung cancer, and hypothyroidism.

The models are for learning and demonstration only. They are trained on public datasets and must not be used to make medical decisions or replace a doctor's advice.

## What the project does

1. Loads a CSV dataset for each condition.
2. Cleans the data and prepares the input features.
3. Trains a Logistic Regression model for each dataset.
4. Tests the models with cross-validation.
5. Saves each trained model in `models/`.
6. Runs a Streamlit form where a user can enter values and get a model score.

Each saved model is a scikit-learn pipeline. This means the same preprocessing used during training is also applied when the app makes a prediction.

## Run the application

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Install the packages and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The trained model files are already included, so you do not need to train them again just to run the app.

To train the models again and update `models/`, run:

```bash
python train_models.py
```

Use the scikit-learn version in `requirements.txt` when training or loading the saved `.sav` files.

## Models and results

All five models use Logistic Regression. The preprocessing is different for each dataset:

- **Diabetes:** zero values in selected medical measurements are treated as missing, then median imputation and scaling are applied.
- **Heart disease:** category codes are one-hot encoded and numeric columns are scaled.
- **Parkinson's disease:** voice measurements are scaled. Cross-validation keeps recordings from the same participant together.
- **Lung cancer:** survey labels are converted to numbers, duplicate rows are removed, and features are scaled.
- **Hypothyroidism:** the raw CSV is used. Missing numeric values are filled with the median and missing category values with the most common value.

The following scores are from the cross-validation run saved in `models/model_report.md`.

| Model | Rows | Accuracy | Sensitivity | Specificity | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Diabetes | 768 | 0.757 | 0.721 | 0.777 | 0.675 | 0.838 |
| Heart Disease | 303 | 0.832 | 0.867 | 0.790 | 0.849 | 0.903 |
| Parkinson's | 195 | 0.693 | 0.737 | 0.558 | 0.783 | 0.797 |
| Lung Cancer | 276 | 0.869 | 0.882 | 0.793 | 0.921 | 0.946 |
| Hypo-Thyroid | 3771 | 0.977 | 0.965 | 0.978 | 0.865 | 0.990 |

Sensitivity measures how many positive cases are detected. Specificity measures how many negative cases are correctly identified. ROC-AUC measures how well the model separates the two classes.

Parkinson's disease uses five repeats of patient-wise stratified five-fold cross-validation. Its scores are calculated from the combined out-of-fold predictions in each repeat. The other models use three repeats of stratified five-fold cross-validation.

## Important limitations

- These datasets are small or come from specific populations, so the results may not apply to other people.
- The lung cancer dataset is a symptom survey and has few negative examples. It cannot confirm or rule out cancer.
- Parkinson's recordings come from a limited number of participants. Patient-wise validation gives a more realistic test, but more data is needed.
- The form's starting values are typical dataset values, not a healthy patient profile.
- The displayed score is a model output, not a medically calibrated probability or diagnosis.

## Project structure

```text
app.py                 Streamlit app
train_models.py        Loads data, trains and evaluates the models
Datasets/              CSV files used for training
models/                Saved models, input details and model report
notebooks/             One notebook for each disease model
requirements.txt       Required Python packages
.gitignore             Files ignored by Git
```

