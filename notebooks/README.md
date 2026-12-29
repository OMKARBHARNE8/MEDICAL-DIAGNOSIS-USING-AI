# Model notebooks

These notebooks show the training steps for each model:

- `diabetes.ipynb`
- `Heart_Disease_Prediction.ipynb`
- `Parkinson's_Disease_Detection.ipynb`
- `Lung_Cancer.ipynb`
- `Thyroid.ipynb`

Open a notebook from the repository folder or from `notebooks/`. The notebooks use the CSV files in `Datasets/` and save their model in `models/`.

For the complete training run, use `python train_models.py`. It trains all five models and also updates `models/meta.json` and `models/model_report.md` for the Streamlit app.
