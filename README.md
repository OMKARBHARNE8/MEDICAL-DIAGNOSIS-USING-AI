# 🏥 AI-Powered Disease Prediction Platform

A unified, machine-learning-powered web application built with **Streamlit** that predicts the likelihood of five major health conditions. The application features a modern, ultra-compact dark interface with glassmorphism effects for an enhanced user experience.

## 🚀 Features

  * **Multi-Disease Diagnosis:** specialized prediction tabs for five different conditions:
      * **Diabetes:** Predicts based on glucose, insulin, BMI, age, etc.
      * **Heart Disease:** Analyzes chest pain, cholesterol, resting EC, etc.
      * **Parkinson’s:** Uses vocal frequency parameters (MDVP, Jitter, Shimmer) for detection.
      * **Lung Cancer:** Considers lifestyle factors like smoking, anxiety, and chronic diseases.
      * **Hypo-Thyroid:** Analyzes T3, TT4, TSH levels, and medication history.
  * **Modern UI/UX:**
      * **Dark Mode:** Custom CSS styling with a deep blue/purple gradient background.
      * **Glassmorphism:** Translucent sidebar and result cards with blur effects.
      * **Tab Navigation:** Compact tab-based layout to easily switch between disease models without reloading.
  * **Real-time Results:** Instant feedback displaying "Prediction Result" cards indicating positive or negative diagnoses.

## 🛠️ Tech Stack

  * **Language:** Python 3.x
  * **Framework:** Streamlit
  * **Data Processing:** Pandas, NumPy
  * **Machine Learning:** Scikit-Learn
  * **Serialization:** Pickle

## 📂 Project Structure

```text
├── models/                     # Directory for ML model files (Required)
│   ├── diabetes_model.sav
│   ├── heart_disease_model.sav
│   ├── parkinsons_model.sav
│   ├── lungs_disease_model.sav
│   └── Thyroid_model.sav
├── app.py                      # Main application source code
├── requirements.txt            # Python dependencies
└── README.md                   # Project documentation
```

## ⚙️ Installation & Setup

### 1\. Clone the Repository

```bash
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2\. Install Dependencies

It is recommended to use a virtual environment. Install the required libraries using the provided `requirements.txt` file.

```bash
pip install -r requirements.txt
```

### 3\. Model Setup (Crucial Step)

The application expects trained machine learning models to be present in a specific directory. You must create a `models` folder and place your `.sav` files there.

1.  Create a folder named `models` in the root directory.
2.  Ensure the following files exist inside it:
      * `diabetes_model.sav`
      * `heart_disease_model.sav`
      * `parkinsons_model.sav`
      * `lungs_disease_model.sav`
      * `Thyroid_model.sav`

### 4\. Run the Application

Launch the Streamlit server:

```bash
streamlit run app.py
```

The app will open in your default browser at `http://localhost:8501`.

## 🖥️ Usage Guide

1.  **Select a Disease:** Click on the tabs (e.g., "Diabetes", "Heart Disease") at the top of the interface.
2.  **Input Data:** Enter the patient's medical details in the input fields. The form layout is optimized with multi-column grids for compactness.
3.  **Predict:** Click the green "Predict" button (e.g., "Predict Diabetes").
4.  **View Results:** A result card will appear showing whether the person is likely to have the disease (🚨) or is healthy (✅).

