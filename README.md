# 🎓 Teaching Assistance Prediction

A professional Machine Learning project that predicts the evaluation class of a Teaching Assistant using classification algorithms. The application is built with **Python**, **Scikit-learn**, and **Streamlit**, featuring an interactive dashboard for predictions and data visualization.

---

## 📌 Project Overview

The objective of this project is to predict the performance category of a Teaching Assistant based on course and classroom-related attributes.

The application provides:

- Interactive prediction dashboard
- Exploratory Data Analysis (EDA)
- Multiple machine learning model comparison
- Automatic best model selection
- Professional Streamlit web application

---

## 📂 Project Structure

```text
Teaching-Assistance-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── .gitattributes
│
├── artifacts/
│   ├── model.pkl
│   ├── preprocessor.pkl
│   └── label_encoder.pkl
│
├── assets/
│
├── config/
│   ├── __init__.py
│   └── config.py
│
├── data/
│   ├── Teaching_Assistance.csv
│   └── dataset_description.txt
│
├── logs/
│
└── src/
    ├── data_loader.py
    ├── preprocessing.py
    ├── model.py
    ├── evaluate.py
    ├── predict.py
    ├── train.py
    └── logger.py
```

---

## 📊 Dataset

**Dataset Name:** Teaching Assistant Evaluation Dataset

**Features**

- English Speaker
- Course Instructor
- Course
- Semester
- Class Size

**Target**

- Low
- Medium
- High

---

## 🤖 Machine Learning Models

The following algorithms are trained and compared:

- Logistic Regression
- Decision Tree
- Random Forest
- Gradient Boosting
- K-Nearest Neighbors

The best-performing model is automatically selected and saved.

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/your-username/Teaching-Assistance-Prediction.git
```

Move into the project directory:

```bash
cd Teaching-Assistance-Prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Train the Model

```bash
python -m src.train
```

---

## ▶️ Run the Streamlit Application

```bash
streamlit run app.py
```

---

## 📈 Features

- Professional Streamlit Dashboard
- Interactive Prediction Panel
- Dataset Analytics
- Plotly Visualizations
- Model Evaluation
- Modular Project Architecture
- Logging Support
- Saved Model Artifacts

---

## 🛠 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Streamlit
- Joblib

---

## 📷 Screenshots

Create a folder named **screenshots** and add images such as:

```
screenshots/
│
├── home.png
├── analytics.png
├── prediction.png
```

Then update this section after capturing screenshots.

---

## 📄 License

This project is licensed under the MIT License.

---

## 👨‍💻 Author

**Ahmed Al Suhail**

M.Sc. Data Science and Business Analytics

Machine Learning | Data Science | Python | Streamlit