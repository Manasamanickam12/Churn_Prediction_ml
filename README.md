# Customer Churn Prediction using Machine Learning

## Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a telecom customer is likely to leave the company's services based on customer demographics, account information, and service usage.

This project uses the IBM Telco Customer Churn dataset and implements an end-to-end Machine Learning pipeline including data preprocessing, model training, evaluation, and deployment using Flask.

---

## Features

- Data Cleaning and Preprocessing
- Exploratory Data Analysis (EDA)
- Feature Engineering
- Random Forest Classification Model
- Customer Churn Prediction
- Confusion Matrix Visualization
- Feature Importance Analysis
- Flask Web Application
- Professional User Interface

---

## Dataset

Dataset Used:
IBM Telco Customer Churn Dataset

Number of Records:
7043

Number of Features:
20

Target Variable:
Churn

---

## Technologies Used

### Programming Language

- Python

### Libraries

- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Flask

---

## Project Structure

```
Customer-Churn-Prediction/
│
├── dataset/
│   └── customer_churn.csv
│
├── models/
│   └── churn_model.pkl
│
├── outputs/
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── app.py
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Machine Learning Workflow

1. Load Dataset
2. Data Cleaning
3. Handle Missing Values
4. Feature Encoding
5. Train-Test Split
6. Model Training
7. Model Evaluation
8. Save Trained Model
9. Deploy using Flask

---

## Machine Learning Model

Algorithm Used:

- Random Forest Classifier

Reasons for choosing Random Forest:

- High Accuracy
- Handles Categorical Features
- Robust to Overfitting
- Feature Importance Support

---

## Performance Metrics

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

---

## Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Customer-Churn-Prediction.git
```

Move into the project folder

```bash
cd Customer-Churn-Prediction
```

Create Virtual Environment

```bash
python -m venv .venv
```

Activate Virtual Environment

Windows

```bash
.venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

```bash
python train.py
```

The trained model will be saved inside:

```
models/churn_model.pkl
```

---

## Run the Flask Application

```bash
python app.py
```

Open your browser

```
http://127.0.0.1:5000
```

---

## Input Features

- Gender
- Senior Citizen
- Partner
- Dependents
- Tenure
- Phone Service
- Multiple Lines
- Internet Service
- Online Security
- Online Backup
- Device Protection
- Tech Support
- Streaming TV
- Streaming Movies
- Contract
- Paperless Billing
- Payment Method
- Monthly Charges
- Total Charges

---

## Output

The application predicts:

- Customer is likely to Churn
- Customer is not likely to Churn

---

## Future Enhancements

- Hyperparameter Tuning
- XGBoost Model
- LightGBM Model
- CatBoost Model
- SHAP Explainability
- Docker Deployment
- Streamlit Dashboard
- Cloud Deployment (AWS/Azure)

---

## Learning Outcomes

This project demonstrates:

- Machine Learning Pipeline Development
- Data Preprocessing
- Classification Algorithms
- Feature Engineering
- Model Evaluation
- Flask Deployment
- Data Visualization

---

## Author

Manasa M

B.Tech Artificial Intelligence and Machine Learning

SNS College of Technology

---

## License

This project is developed for educational and portfolio purposes.