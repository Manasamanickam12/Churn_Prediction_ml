import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# -------------------------------------------------
# Create folders
# -------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# -------------------------------------------------
# Load Dataset
# -------------------------------------------------

df = pd.read_csv("dataset/customer_churn.csv")

print("Dataset Loaded Successfully")
print(df.head())

# -------------------------------------------------
# Data Cleaning
# -------------------------------------------------

df.drop("customerID", axis=1, inplace=True)

df["TotalCharges"] = (
    df["TotalCharges"]
    .astype(str)
    .str.strip()
)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"],
    errors="coerce"
)

# Target

y = df["Churn"].map({"No": 0, "Yes": 1})

X = df.drop("Churn", axis=1)

# -------------------------------------------------
# Columns
# -------------------------------------------------

categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
numeric_features = X.select_dtypes(exclude=["object"]).columns.tolist()

print("\nCategorical Columns:")
print(categorical_features)

print("\nNumeric Columns:")
print(numeric_features)

# -------------------------------------------------
# Preprocessing
# -------------------------------------------------

numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ]
)

# -------------------------------------------------
# Model Pipeline
# -------------------------------------------------

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=200,
                random_state=42
            ),
        ),
    ]
)

# -------------------------------------------------
# Split
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining:", X_train.shape)
print("Testing :", X_test.shape)

# -------------------------------------------------
# Train
# -------------------------------------------------

print("\nTraining Model...")

model.fit(X_train, y_train)

print("Training Completed!")

# -------------------------------------------------
# Prediction
# -------------------------------------------------

y_pred = model.predict(X_test)

# -------------------------------------------------
# Metrics
# -------------------------------------------------

print("\nAccuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1 Score :", f1_score(y_test, y_pred))

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# -------------------------------------------------
# Confusion Matrix
# -------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["No Churn","Churn"],
    yticklabels=["No Churn","Churn"]
)

plt.title("Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png")
plt.close()

# -------------------------------------------------
# Save Model
# -------------------------------------------------

joblib.dump(model, "models/churn_model.pkl")

print("\nModel Saved Successfully!")
print("models/churn_model.pkl")