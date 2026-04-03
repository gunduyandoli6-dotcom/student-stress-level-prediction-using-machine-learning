import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
import numpy as np

# ------------ Load Data -----------------
df = pd.read_csv("/content/drive/MyDrive/Dateset /social_media_ajj .csv")

# ------------ Map Mental Health Score to Stress Levels -----------------
def map_stress(val):
    if val <= 4:
        return "Low"
    elif val <= 7:
        return "Medium"
    else:
        return "High"

df["label"] = df["Mental_Health_Score"].apply(map_stress)

# ------------ Features & Labels -----------------
X = df.drop(columns=["User_ID", "Mental_Health_Score", "label"], errors="ignore")
y = df["label"]

# Handle missing values
for col in X.columns:
    if X[col].dtype == "object":
        X[col] = X[col].fillna(X[col].mode()[0])   # fill categorical with mode
    else:
        X[col] = X[col].fillna(X[col].median())    # fill numerical with median

# Encode categorical columns
for col in X.select_dtypes(include=["object"]).columns:
    X[col] = LabelEncoder().fit_transform(X[col])

# Encode target labels for models
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ------------ Define Models -----------------
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "SVM": SVC(kernel="linear", probability=True, random_state=42),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric="mlogloss", random_state=42),
    "CatBoost": CatBoostClassifier(
        iterations=2000,
        learning_rate=0.04,
        depth=15,
        l2_leaf_reg=4,
        border_count=128,
        auto_class_weights="Balanced",
        loss_function='MultiClass',
        random_seed=42,
        verbose=0
    )
}

# ------------ Train & Evaluate -----------------
results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, average="weighted", zero_division=0)
    rec = recall_score(y_test, preds, average="weighted", zero_division=0)
    f1 = f1_score(y_test, preds, average="weighted", zero_division=0)

    results[name] = {
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1-score": f1
    }

    print(f"\nModel: {name}")
    print(classification_report(y_test, preds, target_names=le.classes_))

# ------------ Results Table -----------------
results_df = pd.DataFrame(results).T
print("\nFinal Comparison:")
print(results_df)

# ------------ Sample Prediction -----------------
sample = X_test[0:1]
#pred_label = models["Random Forest"].predict(sample)
#print("\nSample Prediction (Random Forest):", le.inverse_transform(pred_label)[0])

# Also show a sample prediction from CatBoost
sample_cb_pred = models["CatBoost"].predict(sample)
sample_cb_pred = np.asarray(sample_cb_pred).reshape(-1).astype(int)
print("Sample Prediction (CatBoost):".replace('"', '\"'), le.inverse_transform(sample_cb_pred)[0])

# ------------ Plot 1: Model Accuracy Comparison -----------------
plt.figure(figsize=(8, 5))
plt.bar(results_df.index, results_df["Accuracy"], color="skyblue")
plt.title("Model Accuracy Comparison")
plt.ylabel("Accuracy")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ------------ Plot 2: Model Metrics -----------------
results_df[["Precision", "Recall", "F1-score"]].plot(kind="bar", figsize=(10, 6))
plt.title("Model Performance Metrics")
plt.ylabel("Score")
plt.xticks(rotation=45)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# ------------ Plot 3: Feature Importance (Random Forest) -----------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
importances = rf.feature_importances_
features = X.columns
indices = importances.argsort()[::-1]

plt.figure(figsize=(10, 6))
plt.bar(range(min(10, len(importances))), importances[indices][:10], align="center", color="orange")
plt.xticks(range(min(10, len(importances))), [features[i] for i in indices[:10]], rotation=45)
plt.title("Top 10 Features Affecting Stress Levels (Random Forest)")
plt.ylabel("Importance Score")
plt.tight_layout()
plt.show()

# ------------ Plot 4: Affected vs Not Affected Pie Chart -----------------
affected_count = df[df["label"].isin(["Medium", "High"])].shape[0]
not_affected_count = df[df["label"] == "Low"].shape[0]

plt.figure(figsize=(6, 6))
plt.pie(
    [affected_count, not_affected_count],
    labels=["Affected", "Not Affected"],
    autopct="%1.1f%%",
    colors=["red", "green"],
    startangle=90
)
plt.title("Percentage of Students Affected vs Not Affected")
plt.show()

# ------------ Plot: Stress Level Distribution -----------------
stress_counts = df["label"].value_counts()

plt.figure(figsize=(6, 5))
plt.bar(stress_counts.index, stress_counts.values, color=["green", "orange", "red"])
plt.title("Number of People in Each Stress Level")
plt.xlabel("Stress Level")
plt.ylabel("Number of People")
plt.show()

# ------------ Plot: Stress Levels by Gender -----------------
gender_stress_counts = df.groupby(["Gender", "label"]).size().unstack()

gender_stress_counts.plot(
    kind="bar",
    figsize=(8, 6),
    color=["green", "orange", "red"]
)

plt.title("Stress Levels by Gender")
plt.xlabel("Gender")
plt.ylabel("Number of People")
plt.legend(title="Stress Level")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()