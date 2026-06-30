# =========================
# IMPORTS
# =========================
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    StackingClassifier
)

from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# =========================
# LOAD PCA98 DATASET
# =========================
print("\nLoading PCA98 dataset...")

df = pd.read_csv("pca_98_dataset.csv")

# Features and labels
X = df.drop("label", axis=1)

y = df["label"]

print("Dataset Shape :", X.shape)


# =========================
# TRAIN TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# =========================
# BASE MODELS
# =========================
base_models = [

    (
        "rf",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )
    ),

    (
        "et",
        ExtraTreesClassifier(
            n_estimators=100,
            random_state=42
        )
    ),

    (
        "svm",
        make_pipeline(
            StandardScaler(),
            SVC(
                probability=True
            )
        )
    ),

    (
        "mlp",
        MLPClassifier(
            max_iter=500,
            random_state=42
        )
    )
]


# =========================
# META CLASSIFIER
# =========================
meta_model = LogisticRegression(
    max_iter=2000
)


# =========================
# STACKING CLASSIFIER
# =========================
print("\nTraining Stacking Classifier...")

stack_model = StackingClassifier(

    estimators=base_models,

    final_estimator=meta_model,

    cv=5
)

# Train
stack_model.fit(X_train, y_train)

# Predict
y_pred = stack_model.predict(X_test)

# Accuracy
stack_acc = accuracy_score(y_test, y_pred)


# =========================
# OUTPUTS
# =========================
print("\n========== STACKING CLASSIFIER RESULT ==========")

print("\nDataset Used : PCA 98%")

print("\nBase Models :")
print("1. Random Forest")
print("2. Extra Trees")
print("3. SVM")
print("4. MLP")

print("\nMeta Classifier : Logistic Regression")

print("\nStacking Accuracy :", round(stack_acc, 4))


# =========================
# CLASSIFICATION REPORT
# =========================
print("\n===== CLASSIFICATION REPORT =====")

print(classification_report(y_test, y_pred))
