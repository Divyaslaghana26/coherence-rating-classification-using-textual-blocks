import pandas as pd
import numpy as np
import ast
import matplotlib.pyplot as plt

# =========================
# DISPLAY SETTINGS (IMPORTANT)
# =========================
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# =========================
# IMPORTS
# =========================
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier, ExtraTreesClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv(r"C:/Users/Divya Rangumudri/Downloads/SEM-4/ML/LAB4/Coherence_bert_cls_embeddings.csv")

# =========================
# 2. PREPROCESS
# =========================
X = np.vstack(df["embedding"].apply(lambda x: np.array(ast.literal_eval(x))).values)
y = df["label"].values

# =========================
# 3. SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training samples:", X_train.shape)
print("Testing samples:", X_test.shape)

# =========================
# 4. MODELS
# =========================
models = {
    "KNN": KNeighborsClassifier(n_neighbors=5),
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "SVM": SVC(),
    "Linear SVM": LinearSVC(),
    "Decision Tree": DecisionTreeClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Extra Trees": ExtraTreesClassifier(),
    "Gradient Boosting": GradientBoostingClassifier(),
    "AdaBoost": AdaBoostClassifier(),
    "Naive Bayes": GaussianNB(),
    "MLP": MLPClassifier(max_iter=500),
    "SGD": SGDClassifier()
}

# =========================
# 5. TRAIN + EVALUATE
# =========================
results = []

for name, model in models.items():
    try:
        print(f"Running: {name}")

        model.fit(X_train, y_train)

        # Predictions
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)

        # Metrics
        train_acc = accuracy_score(y_train, y_train_pred)
        test_acc = accuracy_score(y_test, y_test_pred)
        precision = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_test_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)

        results.append([name, train_acc, test_acc, precision, recall, f1])

    except Exception as e:
        print(f"{name} failed: {e}")

# =========================
# 6. RESULTS TABLE
# =========================
results_df = pd.DataFrame(results, columns=[
    "Model", "Train Accuracy", "Test Accuracy", "Precision", "Recall", "F1 Score"
])

print("\n===== FINAL MODEL COMPARISON =====\n")
print(results_df)

# =========================
# 7. GRAPH (TEST ACCURACY)
# =========================
plt.figure()
plt.bar(results_df["Model"], results_df["Test Accuracy"])
plt.xticks(rotation=45)
plt.xlabel("Models")
plt.ylabel("Test Accuracy")
plt.title("Model Comparison (Test Accuracy)")
plt.tight_layout()
plt.show()
