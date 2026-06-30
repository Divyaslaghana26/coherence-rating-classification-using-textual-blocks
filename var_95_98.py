# =========================
# IMPORTS
# =========================
import pandas as pd
import numpy as np
import ast
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.decomposition import PCA

# MODELS
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier,
    GradientBoostingClassifier
)

from sklearn.svm import SVC, LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# =========================
# DISPLAY SETTINGS
# =========================
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 2000)
pd.set_option('display.max_colwidth', None)


# =========================
# LOAD DATA
# =========================
def load_data():

    df = pd.read_csv(
        r"C:\Users\Divya Rangumudri\Downloads\SEM-4\ML\Coherence_bert_cls_embeddings.csv"
    )

    X = np.vstack(
        df["embedding"].apply(
            lambda x: np.array(ast.literal_eval(x))
        ).values
    )

    y = df["label"].values

    return X, y


# =========================
# PCA + SAVE DATASET
# =========================
def create_pca_dataset(X, y, variance, filename):

    pca = PCA(n_components=variance)

    X_reduced = pca.fit_transform(X)

    df = pd.DataFrame(X_reduced)

    df["label"] = y

    df.to_csv(filename, index=False)

    return X_reduced, X_reduced.shape[1]


# =========================
# MODELS
# =========================
def get_models():

    return {

        "KNN":
        KNeighborsClassifier(),

        "Logistic Regression":
        make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=3000,
                random_state=42
            )
        ),

        "SVM":
        SVC(),

        "Linear SVM":
        make_pipeline(
            StandardScaler(),
            LinearSVC(
                max_iter=5000,
                random_state=42
            )
        ),

        "Decision Tree":
        DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest":
        RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ),

        "Extra Trees":
        ExtraTreesClassifier(
            n_estimators=100,
            random_state=42
        ),

        "Gradient Boosting":
        GradientBoostingClassifier(
            n_estimators=100,
            random_state=42
        ),

        "AdaBoost":
        AdaBoostClassifier(
            n_estimators=100,
            random_state=42
        ),

        "Naive Bayes":
        GaussianNB(),

        "MLP":
        MLPClassifier(
            max_iter=500,
            random_state=42
        ),

        "SGD":
        make_pipeline(
            StandardScaler(),
            SGDClassifier(
                random_state=42
            )
        )
    }


# =========================
# TRAIN MODELS
# =========================
def train_models(X, y):

    models = get_models()

    results = {}

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    for name, model in models.items():

        print("Training:", name)

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)

        results[name] = acc

    return results


# =========================
# MAIN
# =========================
print("\n========== LOADING DATA ==========")

X, y = load_data()

print("Original Dataset Shape :", X.shape)

# =========================
# PCA 95
# =========================
print("\nCreating PCA 95 dataset...")

X_95, comp_95 = create_pca_dataset(
    X,
    y,
    0.95,
    "pca_95_dataset.csv"
)

print("PCA 95 Dataset Shape :", X_95.shape)

# =========================
# PCA 98
# =========================
print("\nCreating PCA 98 dataset...")

X_98, comp_98 = create_pca_dataset(
    X,
    y,
    0.98,
    "pca_98_dataset.csv"
)

print("PCA 98 Dataset Shape :", X_98.shape)

# =========================
# TRAINING
# =========================
print("\n========== TRAINING ORIGINAL ==========")

res_original = train_models(X, y)

print("\n========== TRAINING PCA 95 ==========")

res_95 = train_models(X_95, y)

print("\n========== TRAINING PCA 98 ==========")

res_98 = train_models(X_98, y)

# =========================
# FINAL COMPARISON TABLE
# =========================
table = []

for model in res_original:

    original_acc = res_original[model]

    pca95_acc = res_95[model]

    pca98_acc = res_98[model]

    diff95 = pca95_acc - original_acc

    diff98 = pca98_acc - original_acc

    table.append([

        model,

        round(original_acc, 4),

        comp_95,
        round(pca95_acc, 4),
        round(diff95, 4),

        comp_98,
        round(pca98_acc, 4),
        round(diff98, 4)
    ])


df_results = pd.DataFrame(

    table,

    columns=[

        "Model",

        "Original Accuracy",

        "PCA95 Features",
        "PCA95 Accuracy",
        "PCA95 Change",

        "PCA98 Features",
        "PCA98 Accuracy",
        "PCA98 Change"
    ]
)

# =========================
# DISPLAY RESULTS
# =========================
print("\n========== FINAL PCA COMPARISON ==========")

print(df_results)

# =========================
# SAVE RESULTS
# =========================
df_results.to_csv("final_model_comparison.csv", index=False)

print("\nComparison table saved as:")
print("final_model_comparison.csv")

# =========================
# BEST MODELS
# =========================
best_original = max(res_original, key=res_original.get)

best_95 = max(res_95, key=res_95.get)

best_98 = max(res_98, key=res_98.get)

print("\n========== BEST MODELS ==========")

print(
    "Best Original Model :",
    best_original,
    round(res_original[best_original], 4)
)

print(
    "Best PCA95 Model :",
    best_95,
    round(res_95[best_95], 4)
)

print(
    "Best PCA98 Model :",
    best_98,
    round(res_98[best_98], 4)
)

# =========================
# GRAPH
# =========================
plt.figure(figsize=(12, 6))

plt.plot(
    df_results["Model"],
    df_results["Original Accuracy"],
    marker='o',
    label="Original"
)

plt.plot(
    df_results["Model"],
    df_results["PCA95 Accuracy"],
    marker='o',
    label="PCA 95%"
)

plt.plot(
    df_results["Model"],
    df_results["PCA98 Accuracy"],
    marker='o',
    label="PCA 98%"
)

plt.xticks(rotation=45)

plt.ylabel("Accuracy")

plt.title("Model Comparison Before and After PCA")

plt.legend()

plt.tight_layout()

plt.show()
