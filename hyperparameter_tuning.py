import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier


# -------------------------------
# LOAD DATA
# -------------------------------
df = pd.read_csv("Coherence_bert_cls_embeddings.csv")

X = df['embedding'].apply(lambda x: np.fromstring(x.strip('[]'), sep=',')).tolist()
X = np.array(X)

y = df['label'].values


# -------------------------------
# SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# -------------------------------
# SCALE
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# =========================================================
# 🔹 STEP 1: BASE COMPARISON (ONLY 2 MODELS)
# =========================================================
rf_base = RandomForestClassifier(random_state=42)
et_base = ExtraTreesClassifier(random_state=42)

rf_base.fit(X_train, y_train)
et_base.fit(X_train, y_train)

rf_acc = accuracy_score(y_test, rf_base.predict(X_test))
et_acc = accuracy_score(y_test, et_base.predict(X_test))

print("\n===== BASE MODEL COMPARISON =====")
print("Random Forest:", rf_acc)
print("Extra Trees:", et_acc)


# =========================================================
# 🔥 STEP 2: HYPERPARAMETER TUNING (FAST)
# =========================================================

# Random Forest tuning
rf_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

rf_random = RandomizedSearchCV(
    RandomForestClassifier(random_state=42),
    rf_params,
    n_iter=10,
    cv=5,
    scoring='accuracy',
    n_jobs=1,
    verbose=2,
    random_state=42
)

rf_random.fit(X_train, y_train)

rf_best = rf_random.best_estimator_
rf_pred = rf_best.predict(X_test)

rf_final_acc = accuracy_score(y_test, rf_pred)

print("\n===== RANDOM FOREST AFTER TUNING =====")
print("Best Params:", rf_random.best_params_)
print("Accuracy:", rf_final_acc)
print(classification_report(y_test, rf_pred))


# Extra Trees tuning
et_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

et_random = RandomizedSearchCV(
    ExtraTreesClassifier(random_state=42),
    et_params,
    n_iter=10,
    cv=5,
    scoring='accuracy',
    n_jobs=1,
    verbose=2,
    random_state=42
)

et_random.fit(X_train, y_train)

et_best = et_random.best_estimator_
et_pred = et_best.predict(X_test)

et_final_acc = accuracy_score(y_test, et_pred)

print("\n===== EXTRA TREES AFTER TUNING =====")
print("Best Params:", et_random.best_params_)
print("Accuracy:", et_final_acc)
print(classification_report(y_test, et_pred))


# =========================================================
# 🔥 STEP 3: FINAL BEST MODEL
# =========================================================
print("\n===== FINAL BEST MODEL =====")

if et_final_acc > rf_final_acc:
    print("Best Model: EXTRA TREES")
    print("Final Accuracy:", et_final_acc)
    print("Best Params:", et_random.best_params_)
else:
    print("Best Model: RANDOM FOREST")
    print("Final Accuracy:", rf_final_acc)
    print("Best Params:", rf_random.best_params_)
