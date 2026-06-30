# =========================
# IMPORTS
# =========================
import pandas as pd
import numpy as np

from transformers import BertTokenizer, BertModel
import torch

from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    StackingClassifier
)

from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score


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
# STACKING CLASSIFIER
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

meta_model = LogisticRegression(
    max_iter=2000
)

stack_model = StackingClassifier(

    estimators=base_models,

    final_estimator=meta_model,

    cv=5
)

print("\nTraining Stacking Classifier...")

stack_model.fit(X_train, y_train)


# =========================
# STACKING ACCURACY
# =========================
y_pred = stack_model.predict(X_test)

acc = accuracy_score(y_test, y_pred)

print("\nStacking Accuracy :", round(acc, 4))


# =========================
# LOAD BERT MODEL
# =========================
print("\nLoading BERT model...")

tokenizer = BertTokenizer.from_pretrained(
    'bert-base-uncased'
)

bert_model = BertModel.from_pretrained(
    'bert-base-uncased'
)


# =========================
# CREATE PCA98 TRANSFORMER
# =========================
print("\nCreating PCA98 transformer...")

original_df = pd.read_csv(
    r"C:\Users\Divya Rangumudri\Downloads\SEM-4\ML\Coherence_bert_cls_embeddings.csv"
)

# Convert embeddings back to numpy
original_embeddings = np.vstack(

    original_df["embedding"].apply(

        lambda x: np.fromstring(
            x.strip('[]'),
            sep=','
        )
    ).values
)

# PCA transformer
pca = PCA(
    n_components=X.shape[1]
)

pca.fit(original_embeddings)


# =========================
# USER INPUT
# =========================
input_text = input("\nEnter text:\n")


# =========================
# BERT CLS EMBEDDING
# =========================
inputs = tokenizer(

    input_text,

    return_tensors="pt",

    truncation=True,

    padding=True,

    max_length=512
)

with torch.no_grad():

    outputs = bert_model(**inputs)

# CLS embedding
embedding = outputs.last_hidden_state[:, 0, :]

# Convert tensor to numpy
embedding = embedding.numpy()


# =========================
# PCA98 TRANSFORMATION
# =========================
embedding_pca = pd.DataFrame(

    pca.transform(embedding),

    columns=X.columns
)


# =========================
# STACKING PREDICTION
# =========================
prediction = stack_model.predict(
    embedding_pca
)[0]

predicted_coherence = str(prediction)

probability = np.max(

    stack_model.predict_proba(
        embedding_pca
    )

) * 100


# =========================
# ANALYSIS
# =========================
if predicted_coherence in ["2", "class2", "Class 2"]:

    analysis = [

        "Strong semantic continuity detected",

        "Logical sentence progression observed",

        "Topic consistency maintained"
    ]

    suggestions = [

        "Minor refinements can further improve readability"
    ]


elif predicted_coherence in ["1", "class1", "Class 1"]:

    analysis = [

        "Moderate coherence detected",

        "Some transitions are weak",

        "Semantic flow is partially maintained"
    ]

    suggestions = [

        "Improve sentence transitions",

        "Use stronger contextual linking"
    ]


else:

    analysis = [

        "Weak semantic continuity detected",

        "Logical flow is inconsistent",

        "Topic drift identified"
    ]

    suggestions = [

        "Maintain topic consistency",

        "Improve paragraph structure",

        "Add transition phrases"
    ]


# =========================
# EXPLAINABILITY
# =========================
explainability = [

    "Distributed semantic features contributed to prediction",

    "Embedding relationships influenced coherence score",

    "Stacking ensemble combined multiple learning patterns"
]


# =========================
# FINAL OUTPUT
# =========================
print("\nTEXTUAL COHERENCE ANALYZER")

print("\nInput Text:\n")
print(input_text)

print("\nPredicted Coherence :", predicted_coherence)

print("Confidence Score :", str(round(probability, 2)) + "%")

print("\nAnalysis:")

for item in analysis:
    print("-", item)

print("\nExplainability:")

for item in explainability:
    print("-", item)

print("\nCoherence Improvement Suggestions:")

for item in suggestions:
    print("-", item)

print("\nModel Used : Stacking Classifier + PCA98")
