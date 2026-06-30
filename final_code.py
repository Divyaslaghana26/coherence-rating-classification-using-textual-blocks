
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
from sklearn.metrics.pairwise import cosine_similarity

import nltk
from nltk.tokenize import sent_tokenize

import shap
import matplotlib.pyplot as plt


nltk.download('punkt')
nltk.download('punkt_tab')


#PCA98 dataset

print("\nLoading PCA98 dataset...")

df = pd.read_csv("pca_98_dataset.csv")

X = df.drop("label", axis=1)

y = df["label"]

print("Dataset Shape :", X.shape)


# Train test

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



# stacking classifier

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
            SVC(probability=True)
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


# Stacking accuracy

y_pred = stack_model.predict(X_test)

acc = accuracy_score(y_test, y_pred)

print("\nStacking Accuracy :", round(acc, 4))



# Load bert model

print("\nLoading BERT model...")

tokenizer = BertTokenizer.from_pretrained(
    'bert-base-uncased'
)

bert_model = BertModel.from_pretrained(
    'bert-base-uncased'
)


# pca98 transformer

print("\nCreating PCA98 transformer...")

original_df = pd.read_csv(
    r"C:\Users\Divya Rangumudri\Downloads\SEM-4\ML\Coherence_bert_cls_embeddings.csv"
)

original_embeddings = np.vstack(

    original_df["embedding"].apply(

        lambda x: np.fromstring(
            x.strip('[]'),
            sep=','
        )
    ).values
)

pca = PCA(
    n_components=X.shape[1]
)

pca.fit(original_embeddings)



# user input

input_text = input("\nEnter text:\n")



# bert cls embeddings

inputs = tokenizer(

    input_text,

    return_tensors="pt",

    truncation=True,

    padding=True,

    max_length=512
)


with torch.no_grad():

    outputs = bert_model(**inputs)


embedding = outputs.last_hidden_state[:, 0, :]

embedding = embedding.numpy()



# PCA98 transformation

embedding_pca = pd.DataFrame(

    pca.transform(embedding),

    columns=X.columns
)


# stacking prediction

prediction = stack_model.predict(
    embedding_pca
)[0]

predicted_coherence = str(prediction)

probability = np.max(

    stack_model.predict_proba(
        embedding_pca
    )

) * 100



# SHAP explainability

print("\nGenerating SHAP Explanation...")

# Use Extra Trees model
et_model = stack_model.named_estimators_["et"]

# SHAP explainer
explainer = shap.TreeExplainer(et_model)

# SHAP values
shap_values = explainer.shap_values(embedding_pca)

print("\nTop Feature Contributions:\n")

# Handle multiclass SHAP output
if isinstance(shap_values, list):

    class_index = int(prediction)

    current_shap = shap_values[class_index][0]

else:

    current_shap = shap_values[0]

# Convert to 1D importance
importance = np.abs(current_shap).flatten()

# Top 10 features
top_indices = np.argsort(importance)[-10:][::-1]

for idx in top_indices:

    print(
        "Feature",
        idx,
        ":",
        round(importance[idx], 5)
    )


# SHAP bar plot

plt.figure(figsize=(10, 5))

top_values = importance[top_indices]

top_labels = [f"Feature {i}" for i in top_indices]

plt.bar(top_labels, top_values)

plt.title("Top SHAP Feature Contributions")

plt.xlabel("Features")

plt.ylabel("SHAP Importance")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# sentence analysis

sentences = sent_tokenize(input_text)

sentence_embeddings = []


for sentence in sentences:

    sentence_inputs = tokenizer(
        sentence,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=512
    )

    with torch.no_grad():

        sentence_outputs = bert_model(**sentence_inputs)

    sentence_embedding = sentence_outputs.last_hidden_state[:, 0, :]

    sentence_embedding = sentence_embedding.numpy()[0]

    sentence_embeddings.append(sentence_embedding)



# final output

print("\nTEXTUAL COHERENCE ANALYZER")

print("\nInput Text:\n")
print(input_text)

print("\nPredicted Coherence Class :", predicted_coherence)

print("Confidence Score :", str(round(probability, 2)) + "%")



# semantic similarity

print("\nSentence-wise Semantic Similarity:\n")

for i in range(len(sentence_embeddings) - 1):

    similarity = cosine_similarity(
        [sentence_embeddings[i]],
        [sentence_embeddings[i + 1]]
    )[0][0]

    print(
        "Sentence",
        i + 1,
        "↔ Sentence",
        i + 2,
        ":",
        round(similarity, 4)
    )



# weak transition detection

print("\nWeak Transition Detection:\n")

weak_found = False

for i in range(len(sentence_embeddings) - 1):

    similarity = cosine_similarity(
        [sentence_embeddings[i]],
        [sentence_embeddings[i + 1]]
    )[0][0]

    if similarity < 0.60:

        weak_found = True

        print(
            "Weak semantic transition detected between Sentence",
            i + 1,
            "and Sentence",
            i + 2
        )

if weak_found == False:

    print("No major semantic transition breaks detected")



# Model info

print("\nModel Used : Stacking Classifier + PCA98")

print("Base Models : RF + ET + SVM + MLP")

print("Meta Classifier : Logistic Regression")

print("\nFinal Accuracy :", round(acc, 4))
