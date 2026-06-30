import pandas as pd
import numpy as np

# Load data
df = pd.read_csv("Coherence_bert_cls_embeddings.csv")

# Convert embeddings
X = df['embedding'].apply(lambda x: np.fromstring(x.strip('[]'), sep=','))
X = np.vstack(X.values)

y = df['label'].values

# Create dataframe
X_df = pd.DataFrame(X)
X_df['label'] = y

# Correlation
corr_with_label = X_df.corr()['label'].drop('label')

# ===============================
# ANALYSIS OUTPUT
# ===============================
print("\n==============================")
print(" CORRELATION ANALYSIS REPORT ")
print("==============================")

# Basic stats
print("\nBasic Statistics:")
print(f"Total Features: {len(corr_with_label)}")
print(f"Max Correlation: {corr_with_label.max():.4f}")
print(f"Min Correlation: {corr_with_label.min():.4f}")
print(f"Mean Correlation: {corr_with_label.mean():.4f}")

# Distribution
strong = sum(abs(corr_with_label) > 0.5)
moderate = sum((abs(corr_with_label) > 0.3) & (abs(corr_with_label) <= 0.5))
weak = sum(abs(corr_with_label) <= 0.3)

print("\nCorrelation Distribution:")
print(f"Strong (>0.5): {strong}")
print(f"Moderate (0.3–0.5): {moderate}")
print(f"Weak (<0.3): {weak}")

# Top features
print("\nTop 10 Positive Features:")
print(corr_with_label.sort_values(ascending=False).head(10))

print("\nTop 10 Negative Features:")
print(corr_with_label.sort_values().head(10))

