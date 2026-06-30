# =========================
# 1. Import libraries
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import ast  # safer than eval

# =========================
# 2. Load dataset
# =========================
df = pd.read_csv("Coherence_bert_cls_embeddings.csv")

# =========================
# 3. Inspect columns
# =========================
print("Columns:", df.columns)

# IMPORTANT:
# Replace 'embedding' below with your actual column name if different
embedding_column = 'embedding'  

# =========================
# 4. Convert embeddings (string → list)
# =========================
df[embedding_column] = df[embedding_column].apply(ast.literal_eval)

# =========================
# 5. Expand embeddings into separate columns
# =========================
embeddings_df = pd.DataFrame(df[embedding_column].tolist())

# Rename columns for clarity
embeddings_df.columns = [f'emb_{i}' for i in range(embeddings_df.shape[1])]

# =========================
# 6. Combine with label
# =========================
# Replace 'label' if your column name is different
final_df = pd.concat([embeddings_df, df['label']], axis=1)

# =========================
# 7. Compute correlation
# =========================
corr_matrix = final_df.corr()

# =========================
# 8. Select top features (important step)
# =========================
# Full heatmap is too large → select top correlated with label
top_n = 20

corr_with_label = corr_matrix['label'].abs().sort_values(ascending=False)
top_features = corr_with_label.head(top_n).index

filtered_corr = final_df[top_features].corr()

# =========================
# 9. Plot heatmap
# =========================
plt.figure(figsize=(10, 8))

sns.heatmap(
    filtered_corr,
    annot=False,
    cmap='coolwarm',
    linewidths=0.5
)

plt.title("Top Feature Correlation Heatmap (Coherence Classification)")
plt.tight_layout()
plt.show()
