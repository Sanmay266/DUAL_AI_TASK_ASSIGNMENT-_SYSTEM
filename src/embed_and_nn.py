# src/embed_and_nn.py
import os, joblib
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors
import numpy as np
import pickle

OUT_DIR = os.path.join(os.path.dirname(__file__), "../outputs")
df = pd.read_csv(os.path.join(OUT_DIR, "merged_cleaned.csv"))
texts = df["task_clean"].fillna("").tolist()

model = SentenceTransformer('all-MiniLM-L6-v2')
embs = model.encode(texts, show_progress_bar=True)
# save embeddings
np.save(os.path.join(OUT_DIR, "task_embeddings.npy"), embs)

# Build NearestNeighbors (cosine)
nn = NearestNeighbors(n_neighbors=5, metric="cosine")
nn.fit(embs)
import pickle
pickle.dump(nn, open(os.path.join(OUT_DIR, "nn_index.pkl"), "wb"))
print("Embeddings and NN index saved.")
