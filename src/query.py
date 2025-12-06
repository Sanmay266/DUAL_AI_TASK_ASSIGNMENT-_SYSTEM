# quick query
from sentence_transformers import SentenceTransformer
import numpy as np, pickle
nn = pickle.load(open("outputs/nn_index.pkl","rb"))
embs = np.load("outputs/task_embeddings.npy")
model = SentenceTransformer('all-MiniLM-L6-v2')
q = model.encode(["fix login bug on main site"])
dists, indices = nn.kneighbors(q)
print(indices, dists)
