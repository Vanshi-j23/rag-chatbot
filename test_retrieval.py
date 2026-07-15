from fastembed import TextEmbedding
import faiss, pickle, numpy as np

model = TextEmbedding(model_name='sentence-transformers/all-MiniLM-L6-v2')
index = faiss.read_index('vector_index.faiss')
data = pickle.load(open('chunks.pkl', 'rb'))

query = "What internship is Vanshika currently doing?"
q_emb = np.array(list(model.embed([query]))).astype('float32')
distances, indices = index.search(q_emb, 5)  # top 5 is check kar rahe

print(f"Query: {query}\n")
for rank, idx in enumerate(indices[0]):
    print(f"Rank {rank+1} (distance: {distances[0][rank]:.4f}) - Source: {data['metadata'][idx]}")
    print(data['chunks'][idx][:200])
    print()