import faiss
import pickle
import numpy as np
from fastembed import TextEmbedding
from groq import Groq
import os

TOP_K = 3  # kitne chunks retrieve karein — tune karke dekho 2 vs 5

class RAGPipeline:
    def __init__(self, groq_api_key):
        self.embed_model = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")
        self.index = faiss.read_index("vector_index.faiss")
        with open("chunks.pkl", "rb") as f:
            data = pickle.load(f)
        self.chunks = data["chunks"]
        self.metadata = data["metadata"]
        self.client = Groq(api_key=groq_api_key)

    def retrieve(self, query, top_k=TOP_K):
        query_embedding = np.array(list(self.embed_model.embed([query]))).astype("float32")
        distances, indices = self.index.search(query_embedding, top_k)
        retrieved = []
        for idx in indices[0]:
            retrieved.append({
                "text": self.chunks[idx],
                "source": self.metadata[idx]
            })
        return retrieved

    def generate_answer(self, query):
        retrieved_chunks = self.retrieve(query)
        context = "\n\n".join([f"[Source: {c['source']}]\n{c['text']}" for c in retrieved_chunks])

        prompt = f"""You are a helpful assistant. Answer the question using ONLY the context below.
If the answer is not in the context, say "I don't have this information in my documents."
Do not make up information.

Context:
{context}

Question: {query}

Answer:"""

        response = self.client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.2,
            max_tokens=500
        )

        answer = response.choices[0].message.content
        sources = list(set([c["source"] for c in retrieved_chunks]))
        return answer, sources