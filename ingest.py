import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import pickle

DOCS_FOLDER = "documents"
CHUNK_SIZE = 500       # characters per chunk
CHUNK_OVERLAP = 50     # overlap to preserve context across chunks

def load_pdfs(folder):
    texts = []
    for filename in os.listdir(folder):
        if filename.endswith(".pdf"):
            print(f"Reading: {filename}")
            try:
                reader = PdfReader(os.path.join(folder, filename))
                full_text = ""
                for i, page in enumerate(reader.pages):
                    try:
                        page_text = page.extract_text()
                        full_text += (page_text or "") + "\n"
                    except Exception as e:
                        print(f"  Skipping page {i} in {filename}: {e}")
                        continue
                texts.append((filename, full_text))
                print(f"  Done: {len(full_text)} characters extracted")
            except Exception as e:
                print(f"  FAILED to read {filename}: {e}")
                continue
    return texts

def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks

def build_index():
    print("Loading PDFs...")
    docs = load_pdfs(DOCS_FOLDER)

    all_chunks = []
    metadata = []  # tracks which file each chunk came from

    for filename, text in docs:
        chunks = chunk_text(text)
        for chunk in chunks:
            all_chunks.append(chunk)
            metadata.append(filename)

    print(f"Total chunks created: {len(all_chunks)}")

    print("Generating embeddings...")
    model = SentenceTransformer("all-MiniLM-L6-v2")  # small, fast, free
    embeddings = model.encode(all_chunks, show_progress_bar=True)
    embeddings = np.array(embeddings).astype("float32")

    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    # Save everything for later use
    faiss.write_index(index, "vector_index.faiss")
    with open("chunks.pkl", "wb") as f:
        pickle.dump({"chunks": all_chunks, "metadata": metadata}, f)

    print("Index built and saved successfully!")

if __name__ == "__main__":
    build_index()